"""Robustness analysis under standard image perturbations (Phase 5.C).

Loads a trained baseline checkpoint, applies each of five canonical
perturbations (low brightness, gaussian blur, JPEG compression,
gaussian noise, horizontal flip) to the entire test set in turn, and
records gender accuracy globally and per-race.

The deliverables are:
  - reports/figures/robustness_heatmap.png : 5 perturbations x 7 races
    matrix of gender accuracy.
  - reports/figures/robustness_drop_per_race.png : bar chart of accuracy
    drop relative to clean baseline, per race.
  - outputs/robustness/<TS>/robustness_results.json : full numerical
    results in a stable schema.

Usage:
    python scripts/run_robustness.py \
        --checkpoint outputs/baseline/20260509_132002/best.pt
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
import numpy as np
import torch
import typer
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.data.datamodule import FairFaceDataModule  # noqa: E402
from facet_fairness.evaluation.robustness import (  # noqa: E402
    PERTURBATION_NAMES,
    PerturbationSpec,
    apply_perturbation,
    build_perturbation_catalogue,
)
from facet_fairness.models.mobilenet import build_baseline_model  # noqa: E402
from facet_fairness.utils.device import get_device  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.seeds import set_global_seed  # noqa: E402

DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "baseline" / "20260509_132002" / "best.pt"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "robustness"

# FairFace race-class labels (canonical Phase 1 ordering).
RACE_LABELS: tuple[str, ...] = (
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
)
N_RACES: int = len(RACE_LABELS)

# ImageNet normalisation (matches FairFaceDataset transforms).
_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

app = typer.Typer(add_completion=False, no_args_is_help=False)


@dataclass(frozen=True, slots=True)
class PerturbationOutcome:
    """Result of evaluating one perturbation on the test set."""

    name: str
    description: str
    overall_accuracy: float
    per_race_accuracy: dict[int, float]
    n_samples: int


def _denormalise_to_uint8(image: torch.Tensor) -> np.ndarray[Any, Any]:
    """Reverse ImageNet normalisation, return ``(H, W, 3)`` uint8 array."""
    mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
    img = image.detach().cpu() * std + mean
    img = (img.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
    return img.permute(1, 2, 0).numpy()


def _normalise_from_uint8(image_uint8: np.ndarray[Any, Any]) -> torch.Tensor:
    """Apply ImageNet normalisation, return ``(3, H, W)`` float tensor."""
    img = torch.from_numpy(image_uint8).float() / 255.0
    img = img.permute(2, 0, 1)
    mean = torch.tensor(_IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(_IMAGENET_STD).view(3, 1, 1)
    return (img - mean) / std


def _evaluate_under_perturbation(
    *,
    model: torch.nn.Module,
    dataloader: DataLoader[Any],
    spec: PerturbationSpec | None,
    device: torch.device,
) -> PerturbationOutcome:
    """Evaluate ``model`` under ``spec`` (or clean if ``spec is None``).

    Returns a PerturbationOutcome with overall and per-race accuracy.
    """
    all_predictions: list[int] = []
    all_gender_labels: list[int] = []
    all_race_labels: list[int] = []

    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            images: torch.Tensor = batch["image"]
            if spec is not None:
                # Apply the perturbation in pixel space, then re-normalise.
                perturbed = []
                for i in range(images.shape[0]):
                    img_uint8 = _denormalise_to_uint8(images[i])
                    img_perturbed_uint8 = apply_perturbation(img_uint8, spec)
                    perturbed.append(_normalise_from_uint8(img_perturbed_uint8))
                images = torch.stack(perturbed, dim=0)
            images = images.to(device)
            head_out = model(images)
            preds = head_out.gender.argmax(dim=1).cpu().numpy()
            all_predictions.extend(int(p) for p in preds)
            all_gender_labels.extend(int(g) for g in batch["gender"].numpy())
            all_race_labels.extend(int(r) for r in batch["race"].numpy())

    pred_arr = np.array(all_predictions)
    gender_arr = np.array(all_gender_labels)
    race_arr = np.array(all_race_labels)

    overall_acc = float((pred_arr == gender_arr).mean())
    per_race: dict[int, float] = {}
    for race_idx in range(N_RACES):
        mask = race_arr == race_idx
        if mask.sum() == 0:
            per_race[race_idx] = float("nan")
        else:
            per_race[race_idx] = float((pred_arr[mask] == gender_arr[mask]).mean())

    name = spec.name if spec is not None else "clean"
    description = spec.description if spec is not None else "No perturbation"
    return PerturbationOutcome(
        name=name,
        description=description,
        overall_accuracy=overall_acc,
        per_race_accuracy=per_race,
        n_samples=len(pred_arr),
    )


def _build_results_dict(outcomes: list[PerturbationOutcome]) -> dict[str, Any]:
    """Aggregate the per-perturbation outcomes into one JSON-serialisable dict."""
    return {
        "perturbations": [
            {
                "name": o.name,
                "description": o.description,
                "overall_accuracy": o.overall_accuracy,
                "per_race_accuracy": {str(k): v for k, v in o.per_race_accuracy.items()},
                "n_samples": o.n_samples,
            }
            for o in outcomes
        ],
        "race_labels": list(RACE_LABELS),
    }


def _plot_robustness_heatmap(outcomes: list[PerturbationOutcome], output_path: Path) -> None:
    """Render the (perturbations x races) accuracy heatmap."""
    fig, ax = plt.subplots(figsize=(10, 5))
    matrix = np.zeros((len(outcomes), N_RACES))
    for row_idx, o in enumerate(outcomes):
        for col_idx in range(N_RACES):
            matrix[row_idx, col_idx] = o.per_race_accuracy.get(col_idx, float("nan"))

    im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(N_RACES))
    ax.set_xticklabels(RACE_LABELS, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(outcomes)))
    ax.set_yticklabels([o.name for o in outcomes], fontsize=9)
    for row_idx in range(len(outcomes)):
        for col_idx in range(N_RACES):
            ax.text(
                col_idx,
                row_idx,
                f"{matrix[row_idx, col_idx]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )
    fig.colorbar(im, ax=ax, label="Gender accuracy")
    ax.set_title("Robustness: gender accuracy by perturbation x race", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_drop_per_race(
    clean: PerturbationOutcome,
    perturbed: list[PerturbationOutcome],
    output_path: Path,
) -> None:
    """Bar chart of the worst-perturbation drop per race."""
    drops = np.zeros((len(perturbed), N_RACES))
    for row_idx, o in enumerate(perturbed):
        for col_idx in range(N_RACES):
            clean_acc = clean.per_race_accuracy.get(col_idx, float("nan"))
            perturbed_acc = o.per_race_accuracy.get(col_idx, float("nan"))
            drops[row_idx, col_idx] = clean_acc - perturbed_acc

    avg_drop_per_race = drops.mean(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(RACE_LABELS, avg_drop_per_race, color="coral")
    ax.set_ylabel("Average accuracy drop under perturbation")
    ax.set_title("Mean robustness gap relative to clean baseline, by race")
    ax.tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, avg_drop_per_race, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.005,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@app.command()
def main(
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", help="Path to a trained baseline best.pt."),
    ] = DEFAULT_CHECKPOINT,
    figures_dir: Annotated[
        Path, typer.Option("--figures-dir", help="Where to write figures.")
    ] = DEFAULT_FIGURES_DIR,
    outputs_dir: Annotated[
        Path, typer.Option("--outputs-dir", help="Where to write the JSON.")
    ] = DEFAULT_OUTPUTS_DIR,
    seed: Annotated[int, typer.Option("--seed", help="Master random seed.")] = 42,
    batch_size: Annotated[int, typer.Option("--batch-size", help="DataLoader batch size.")] = 32,
) -> None:
    """Run Phase 5.C: gender accuracy under standard image perturbations."""
    configure_logging("INFO")
    set_global_seed(seed)

    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = outputs_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("PHASE 5.C - Robustness analysis")
    logger.info("=" * 60)
    logger.info("Checkpoint  : {}", checkpoint)
    logger.info("Outputs dir : {}", run_dir)
    logger.info("Figures dir : {}", figures_dir)

    device = get_device()
    logger.info("Compute device: {}", device)
    model = build_baseline_model(pretrained=False)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device).eval()
    logger.info("Loaded checkpoint at epoch {}", state.get("epoch", "?"))

    datamodule = FairFaceDataModule(
        seed=seed,
        num_workers=0,
        subsample_size=None,
        batch_size=batch_size,
    )
    datamodule.prepare_data()
    datamodule.setup()
    dataloader = datamodule.test_dataloader()

    catalogue = build_perturbation_catalogue()

    # 1. Clean baseline (reference).
    logger.info("Evaluating CLEAN baseline...")
    clean = _evaluate_under_perturbation(
        model=model, dataloader=dataloader, spec=None, device=device
    )
    logger.info(
        "  clean: overall={:.4f}, per-race acc range={:.4f}-{:.4f}",
        clean.overall_accuracy,
        min(clean.per_race_accuracy.values()),
        max(clean.per_race_accuracy.values()),
    )

    # 2. Each perturbation in canonical order.
    perturbed: list[PerturbationOutcome] = []
    for name in PERTURBATION_NAMES:
        spec = catalogue[name]
        logger.info("Evaluating perturbation '{}'...", name)
        outcome = _evaluate_under_perturbation(
            model=model, dataloader=dataloader, spec=spec, device=device
        )
        logger.info(
            "  {}: overall={:.4f} (vs clean {:.4f})",
            name,
            outcome.overall_accuracy,
            clean.overall_accuracy,
        )
        perturbed.append(outcome)

    # 3. Persist the JSON.
    all_outcomes = [clean, *perturbed]
    results = _build_results_dict(all_outcomes)
    json_path = run_dir / "robustness_results.json"
    json_path.write_text(json.dumps(results, indent=2))
    logger.info("Wrote {}", json_path)

    # 4. Figures.
    heatmap_path = figures_dir / "robustness_heatmap.png"
    _plot_robustness_heatmap(all_outcomes, heatmap_path)
    logger.info("Wrote {}", heatmap_path)

    drop_path = figures_dir / "robustness_drop_per_race.png"
    _plot_drop_per_race(clean, perturbed, drop_path)
    logger.info("Wrote {}", drop_path)

    logger.info("=" * 60)


if __name__ == "__main__":
    app()
