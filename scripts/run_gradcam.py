"""Generate per-race Grad-CAM saliency grids (Phase 4.C).

Loads a trained baseline checkpoint, samples a stratified set of test
images (4 per (race, gender) cell -> 56 images), runs Grad-CAM on the
predicted gender class for each, and produces a 7-row x 8-col
visualisation: rows are race, columns are 4 male + 4 female samples.

Each cell shows the input face overlaid with its Grad-CAM heatmap. The
goal is to inspect whether the baseline relies on the same spatial
regions across races when predicting gender (a fairness-relevant
qualitative diagnostic complementing the quantitative gap analyses
of Phase 3).

Usage:
    python scripts/run_gradcam.py \
        --checkpoint outputs/baseline/20260509_132002/best.pt
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Any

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
from facet_fairness.interpretability.gradcam import GradCAMExtractor  # noqa: E402
from facet_fairness.models.mobilenet import build_baseline_model  # noqa: E402
from facet_fairness.utils.device import get_device  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.seeds import set_global_seed  # noqa: E402

DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "baseline" / "20260509_132002" / "best.pt"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# FairFace race-class labels in canonical order (matches Phase 1 EDA).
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
N_SAMPLES_PER_GENDER: int = 4
HEATMAP_ALPHA: float = 0.45  # Heatmap transparency over the original face.

app = typer.Typer(add_completion=False, no_args_is_help=False)


def _denormalise(image: torch.Tensor) -> np.ndarray[Any, Any]:
    """Reverse the ImageNet mean/std normalisation for display."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = image.detach().cpu() * std + mean
    img = img.clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def _sample_per_cell(
    dataset: object,
    n_per_gender: int,
    rng: np.random.Generator,
) -> dict[tuple[int, int], list[int]]:
    """Sample ``n_per_gender`` indices per (race, gender) cell.

    Returns a dict keyed by (race_idx, gender_idx) mapping to a list
    of dataset row indices.
    """
    race_arr = dataset.get_label_array("race")  # type: ignore[attr-defined]
    gender_arr = dataset.get_label_array("gender")  # type: ignore[attr-defined]

    cells: dict[tuple[int, int], list[int]] = {}
    for race_idx in range(N_RACES):
        for gender_idx in range(2):
            mask = (race_arr == race_idx) & (gender_arr == gender_idx)
            indices = np.where(mask)[0]
            if len(indices) < n_per_gender:
                logger.warning(
                    "Cell race={} gender={} has only {} samples (need {}).",
                    race_idx,
                    gender_idx,
                    len(indices),
                    n_per_gender,
                )
                cells[(race_idx, gender_idx)] = list(indices)
            else:
                chosen = rng.choice(indices, size=n_per_gender, replace=False)
                cells[(race_idx, gender_idx)] = sorted(int(i) for i in chosen)
    return cells


def _render_grid(
    cells: dict[tuple[int, int], list[int]],
    dataset: object,
    extractor: GradCAMExtractor,
    device: torch.device,
    output_path: Path,
) -> None:
    """Build the 7-row x 8-col PNG grid and save it."""
    n_cols = 2 * N_SAMPLES_PER_GENDER
    fig, axes = plt.subplots(N_RACES, n_cols, figsize=(n_cols * 1.6, N_RACES * 1.8), squeeze=False)

    for race_idx, race_label in enumerate(RACE_LABELS):
        for col_offset, gender_idx in enumerate((0, 1)):
            indices = cells.get((race_idx, gender_idx), [])
            for sample_pos, dataset_idx in enumerate(indices[:N_SAMPLES_PER_GENDER]):
                ax = axes[race_idx][col_offset * N_SAMPLES_PER_GENDER + sample_pos]
                sample = dataset[dataset_idx]  # type: ignore[index]
                image = sample["image"].to(device)
                # Predicted gender class is what we explain.
                with torch.no_grad():
                    pred_logits = extractor.model(image.unsqueeze(0)).gender
                    predicted_class = int(pred_logits.argmax(dim=1).item())
                result = extractor(image, target_class=predicted_class, target_task="gender")
                rgb = _denormalise(image)
                ax.imshow(rgb)
                ax.imshow(result.heatmap, cmap="jet", alpha=HEATMAP_ALPHA)
                ax.set_xticks([])
                ax.set_yticks([])
                if sample_pos == 0 and col_offset == 0:
                    ax.set_ylabel(race_label, fontsize=8)
                if race_idx == 0 and sample_pos == 0:
                    label = "Male" if gender_idx == 0 else "Female"
                    ax.set_title(label, fontsize=9)

    fig.suptitle(
        "Grad-CAM heatmaps for predicted gender, stratified by race",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


@app.command()
def main(
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", help="Path to a trained baseline best.pt or last.pt."),
    ] = DEFAULT_CHECKPOINT,
    figures_dir: Annotated[
        Path,
        typer.Option("--figures-dir", help="Where to write the gradcam grid."),
    ] = DEFAULT_FIGURES_DIR,
    seed: Annotated[int, typer.Option("--seed", help="Master random seed.")] = 42,
) -> None:
    """Run Phase 4.C: per-race Grad-CAM grid on the baseline checkpoint."""
    configure_logging("INFO")
    set_global_seed(seed)

    figures_dir.mkdir(parents=True, exist_ok=True)
    output_path = figures_dir / "gradcam_per_race.png"

    logger.info("=" * 60)
    logger.info("PHASE 4.C - Per-race Grad-CAM grid")
    logger.info("=" * 60)
    logger.info("Checkpoint  : {}", checkpoint)
    logger.info("Output      : {}", output_path)

    # 1. Load the model.
    device = get_device()
    logger.info("Compute device: {}", device)
    model = build_baseline_model(pretrained=False)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device).eval()
    logger.info("Loaded checkpoint at epoch {}", state.get("epoch", "?"))

    # 2. Set up the test dataset (no augmentation).
    datamodule = FairFaceDataModule(seed=seed, num_workers=0, subsample_size=None, batch_size=1)
    datamodule.prepare_data()
    datamodule.setup()
    test_dataset = datamodule.test_dataset
    logger.info("Test set size: {}", len(test_dataset))  # type: ignore[arg-type]

    # 3. Stratified sampling per (race, gender) cell.
    rng = np.random.default_rng(seed)
    cells = _sample_per_cell(test_dataset, n_per_gender=N_SAMPLES_PER_GENDER, rng=rng)
    logger.info("Sampled {} (race, gender) cells", len(cells))

    # 4. Build the Grad-CAM extractor on the last conv block.
    target_layer = model.features[-1]
    extractor = GradCAMExtractor(model=model, target_layer=target_layer)

    # 5. Render and save the grid.
    logger.info("Rendering Grad-CAM grid...")
    _render_grid(
        cells=cells,
        dataset=test_dataset,
        extractor=extractor,
        device=device,
        output_path=output_path,
    )
    logger.info("Wrote {}", output_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
