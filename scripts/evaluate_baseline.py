"""CLI entry point for evaluating a trained FairFace baseline.

Loads a checkpoint produced by ``scripts/train_baseline.py``, runs
inference on the canonical test set (8,672 samples on Stage 1), and
produces:

- ``evaluation_overall.json``     -- per-task metrics with 95% CI
- ``evaluation_per_group.json``   -- per-race accuracy on gender prediction
- ``evaluation_bootstrap.json``   -- bootstrap CI + p-value on the gap
- ``baseline_per_group_accuracy.png``
- ``baseline_confusion_matrices.png``

Usage:
    python scripts/evaluate_baseline.py --checkpoint outputs/baseline/<ts>/best.pt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import typer
from loguru import logger
from sklearn.metrics import confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.data.datamodule import FairFaceDataModule  # noqa: E402
from facet_fairness.data.schema import (  # noqa: E402
    AGE_LABELS,
    GENDER_LABELS,
    RACE_LABELS,
)
from facet_fairness.evaluation.bootstrap import (  # noqa: E402
    bootstrap_fairness_gap,
)
from facet_fairness.evaluation.metrics_extended import (  # noqa: E402
    compute_extended_metrics,
)
from facet_fairness.evaluation.test_eval import run_inference  # noqa: E402
from facet_fairness.models.mobilenet import build_baseline_model  # noqa: E402
from facet_fairness.utils.device import get_device, log_device_info  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "fairface" / "hf_cache_0_25"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Threshold above which colormap cells are dark enough that text
# annotations should be rendered in white for readability.
_DARK_CELL_THRESHOLD: float = 0.5

app = typer.Typer(add_completion=False, no_args_is_help=False)


def _per_group_gender_accuracy(
    *,
    gender_preds: np.ndarray[Any, Any],
    gender_labels: np.ndarray[Any, Any],
    race_labels: np.ndarray[Any, Any],
) -> dict[str, dict[str, float | int | str]]:
    """For each race subgroup, accuracy on gender prediction with 95% CI."""
    out: dict[str, dict[str, float | int | str]] = {}
    correct = (gender_preds == gender_labels).astype(np.int64)
    for race_idx, race_name in enumerate(RACE_LABELS):
        mask = race_labels == race_idx
        n = int(mask.sum())
        if n == 0:
            continue
        successes = int(correct[mask].sum())
        from facet_fairness.evaluation.metrics_extended import wilson_interval

        ci = wilson_interval(successes=successes, n=n)
        out[race_name] = ci.to_dict()
    return out


def _plot_per_group_accuracy(
    per_group: dict[str, dict[str, float | int | str]],
    output_path: Path,
) -> None:
    """Bar chart of per-race gender accuracy with 95% CI error bars."""
    names = list(per_group.keys())
    points = [float(per_group[n]["point"]) for n in names]
    lowers = [float(per_group[n]["lower"]) for n in names]
    uppers = [float(per_group[n]["upper"]) for n in names]
    err_lower = [p - lo for p, lo in zip(points, lowers, strict=True)]
    err_upper = [up - p for up, p in zip(uppers, points, strict=True)]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    bars = ax.bar(x, points, yerr=[err_lower, err_upper], capsize=4, color="#3a7ca5")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Gender prediction accuracy")
    ax.set_title("Per-race gender accuracy with 95% Wilson CI")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    # Annotate each bar with its numeric value, placed above the upper CI.
    for bar, p_val, up_val in zip(bars, points, uppers, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            up_val + 0.015,
            f"{p_val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(
    *,
    race_preds: np.ndarray[Any, Any],
    race_labels: np.ndarray[Any, Any],
    gender_preds: np.ndarray[Any, Any],
    gender_labels: np.ndarray[Any, Any],
    age_preds: np.ndarray[Any, Any],
    age_labels: np.ndarray[Any, Any],
    output_path: Path,
) -> None:
    """Three-panel figure of normalized confusion matrices per task."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    tasks = (
        ("Race", race_preds, race_labels, RACE_LABELS),
        ("Gender", gender_preds, gender_labels, GENDER_LABELS),
        ("Age", age_preds, age_labels, AGE_LABELS),
    )
    for ax, (title, preds, labels, class_names) in zip(axes, tasks, strict=True):
        cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))), normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_title(f"{title} (row-normalized)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        # Annotate each cell with its numeric value; use white text on
        # dark cells (>= 0.5) and black on light cells for readability.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                value = cm[i, j]
                color = "white" if value >= _DARK_CELL_THRESHOLD else "black"
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7,
                )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@app.command()
def main(  # noqa: PLR0915 -- CLI orchestrator, splitting into helpers reduces clarity
    checkpoint: Annotated[Path, typer.Option("--checkpoint", help="Path to best.pt or last.pt")],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Where JSON reports are written (default: checkpoint parent).",
        ),
    ] = None,
    figures_dir: Annotated[
        Path,
        typer.Option("--figures-dir", help="Where matplotlib figures are written."),
    ] = DEFAULT_FIGURES_DIR,
    batch_size: Annotated[int, typer.Option("--batch-size", help="DataLoader batch size.")] = 32,
    num_workers: Annotated[int, typer.Option("--num-workers", help="DataLoader workers.")] = 4,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="HuggingFace dataset cache.")
    ] = DEFAULT_CACHE_DIR,
    splits_dir: Annotated[
        Path, typer.Option("--splits-dir", help="Stratified splits cache.")
    ] = DEFAULT_SPLITS_DIR,
    bootstrap_resamples: Annotated[
        int,
        typer.Option("--bootstrap-resamples", help="Number of bootstrap replicates."),
    ] = 1000,
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = 42,
) -> None:
    """Evaluate a trained baseline on the canonical FairFace test set."""
    configure_logging("INFO")
    if output_dir is None:
        output_dir = checkpoint.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FairFace baseline evaluation")
    logger.info("=" * 60)
    logger.info("Checkpoint: {}", checkpoint)
    logger.info("Output dir: {}", output_dir)
    logger.info("Figures dir: {}", figures_dir)

    device = get_device()
    log_device_info(device)

    logger.info("Building data module (full canonical splits)...")
    datamodule = FairFaceDataModule(
        cache_dir=cache_dir,
        splits_dir=splits_dir,
        subsample_size=None,  # full canonical pool
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )
    datamodule.prepare_data()
    datamodule.setup()
    logger.info("Test set size: {:,}", len(datamodule.splits.test))

    logger.info("Building model and loading checkpoint...")
    model = build_baseline_model(pretrained=False, freeze_backbone=False)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device)
    logger.info(
        "Loaded best.pt @ epoch {} (val_loss = {:.4f})",
        state["epoch"],
        state["val_loss"],
    )

    logger.info("Running inference on test set...")
    inf = run_inference(model=model, dataloader=datamodule.test_dataloader(), device=device)
    logger.info("Inference complete. {} samples processed.", inf.n_samples)

    logger.info("Computing extended metrics...")
    race_metrics = compute_extended_metrics(
        predictions=inf.race_predictions,
        labels=inf.race_labels,
        probabilities=inf.race_probabilities,
    )
    gender_metrics = compute_extended_metrics(
        predictions=inf.gender_predictions,
        labels=inf.gender_labels,
        probabilities=inf.gender_probabilities,
    )
    age_metrics = compute_extended_metrics(
        predictions=inf.age_predictions,
        labels=inf.age_labels,
        probabilities=inf.age_probabilities,
    )

    overall = {
        "checkpoint": str(checkpoint),
        "epoch": int(state["epoch"]),
        "val_loss": float(state["val_loss"]),
        "n_test_samples": inf.n_samples,
        "race": race_metrics.to_dict(),
        "gender": gender_metrics.to_dict(),
        "age": age_metrics.to_dict(),
    }

    overall_path = output_dir / "evaluation_overall.json"
    overall_path.write_text(json.dumps(overall, indent=2))
    logger.info("Wrote {}", overall_path)

    logger.info("Computing per-race gender accuracy with 95% CIs...")
    gender_preds_np = inf.gender_predictions.cpu().numpy()
    gender_labels_np = inf.gender_labels.cpu().numpy()
    race_labels_np = inf.race_labels.cpu().numpy()
    per_group = _per_group_gender_accuracy(
        gender_preds=gender_preds_np,
        gender_labels=gender_labels_np,
        race_labels=race_labels_np,
    )
    per_group_path = output_dir / "evaluation_per_group.json"
    per_group_path.write_text(json.dumps(per_group, indent=2))
    logger.info("Wrote {}", per_group_path)

    logger.info("Bootstrapping per-race gender accuracy gap...")
    correct = (gender_preds_np == gender_labels_np).astype(np.int64)
    boot = bootstrap_fairness_gap(
        correct=correct,
        sensitive=race_labels_np,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    boot_path = output_dir / "evaluation_bootstrap.json"
    boot_path.write_text(json.dumps(boot.to_dict(), indent=2))
    logger.info("Wrote {}", boot_path)

    logger.info("Generating figures...")
    fig1 = figures_dir / "baseline_per_group_accuracy.png"
    _plot_per_group_accuracy(per_group, fig1)
    logger.info("Wrote {}", fig1)

    fig2 = figures_dir / "baseline_confusion_matrices.png"
    _plot_confusion_matrices(
        race_preds=inf.race_predictions.cpu().numpy(),
        race_labels=race_labels_np,
        gender_preds=gender_preds_np,
        gender_labels=gender_labels_np,
        age_preds=inf.age_predictions.cpu().numpy(),
        age_labels=inf.age_labels.cpu().numpy(),
        output_path=fig2,
    )
    logger.info("Wrote {}", fig2)

    logger.info("=" * 60)
    logger.info("Evaluation complete.")
    logger.info(
        "Race accuracy   : {:.4f} [95% CI: {:.4f}, {:.4f}]",
        race_metrics.accuracy.point,
        race_metrics.accuracy.lower,
        race_metrics.accuracy.upper,
    )
    logger.info(
        "Gender accuracy : {:.4f} [95% CI: {:.4f}, {:.4f}]",
        gender_metrics.accuracy.point,
        gender_metrics.accuracy.lower,
        gender_metrics.accuracy.upper,
    )
    logger.info(
        "Age accuracy    : {:.4f} [95% CI: {:.4f}, {:.4f}]",
        age_metrics.accuracy.point,
        age_metrics.accuracy.lower,
        age_metrics.accuracy.upper,
    )
    logger.info(
        "Race x Gender accuracy gap: {:.4f} [95% CI: {:.4f}, {:.4f}], p={:.4f}",
        boot.observed,
        boot.ci_lower,
        boot.ci_upper,
        boot.p_value_zero,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
