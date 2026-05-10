"""Per-race ECE analysis with reliability diagrams (Phase 6.C).

Loads a trained baseline checkpoint and computes:
  - Overall expected calibration error (ECE) on the gender prediction task.
  - Per-race ECE with reliability diagrams (one panel per race).
  - The race ECE gap (max - min) as a complementary fairness metric to
    the accuracy gap measured in Phase 2 (Hardt et al. 2016 noted that
    calibration and equalized odds are mutually exclusive in general,
    so per-group ECE captures a fairness dimension that accuracy gaps
    miss; Pleiss et al. NeurIPS 2017).

Outputs:
  - reports/figures/reliability_diagrams_per_race.png : 7-panel grid
    of per-race reliability diagrams.
  - reports/calibration_results.json : per-race ECE values and the gap.

Usage:
    python scripts/run_calibration_analysis.py \
        --checkpoint outputs/baseline/20260509_132002/best.pt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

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
from facet_fairness.evaluation.test_eval import run_inference  # noqa: E402
from facet_fairness.metrics.calibration import (  # noqa: E402
    PerGroupECEResult,
    compute_ece,
    compute_per_group_ece,
)
from facet_fairness.models.mobilenet import build_baseline_model  # noqa: E402
from facet_fairness.utils.device import get_device  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.seeds import set_global_seed  # noqa: E402

DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "baseline" / "20260509_132002" / "best.pt"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

# FairFace race-class labels in canonical order.
RACE_LABELS: tuple[str, ...] = (
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
)

app = typer.Typer(add_completion=False, no_args_is_help=False)


def _plot_reliability_diagrams(per_group_result: PerGroupECEResult, output_path: Path) -> None:
    """Render a 7-panel grid of per-race reliability diagrams."""
    n_cols = 4
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 3.5), squeeze=False)

    for race_idx, race_label in enumerate(RACE_LABELS):
        row = race_idx // n_cols
        col = race_idx % n_cols
        ax = axes[row][col]

        ece_result = per_group_result.per_group_results.get(race_idx)
        if ece_result is None:
            ax.text(0.5, 0.5, "no data", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            continue

        bin_centers: list[float] = []
        bin_accs: list[float] = []
        bin_confs: list[float] = []
        for b in ece_result.bins:
            if b.n_samples == 0:
                continue
            bin_centers.append((b.lower + b.upper) / 2.0)
            bin_accs.append(b.mean_accuracy)
            bin_confs.append(b.mean_confidence)

        # Diagonal (perfect calibration).
        ax.plot([0, 1], [0, 1], "--", color="grey", alpha=0.5, label="perfect")
        # Bars: bar height = accuracy, bar position = confidence.
        ax.bar(
            bin_centers,
            bin_accs,
            width=0.08,
            alpha=0.7,
            edgecolor="black",
            color="steelblue",
            label="accuracy",
        )
        # Overlay the gap.
        for center, acc, conf in zip(bin_centers, bin_accs, bin_confs, strict=True):
            ax.plot([center, center], [acc, conf], "-", color="red", alpha=0.6)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_title(
            f"{race_label}\nECE = {ece_result.ece:.3f}",
            fontsize=10,
        )
        ax.set_xlabel("Confidence", fontsize=8)
        ax.set_ylabel("Accuracy", fontsize=8)
        ax.tick_params(labelsize=7)

    # Hide the unused subplot (we have 7 races and 8 cells).
    axes[1][3].axis("off")

    fig.suptitle(
        "Per-race reliability diagrams for gender prediction "
        f"(ECE gap = {per_group_result.gap:.3f})",
        fontsize=12,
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
    reports_dir: Annotated[
        Path, typer.Option("--reports-dir", help="Where to write the JSON.")
    ] = DEFAULT_REPORTS_DIR,
    seed: Annotated[int, typer.Option("--seed", help="Master random seed.")] = 42,
    n_bins: Annotated[int, typer.Option("--n-bins", help="Number of confidence bins.")] = 10,
) -> None:
    """Run Phase 6.C: per-race ECE analysis on the baseline checkpoint."""
    configure_logging("INFO")
    set_global_seed(seed)

    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("PHASE 6.C - Per-race calibration analysis")
    logger.info("=" * 60)
    logger.info("Checkpoint  : {}", checkpoint)
    logger.info("Figures dir : {}", figures_dir)

    device = get_device()
    logger.info("Compute device: {}", device)
    model = build_baseline_model(pretrained=False)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device).eval()
    logger.info("Loaded checkpoint at epoch {}", state.get("epoch", "?"))

    datamodule = FairFaceDataModule(seed=seed, num_workers=0, subsample_size=None, batch_size=32)
    datamodule.prepare_data()
    datamodule.setup()

    # Inference on test set.
    logger.info("Running inference on test set...")
    result = run_inference(
        model=model,
        dataloader=datamodule.test_dataloader(),
        device=device,
    )

    # Extract gender confidences and correctness.
    gender_softmax = torch.softmax(result.gender_logits, dim=1).cpu().numpy()
    gender_predictions = result.gender_logits.argmax(dim=1).cpu().numpy()
    gender_labels = result.gender_labels.cpu().numpy()
    race_labels = result.race_labels.cpu().numpy()
    confidences = gender_softmax.max(axis=1)
    correctness = (gender_predictions == gender_labels).astype(np.float64)

    logger.info("Inference complete: {} samples", len(confidences))

    # Overall ECE.
    overall = compute_ece(confidences=confidences, correctness=correctness, n_bins=n_bins)
    logger.info("Overall ECE: {:.4f} ({} bins)", overall.ece, n_bins)

    # Per-race ECE.
    per_race = compute_per_group_ece(
        confidences=confidences,
        correctness=correctness,
        sensitive=race_labels,
        n_bins=n_bins,
    )
    logger.info("Per-race ECE results:")
    for race_idx in range(len(RACE_LABELS)):
        race_label = RACE_LABELS[race_idx]
        ece = per_race.per_group_ece.get(race_idx, float("nan"))
        flagged = " [low-conf]" if race_idx in per_race.low_confidence_groups else ""
        logger.info("  {:<20s} ECE = {:.4f}{}", race_label, ece, flagged)

    logger.info(
        "ECE gap (max - min) = {:.4f}  worst={}  best={}",
        per_race.gap,
        RACE_LABELS[per_race.worst_group],
        RACE_LABELS[per_race.best_group],
    )

    # Persist JSON.
    results_dict = {
        "overall_ece": overall.ece,
        "n_bins": n_bins,
        "n_samples": overall.n_samples,
        "per_race_ece": {
            RACE_LABELS[race_idx]: per_race.per_group_ece.get(race_idx, None)
            for race_idx in range(len(RACE_LABELS))
        },
        "ece_gap": per_race.gap,
        "worst_race": RACE_LABELS[per_race.worst_group],
        "best_race": RACE_LABELS[per_race.best_group],
        "low_confidence_races": [RACE_LABELS[g] for g in per_race.low_confidence_groups],
    }
    json_path = reports_dir / "calibration_results.json"
    json_path.write_text(json.dumps(results_dict, indent=2))
    logger.info("Wrote {}", json_path)

    # Reliability diagrams.
    figure_path = figures_dir / "reliability_diagrams_per_race.png"
    _plot_reliability_diagrams(per_race, figure_path)
    logger.info("Wrote {}", figure_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
