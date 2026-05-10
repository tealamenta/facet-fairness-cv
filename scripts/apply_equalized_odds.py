"""CLI entry point for post-hoc equalized-odds calibration (Phase 3.E.4).

This script does not retrain the model. Instead it:
  1. Loads the trained baseline checkpoint (from Phase 2.F).
  2. Runs inference on the validation set to collect (predictions,
     true gender labels, race labels).
  3. Fits an EqualizedOddsCalibrator (Phase 3.D) on those validation
     predictions to learn per-race decision thresholds enforcing TPR
     and FPR parity across race subgroups.
  4. Runs inference on the test set and applies the fitted calibrator
     to obtain calibrated gender predictions.
  5. Evaluates calibrated predictions with the same metrics as the
     baseline (Phase 2.G): Wilson 95 percent CIs, per-race accuracy,
     race x gender accuracy gap with bootstrap p-value.
  6. Saves outputs to outputs/equalized_odds/<UTC timestamp>/.

References:
    Hardt, M., Price, E., Srebro, N. (2016). Equality of Opportunity in
        Supervised Learning. NeurIPS.
"""

from __future__ import annotations

import json
import pickle  # nosec B403 B301 -- trusted local calibrator persistence only
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.data.datamodule import FairFaceDataModule  # noqa: E402
from facet_fairness.evaluation.bootstrap import (  # noqa: E402
    bootstrap_fairness_gap,
    per_group_accuracy_gap,
)
from facet_fairness.evaluation.metrics_extended import (  # noqa: E402
    accuracy_with_ci,
)
from facet_fairness.evaluation.test_eval import run_inference  # noqa: E402
from facet_fairness.fairness.equalized_odds import (  # noqa: E402
    EqualizedOddsCalibrator,
)
from facet_fairness.models.mobilenet import build_baseline_model  # noqa: E402
from facet_fairness.utils.device import get_device, log_device_info  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.seeds import set_global_seed  # noqa: E402

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "fairface" / "hf_cache_0_25"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "equalized_odds"

app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(  # noqa: PLR0915
    checkpoint: Annotated[
        Path,
        typer.Option(
            "--checkpoint",
            help="Path to a trained baseline best.pt (from Phase 2.F).",
        ),
    ],
    constraint: Annotated[
        str,
        typer.Option(
            "--constraint",
            help="Fairness constraint enforced by fairlearn.",
        ),
    ] = "equalized_odds",
    batch_size: Annotated[int, typer.Option("--batch-size", help="Inference batch size.")] = 32,
    num_workers: Annotated[
        int, typer.Option("--num-workers", help="DataLoader workers (0 on MPS).")
    ] = 0,
    n_bootstrap: Annotated[
        int,
        typer.Option(
            "--n-bootstrap",
            help="Bootstrap resamples for CI on the fairness gap.",
        ),
    ] = 1000,
    seed: Annotated[int, typer.Option("--seed", help="Master random seed.")] = 42,
    subsample_size: Annotated[
        int | None,
        typer.Option(
            "--subsample-size",
            help="Stratified train subsample (val/test always full).",
        ),
    ] = 10_000,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="HuggingFace dataset cache.")
    ] = DEFAULT_CACHE_DIR,
    splits_dir: Annotated[
        Path, typer.Option("--splits-dir", help="Stratified splits cache.")
    ] = DEFAULT_SPLITS_DIR,
    outputs_dir: Annotated[
        Path, typer.Option("--outputs-dir", help="Run output root.")
    ] = DEFAULT_OUTPUTS_DIR,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Reduce log verbosity.")] = False,
) -> None:
    """Apply post-hoc equalized-odds calibration to a trained baseline."""
    configure_logging("WARNING" if quiet else "INFO")
    set_global_seed(seed)

    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = outputs_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FairFace EQUALIZED ODDS post-processing (Hardt et al. 2016)")
    logger.info("=" * 60)
    logger.info("Checkpoint   : {}", checkpoint)
    logger.info("Constraint   : {}", constraint)
    logger.info("Run dir      : {}", run_dir)
    logger.info("N bootstrap  : {}", n_bootstrap)
    logger.info("Seed         : {}", seed)

    device = get_device()
    log_device_info(device)

    # 1. Load model + checkpoint --------------------------------------------
    logger.info("Loading baseline checkpoint...")
    state = torch.load(checkpoint, weights_only=True, map_location=device)
    model = build_baseline_model(pretrained=False, freeze_backbone=False)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device).eval()
    logger.info("Loaded best.pt from epoch {}", state.get("epoch", "?"))

    # 2. Build datamodule + run inference on val/test ------------------------
    logger.info("Building data module...")
    datamodule = FairFaceDataModule(
        cache_dir=cache_dir,
        splits_dir=splits_dir,
        subsample_size=subsample_size,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
    )
    datamodule.prepare_data()
    datamodule.setup()

    logger.info("Running inference on validation set...")
    val_result = run_inference(
        model=model,
        dataloader=datamodule.val_dataloader(),
        device=device,
    )
    logger.info("Running inference on test set...")
    test_result = run_inference(
        model=model,
        dataloader=datamodule.test_dataloader(),
        device=device,
    )

    # We pass continuous P(Female) scores to fairlearn rather than binary
    # predictions. With binary inputs, ThresholdOptimizer can only choose
    # to keep or flip each prediction, which collapses gender accuracy
    # to chance level. Continuous scores let it learn meaningful per-race
    # decision thresholds.
    val_gender_scores = torch.softmax(val_result.gender_logits, dim=1)[:, 1].cpu().numpy()
    val_gender_labels = val_result.gender_labels.cpu().numpy().astype(np.int64)
    val_race_labels = val_result.race_labels.cpu().numpy().astype(np.int64)

    test_gender_scores = torch.softmax(test_result.gender_logits, dim=1)[:, 1].cpu().numpy()
    test_gender_labels = test_result.gender_labels.cpu().numpy().astype(np.int64)
    test_race_labels = test_result.race_labels.cpu().numpy().astype(np.int64)

    # 3. Fit calibrator on val ----------------------------------------------
    logger.info("Fitting EqualizedOddsCalibrator on validation set...")
    calibrator = EqualizedOddsCalibrator(constraint=constraint)
    calibrator.fit(
        scores=val_gender_scores,
        labels=val_gender_labels,
        sensitive=val_race_labels,
    )
    report = calibrator.report()
    logger.info(
        "Calibrator fitted on {} val samples across {} race groups",
        report.n_train_samples,
        report.n_groups,
    )

    # 4. Apply on test ------------------------------------------------------
    logger.info("Applying calibrator to test set...")
    calibrated_test_preds = calibrator.predict(
        scores=test_gender_scores,
        sensitive=test_race_labels,
    )

    # 5. Evaluate -----------------------------------------------------------
    logger.info("Computing metrics on calibrated test predictions...")
    overall_ci = accuracy_with_ci(
        predictions=torch.from_numpy(calibrated_test_preds),
        labels=torch.from_numpy(test_gender_labels),
    )
    correct = (calibrated_test_preds == test_gender_labels).astype(np.int64)
    gap = per_group_accuracy_gap(correct=correct, sensitive=test_race_labels)
    bootstrap = bootstrap_fairness_gap(
        correct=correct,
        sensitive=test_race_labels,
        n_resamples=n_bootstrap,
        seed=seed,
    )

    # Per-race accuracy with sample sizes
    per_group: dict[int, dict[str, float]] = {}
    for r in np.unique(test_race_labels):
        mask = test_race_labels == r
        n = int(mask.sum())
        if n == 0:
            continue
        ci = accuracy_with_ci(
            predictions=torch.from_numpy(calibrated_test_preds[mask]),
            labels=torch.from_numpy(test_gender_labels[mask]),
        )
        per_group[int(r)] = {
            "n": n,
            "accuracy": ci.point,
            "ci_low": ci.lower,
            "ci_high": ci.upper,
        }

    # 6. Save ---------------------------------------------------------------
    overall_path = run_dir / "evaluation_overall.json"
    overall_path.write_text(
        json.dumps(
            {
                "task": "gender",
                "method": "equalized_odds_postprocess",
                "constraint": constraint,
                "n_test_samples": int(test_gender_labels.size),
                "accuracy": overall_ci.point,
                "accuracy_ci_low": overall_ci.lower,
                "accuracy_ci_high": overall_ci.upper,
                "race_gender_gap": float(gap),
            },
            indent=2,
        )
    )
    logger.info("Wrote {}", overall_path)

    per_group_path = run_dir / "evaluation_per_group.json"
    per_group_path.write_text(json.dumps(per_group, indent=2))
    logger.info("Wrote {}", per_group_path)

    bootstrap_path = run_dir / "evaluation_bootstrap.json"
    bootstrap_path.write_text(
        json.dumps(
            {
                "metric": "race_gender_accuracy_gap",
                "observed": bootstrap.observed,
                "ci_lower": bootstrap.ci_lower,
                "ci_upper": bootstrap.ci_upper,
                "p_value_zero": bootstrap.p_value_zero,
                "n_resamples": bootstrap.n_resamples,
                "alpha": bootstrap.alpha,
            },
            indent=2,
        )
    )
    logger.info("Wrote {}", bootstrap_path)

    # 7. Save the fitted calibrator
    calibrator_path = run_dir / "calibrator.pkl"
    with calibrator_path.open("wb") as f:
        pickle.dump(calibrator, f)
    logger.info("Wrote {}", calibrator_path)

    # Summary log
    logger.info("=" * 60)
    logger.info("Equalized-odds calibration complete.")
    logger.info(
        "Gender accuracy : {:.4f} [{:.4f}, {:.4f}]",
        overall_ci.point,
        overall_ci.lower,
        overall_ci.upper,
    )
    logger.info(
        "Race x gender gap: {:.4f} [{:.4f}, {:.4f}], p={:.4f}",
        bootstrap.observed,
        bootstrap.ci_lower,
        bootstrap.ci_upper,
        bootstrap.p_value_zero,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
