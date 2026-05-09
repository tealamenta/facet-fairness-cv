"""CLI entry point for training with Kamiran-Calders reweighting (Phase 3.E.2).

This script trains the same MobileNetV3-Large + UnifiedHead architecture
as the baseline (Phase 2.F), but with Kamiran-Calders pre-processing
fairness (Kamiran and Calders, KAIS 2012). Per-sample weights are
computed on the training set's (race, gender) joint distribution to
enforce statistical independence; these weights are then propagated
through the training loop via the sample_weights_per_index argument
introduced in Phase 3.E.1.

Output structure mirrors that of train_baseline.py:
    outputs/reweighted/<UTC timestamp>/best.pt
    outputs/reweighted/<UTC timestamp>/last.pt
    outputs/reweighted/<UTC timestamp>/kamiran_calders_weights.json

References:
    Kamiran, F., and Calders, T. (2012). Data preprocessing techniques
        for classification without discrimination. KAIS.
    Bellamy et al. (2018). AI Fairness 360 (IBM) -- Reweighing.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, cast

import torch
import typer
from loguru import logger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.data.datamodule import FairFaceDataModule  # noqa: E402
from facet_fairness.fairness.reweighting import (  # noqa: E402
    compute_kamiran_calders_weights,
)
from facet_fairness.models.mobilenet import build_baseline_model  # noqa: E402
from facet_fairness.training.loop import train_baseline  # noqa: E402
from facet_fairness.training.loss import MultiTaskLoss  # noqa: E402
from facet_fairness.utils.device import DeviceType, get_device, log_device_info  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.seeds import set_global_seed  # noqa: E402

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "fairface" / "hf_cache_0_25"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "reweighted"

app = typer.Typer(add_completion=False, no_args_is_help=False)


def _build_sample_weights_per_index(
    *,
    datamodule: FairFaceDataModule,
    n_total_samples: int,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Compute Kamiran-Calders weights for the training subset.

    The returned tensor has shape ``(n_total_samples,)`` so that it can
    be indexed by the dataset's *original* indices (which are exposed
    through :class:`FairFaceSample.index`). Indices outside the training
    subsample receive weight ``0.0`` since they will never be sampled
    by the training DataLoader.

    Args:
        datamodule: A *setup* :class:`FairFaceDataModule`.
        n_total_samples: Size of the underlying full HuggingFace pool.

    Returns:
        A tuple ``(weights_tensor, diagnostics_dict)``.
    """
    # The datamodule's public accessor returns the training FairFaceDataset
    # after setup(); we then rely on its public label-extraction API to get
    # the (race, gender) arrays without manually iterating the HF pool.
    train_dataset = datamodule.train_dataset
    indices_in_train: list[int] = train_dataset.indices
    race_labels = train_dataset.get_label_array("race")
    gender_labels = train_dataset.get_label_array("gender")

    result = compute_kamiran_calders_weights(sensitive=race_labels, target=gender_labels)

    # Broadcast back into a full-size tensor; indices not in train get 0.0.
    full_weights = torch.zeros(n_total_samples, dtype=torch.float32)
    for sample_idx_in_train, original_idx in enumerate(indices_in_train):
        full_weights[original_idx] = float(result.sample_weights[sample_idx_in_train])

    diagnostics = result.to_dict()
    diagnostics["n_train_samples"] = len(indices_in_train)
    diagnostics["n_total_samples"] = n_total_samples
    return full_weights, diagnostics


@app.command()
def main(
    max_epochs: Annotated[int, typer.Option("--max-epochs", help="Maximum training epochs.")] = 20,
    batch_size: Annotated[int, typer.Option("--batch-size", help="DataLoader batch size.")] = 32,
    learning_rate: Annotated[
        float, typer.Option("--learning-rate", "--lr", help="AdamW learning rate.")
    ] = 1e-4,
    weight_decay: Annotated[
        float, typer.Option("--weight-decay", help="AdamW weight decay.")
    ] = 1e-4,
    patience: Annotated[
        int, typer.Option("--patience", help="Early stopping patience (epochs).")
    ] = 3,
    subsample_size: Annotated[
        int | None,
        typer.Option(
            "--subsample-size",
            help="Stratified subsample of TRAIN; None for full pool.",
        ),
    ] = 10_000,
    num_workers: Annotated[
        int,
        typer.Option(
            "--num-workers",
            help=(
                "DataLoader workers. Defaults to 0 because PyTorch MPS + "
                "multiprocessing produces NaN losses on Apple Silicon "
                "(known issue). Override at your own risk on CUDA."
            ),
        ),
    ] = 0,
    pretrained: Annotated[
        bool,
        typer.Option(
            "--pretrained/--no-pretrained",
            help="Load ImageNet pretrained MobileNetV3-Large.",
        ),
    ] = True,
    seed: Annotated[int, typer.Option("--seed", help="Master random seed.")] = 42,
    device_pref: Annotated[
        str | None,
        typer.Option(
            "--device",
            help=(
                "Force a compute device: 'cpu', 'mps', or 'cuda'. Default: "
                "auto-select. Use 'cpu' if you observe NaN/Inf losses on MPS."
            ),
        ),
    ] = None,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="HuggingFace dataset cache.")
    ] = DEFAULT_CACHE_DIR,
    splits_dir: Annotated[
        Path, typer.Option("--splits-dir", help="Stratified splits cache.")
    ] = DEFAULT_SPLITS_DIR,
    outputs_dir: Annotated[
        Path, typer.Option("--outputs-dir", help="Run output root.")
    ] = DEFAULT_OUTPUTS_DIR,
    mlflow_run_name: Annotated[
        str | None,
        typer.Option(
            "--mlflow-run-name",
            help="If given, log to MLflow under this run name.",
        ),
    ] = None,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Reduce log verbosity.")] = False,
) -> None:
    """Train MobileNetV3 + UnifiedHead with Kamiran-Calders reweighting."""
    configure_logging("WARNING" if quiet else "INFO")
    set_global_seed(seed)

    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = outputs_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FairFace REWEIGHTED training (Kamiran-Calders, Phase 3.B)")
    logger.info("=" * 60)
    logger.info("Run directory : {}", run_dir)
    logger.info("Seed          : {}", seed)
    logger.info("Subsample size: {}", subsample_size)
    logger.info("Max epochs    : {}", max_epochs)
    logger.info("Batch size    : {}", batch_size)
    logger.info("Learning rate : {}", learning_rate)
    logger.info("Pretrained    : {}", pretrained)

    device = get_device(prefer=cast("DeviceType | None", device_pref))
    log_device_info(device)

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
    logger.info(
        "Splits: train={:,}, val={:,}, test={:,}",
        len(datamodule.splits.train),
        len(datamodule.splits.val),
        len(datamodule.splits.test),
    )

    n_total = datamodule.n_total_samples
    logger.info("Computing Kamiran-Calders weights on (race, gender)...")
    sample_weights_per_index, diagnostics = _build_sample_weights_per_index(
        datamodule=datamodule, n_total_samples=n_total
    )
    logger.info(
        "Weight statistics: min={:.4f}, max={:.4f}, mean={:.4f}",
        diagnostics["weight_min"],
        diagnostics["weight_max"],
        diagnostics["weight_mean"],
    )
    diagnostics_path = run_dir / "kamiran_calders_weights.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2))
    logger.info("Wrote diagnostics to {}", diagnostics_path)

    logger.info("Building model...")
    model = build_baseline_model(pretrained=pretrained, freeze_backbone=False)
    model = model.to(device)
    logger.info(
        "Model parameters: {:,} total / {:,} trainable",
        model.num_total_parameters(),
        model.num_trainable_parameters(),
    )

    criterion = MultiTaskLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

    logger.info("Starting training with sample_weights_per_index...")
    result = train_baseline(
        model=model,
        train_loader=datamodule.train_dataloader(),
        val_loader=datamodule.val_dataloader(),
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_epochs=max_epochs,
        patience=patience,
        output_dir=run_dir,
        mlflow_run_name=mlflow_run_name,
        sample_weights_per_index=sample_weights_per_index,
    )

    logger.info("=" * 60)
    logger.info("Reweighted training complete.")
    logger.info(
        "Best val loss : {:.4f} (epoch {})",
        result.best_val_loss,
        result.best_epoch,
    )
    logger.info("Final epoch   : {}", result.final_epoch)
    logger.info("Checkpoints   : {}/best.pt + {}/last.pt", run_dir, run_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
