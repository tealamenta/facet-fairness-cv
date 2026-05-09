"""CLI entry point for training the FairFace baseline.

This script wires together the data module, model, multi-task loss,
optimizer, scheduler, and training loop into a single command. The
heavy lifting lives in src/facet_fairness/; this file is intentionally
thin glue code.

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --max-epochs 5 --subsample-size 1000
    python scripts/train_baseline.py --no-pretrained --freeze-backbone
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Make the src/ tree importable when running as a script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.data.datamodule import FairFaceDataModule  # noqa: E402
from facet_fairness.models.mobilenet import build_baseline_model  # noqa: E402
from facet_fairness.training.loop import train_baseline  # noqa: E402
from facet_fairness.training.loss import MultiTaskLoss  # noqa: E402
from facet_fairness.utils.device import get_device, log_device_info  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.seeds import set_global_seed  # noqa: E402

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "fairface" / "hf_cache_0_25"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "baseline"

app = typer.Typer(add_completion=False, no_args_is_help=False)


@app.command()
def main(
    max_epochs: Annotated[int, typer.Option("--max-epochs", help="Maximum training epochs.")] = 5,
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
    num_workers: Annotated[int, typer.Option("--num-workers", help="DataLoader workers.")] = 4,
    pretrained: Annotated[
        bool,
        typer.Option(
            "--pretrained/--no-pretrained",
            help="Load ImageNet pretrained MobileNetV3-Large.",
        ),
    ] = True,
    freeze_backbone: Annotated[
        bool,
        typer.Option(
            "--freeze-backbone/--no-freeze-backbone",
            help="Freeze backbone (linear probing) or fine-tune end-to-end.",
        ),
    ] = False,
    seed: Annotated[int, typer.Option("--seed", help="Master random seed.")] = 42,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="HuggingFace dataset cache.")
    ] = DEFAULT_CACHE_DIR,
    splits_dir: Annotated[
        Path, typer.Option("--splits-dir", help="Directory for stratified splits.")
    ] = DEFAULT_SPLITS_DIR,
    outputs_dir: Annotated[
        Path,
        typer.Option(
            "--outputs-dir",
            help="Root directory under which a timestamped run dir is created.",
        ),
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
    """Train the MobileNetV3-Large + UnifiedHead baseline on FairFace."""
    configure_logging("WARNING" if quiet else "INFO")
    set_global_seed(seed)

    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = outputs_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FairFace baseline training")
    logger.info("=" * 60)
    logger.info("Run directory : {}", run_dir)
    logger.info("Seed          : {}", seed)
    logger.info("Subsample size: {}", subsample_size)
    logger.info("Max epochs    : {}", max_epochs)
    logger.info("Batch size    : {}", batch_size)
    logger.info("Learning rate : {}", learning_rate)
    logger.info("Pretrained    : {}", pretrained)
    logger.info("Freeze backbone: {}", freeze_backbone)

    device = get_device()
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

    logger.info("Building model...")
    model = build_baseline_model(pretrained=pretrained, freeze_backbone=freeze_backbone)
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

    logger.info("Starting training...")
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
    )

    logger.info("=" * 60)
    logger.info("Training complete.")
    logger.info("Best val loss : {:.4f} (epoch {})", result.best_val_loss, result.best_epoch)
    logger.info("Final epoch   : {}", result.final_epoch)
    logger.info("Checkpoints   : {}/best.pt + {}/last.pt", run_dir, run_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    app()
