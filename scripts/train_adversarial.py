"""CLI entry point for adversarial debiasing training (Phase 3.E.3.b).

This script trains the FairFace AdversarialBaseline (Phase 3.C) with
joint task + adversarial loss as orchestrated by train_adversarial()
(Phase 3.E.3.a). The architecture, hyper-parameters, and output layout
mirror those of train_baseline.py / train_reweighted.py for fair
side-by-side comparison.

Output structure:
    outputs/adversarial/<UTC timestamp>/best.pt
    outputs/adversarial/<UTC timestamp>/last.pt

References:
    Ganin and Lempitsky (ICML 2015): Gradient Reversal Layer.
    Zhang, Lemoine, Mitchell (AIES 2018): adversarial debiasing.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, cast

import typer
from loguru import logger
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from facet_fairness.data.datamodule import FairFaceDataModule  # noqa: E402
from facet_fairness.fairness.adversarial import (  # noqa: E402
    build_adversarial_baseline,
)
from facet_fairness.training.adversarial_loop import train_adversarial  # noqa: E402
from facet_fairness.training.loss import MultiTaskLoss  # noqa: E402
from facet_fairness.utils.device import DeviceType, get_device, log_device_info  # noqa: E402
from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.seeds import set_global_seed  # noqa: E402

DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "fairface" / "hf_cache_0_25"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "adversarial"

app = typer.Typer(add_completion=False, no_args_is_help=False)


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
    lambda_adv: Annotated[
        float,
        typer.Option(
            "--lambda-adv",
            help="Strength of the adversarial term in the joint loss.",
        ),
    ] = 1.0,
    adv_hidden: Annotated[
        int,
        typer.Option("--adv-hidden", help="Hidden width of the adversarial head."),
    ] = 256,
    adv_dropout: Annotated[
        float,
        typer.Option("--adv-dropout", help="Dropout in the adversarial head."),
    ] = 0.2,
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
    """Train the AdversarialBaseline with joint task + adversarial loss."""
    configure_logging("WARNING" if quiet else "INFO")
    set_global_seed(seed)

    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    run_dir = outputs_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("FairFace ADVERSARIAL training (Zhang et al. 2018, Phase 3.C)")
    logger.info("=" * 60)
    logger.info("Run directory : {}", run_dir)
    logger.info("Seed          : {}", seed)
    logger.info("Subsample size: {}", subsample_size)
    logger.info("Max epochs    : {}", max_epochs)
    logger.info("Batch size    : {}", batch_size)
    logger.info("Learning rate : {}", learning_rate)
    logger.info("Lambda adv    : {}", lambda_adv)
    logger.info("Adv hidden    : {}", adv_hidden)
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

    logger.info("Building adversarial model...")
    model = build_adversarial_baseline(
        pretrained=pretrained,
        freeze_backbone=False,
        adv_hidden=adv_hidden,
        adv_dropout=adv_dropout,
        lambda_adv=lambda_adv,
    )
    model = model.to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model parameters: {:,} total / {:,} trainable",
        n_total,
        n_trainable,
    )

    task_criterion = MultiTaskLoss()
    adv_criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max_epochs)

    logger.info("Starting adversarial training...")
    result = train_adversarial(
        model=model,
        train_loader=datamodule.train_dataloader(),
        val_loader=datamodule.val_dataloader(),
        task_criterion=task_criterion,
        adv_criterion=adv_criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_epochs=max_epochs,
        patience=patience,
        output_dir=run_dir,
        lambda_adv=lambda_adv,
        mlflow_run_name=mlflow_run_name,
    )

    logger.info("=" * 60)
    logger.info("Adversarial training complete.")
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
