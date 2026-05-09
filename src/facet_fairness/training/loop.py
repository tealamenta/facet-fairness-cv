"""Training and evaluation loop for FairFace baseline models.

This module provides three composable functions used by every training
script in the project:

- :func:`train_one_epoch`: a single pass over the training loader,
  returning average per-task losses and accuracies.
- :func:`evaluate`: a no-grad pass over a validation/test loader,
  returning the same metric structure as the training pass.
- :func:`train_baseline`: a high-level orchestrator that ties together
  optimizer/scheduler stepping, early stopping, checkpointing, and
  optional MLflow tracking.

Everything in this module is intentionally agnostic to the model
architecture and the loss class; the only contract is that the model
returns a :class:`HeadOutput` and the criterion is callable with the
keyword API of :class:`MultiTaskLoss`.

Design notes:
    Early stopping monitors ``val/total_loss`` (lower is better) with a
    configurable ``patience`` (default 3). Two checkpoints are kept on
    disk: ``best.pt`` (lowest validation loss observed so far) and
    ``last.pt`` (after the final epoch). Both are written atomically
    via ``torch.save`` to a temporary file followed by ``os.replace``.

References:
    Caruana, R. (1997). Multitask Learning. Machine Learning 28(1).
"""

from __future__ import annotations

import math
from contextlib import AbstractContextManager  # noqa: TC003 -- runtime annotation
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from loguru import logger

from facet_fairness.metrics.classification import (
    PerTaskMetrics,
    compute_per_task_metrics,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LRScheduler

    from facet_fairness.models.heads import HeadOutput
    from facet_fairness.training.loss import LossOutput, MultiTaskLoss

try:
    import mlflow

    _MLFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover -- mlflow is a hard dep, this is defensive
    _MLFLOW_AVAILABLE = False


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    """Average metrics computed over a single epoch (train or val).

    Attributes:
        loss: Average ``LossOutput`` summary as a flat dict
            (``total``, ``race``, ``gender``, ``age``).
        metrics: :class:`PerTaskMetrics` aggregated over the epoch.
    """

    loss: dict[str, float]
    metrics: PerTaskMetrics

    def to_flat_dict(self, prefix: str = "") -> dict[str, float]:
        """Flatten loss + metrics into a single string-keyed dict.

        Args:
            prefix: Optional prefix prepended to every key (e.g.
                ``"train/"`` or ``"val/"``).

        Returns:
            A dict suitable for MLflow ``log_metrics``.
        """
        flat: dict[str, float] = {}
        for k, v in self.loss.items():
            flat[f"{prefix}loss/{k}"] = v
        for k, v in self.metrics.to_flat_dict().items():
            flat[f"{prefix}{k}"] = v
        return flat


@dataclass(slots=True)
class TrainingState:
    """Mutable state tracked across training epochs.

    Attributes:
        epoch: Index of the current/last completed epoch (1-based).
        best_val_loss: Lowest validation total loss observed so far.
        best_epoch: Epoch at which ``best_val_loss`` was achieved.
        patience_counter: Number of consecutive epochs without
            improvement.
    """

    epoch: int = 0
    best_val_loss: float = math.inf
    best_epoch: int = 0
    patience_counter: int = 0


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Final result of a training run.

    Attributes:
        best_val_loss: Lowest validation total loss observed.
        best_epoch: Epoch at which the best model was reached.
        final_epoch: Last epoch executed (may be lower than max_epochs
            when early stopping triggers).
        history: List of ``(epoch, train_metrics, val_metrics)`` tuples.
    """

    best_val_loss: float
    best_epoch: int
    final_epoch: int
    history: list[tuple[int, EpochMetrics, EpochMetrics]] = field(default_factory=list)


def _accumulate_loss(running: dict[str, float], step: dict[str, float]) -> None:
    """In-place accumulation: ``running[k] += step[k]``."""
    for k, v in step.items():
        running[k] = running.get(k, 0.0) + v


def _average_loss(running: dict[str, float], n_batches: int) -> dict[str, float]:
    """Return ``{k: v / n_batches}`` for every key in ``running``."""
    if n_batches == 0:
        return {k: float("nan") for k in running}
    return {k: v / n_batches for k, v in running.items()}


def _atomic_save(state: dict[str, object], path: Path) -> None:
    """Save ``state`` to ``path`` via tmp-file + os.replace (atomic on POSIX)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train_one_epoch(
    *,
    model: torch.nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    criterion: MultiTaskLoss,
    optimizer: Optimizer,
    device: torch.device,
    sample_weights_per_index: torch.Tensor | None = None,
    log_every: int = 20,
) -> EpochMetrics:
    """Run a single training epoch.

    Args:
        model: Model returning a :class:`HeadOutput` on forward.
        dataloader: Iterable of batches (each a dict with ``image``,
            ``race``, ``gender``, ``age`` keys).
        criterion: Multi-task loss.
        optimizer: Optimizer to step.
        device: Compute device (CPU / CUDA / MPS).
        sample_weights_per_index: Optional ``(N_total,)`` tensor of
            per-sample weights indexed by the dataset's original
            indices. When provided, each batch's weights are gathered
            via ``sample_weights_per_index[batch["index"]]`` and passed
            to the loss for sample-weighted cross-entropy. This is the
            mechanism used by the Kamiran-Calders pre-processing
            fairness method (Phase 3.B).
        log_every: Log a status line every ``log_every`` batches.

    Returns:
        :class:`EpochMetrics` aggregated over the epoch.
    """
    model.train()
    running_loss: dict[str, float] = {}
    all_race_logits: list[torch.Tensor] = []
    all_gender_logits: list[torch.Tensor] = []
    all_age_logits: list[torch.Tensor] = []
    all_race_labels: list[torch.Tensor] = []
    all_gender_labels: list[torch.Tensor] = []
    all_age_labels: list[torch.Tensor] = []
    n_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        images = batch["image"].to(device, non_blocking=True)
        race_labels = batch["race"].to(device, non_blocking=True)
        gender_labels = batch["gender"].to(device, non_blocking=True)
        age_labels = batch["age"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        out: HeadOutput = model(images)
        if sample_weights_per_index is not None:
            batch_weights = sample_weights_per_index[batch["index"]].to(device, non_blocking=True)
        else:
            batch_weights = None
        loss: LossOutput = criterion(
            race_logits=out.race,
            gender_logits=out.gender,
            age_logits=out.age,
            race_labels=race_labels,
            gender_labels=gender_labels,
            age_labels=age_labels,
            sample_weights=batch_weights,
        )
        # NaN/Inf guard: skip batches that produced an unstable loss.
        # MPS occasionally emits NaN in custom CE reductions; rather
        # than poisoning the model parameters via a NaN backward pass,
        # we discard the batch's gradients and continue. This is the
        # pattern used by HuggingFace transformers and PyTorch Lightning.
        if not torch.isfinite(loss.total):
            optimizer.zero_grad(set_to_none=True)
            continue
        loss.total.backward()  # type: ignore[no-untyped-call]
        # Gradient clipping prevents catastrophic overflow during the
        # first batches of training (especially when sample_weights
        # amplify the loss scale). max_norm=1.0 follows the standard
        # used by HuggingFace / Lightning / DeepSpeed defaults.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        _accumulate_loss(running_loss, loss.detach_to_dict())
        all_race_logits.append(out.race.detach().cpu())
        all_gender_logits.append(out.gender.detach().cpu())
        all_age_logits.append(out.age.detach().cpu())
        all_race_labels.append(race_labels.detach().cpu())
        all_gender_labels.append(gender_labels.detach().cpu())
        all_age_labels.append(age_labels.detach().cpu())
        n_batches += 1

        if (batch_idx + 1) % log_every == 0:
            logger.info(
                "  batch {:>5d} | loss/total = {:.4f}",
                batch_idx + 1,
                loss.detach_to_dict()["total"],
            )

    avg_loss = _average_loss(running_loss, n_batches)
    metrics = compute_per_task_metrics(
        race_logits=torch.cat(all_race_logits),
        gender_logits=torch.cat(all_gender_logits),
        age_logits=torch.cat(all_age_logits),
        race_labels=torch.cat(all_race_labels),
        gender_labels=torch.cat(all_gender_labels),
        age_labels=torch.cat(all_age_labels),
    )
    return EpochMetrics(loss=avg_loss, metrics=metrics)


def evaluate(
    *,
    model: torch.nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    criterion: MultiTaskLoss,
    device: torch.device,
) -> EpochMetrics:
    """Run a single evaluation pass without gradient computation.

    Args:
        model: Model in eval mode (will be set inside).
        dataloader: Iterable of batches.
        criterion: Multi-task loss (used for monitoring only).
        device: Compute device.

    Returns:
        :class:`EpochMetrics` aggregated over the epoch.
    """
    model.eval()
    running_loss: dict[str, float] = {}
    all_race_logits: list[torch.Tensor] = []
    all_gender_logits: list[torch.Tensor] = []
    all_age_logits: list[torch.Tensor] = []
    all_race_labels: list[torch.Tensor] = []
    all_gender_labels: list[torch.Tensor] = []
    all_age_labels: list[torch.Tensor] = []
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device, non_blocking=True)
            race_labels = batch["race"].to(device, non_blocking=True)
            gender_labels = batch["gender"].to(device, non_blocking=True)
            age_labels = batch["age"].to(device, non_blocking=True)

            out: HeadOutput = model(images)
            loss: LossOutput = criterion(
                race_logits=out.race,
                gender_logits=out.gender,
                age_logits=out.age,
                race_labels=race_labels,
                gender_labels=gender_labels,
                age_labels=age_labels,
            )

            _accumulate_loss(running_loss, loss.detach_to_dict())
            all_race_logits.append(out.race.cpu())
            all_gender_logits.append(out.gender.cpu())
            all_age_logits.append(out.age.cpu())
            all_race_labels.append(race_labels.cpu())
            all_gender_labels.append(gender_labels.cpu())
            all_age_labels.append(age_labels.cpu())
            n_batches += 1

    avg_loss = _average_loss(running_loss, n_batches)
    metrics = compute_per_task_metrics(
        race_logits=torch.cat(all_race_logits),
        gender_logits=torch.cat(all_gender_logits),
        age_logits=torch.cat(all_age_logits),
        race_labels=torch.cat(all_race_labels),
        gender_labels=torch.cat(all_gender_labels),
        age_labels=torch.cat(all_age_labels),
    )
    return EpochMetrics(loss=avg_loss, metrics=metrics)


def train_baseline(
    *,
    model: torch.nn.Module,
    train_loader: Iterable[dict[str, torch.Tensor]],
    val_loader: Iterable[dict[str, torch.Tensor]],
    criterion: MultiTaskLoss,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    device: torch.device,
    max_epochs: int,
    patience: int,
    output_dir: Path,
    mlflow_run_name: str | None = None,
    sample_weights_per_index: torch.Tensor | None = None,
    log_every: int = 20,
) -> TrainingResult:
    """Train a model end-to-end with early stopping and checkpointing.

    Args:
        model: Model to train (must return :class:`HeadOutput`).
        train_loader: Iterable of training batches.
        val_loader: Iterable of validation batches.
        criterion: Multi-task loss.
        optimizer: Optimizer.
        scheduler: Optional LR scheduler stepped after each epoch.
        device: Compute device.
        max_epochs: Maximum number of epochs to run.
        patience: Number of epochs without improvement before early
            stopping triggers.
        output_dir: Directory where ``best.pt`` and ``last.pt`` live.
        mlflow_run_name: If given AND MLflow is importable, an MLflow
            run is started and per-epoch metrics are logged.
        sample_weights_per_index: Optional ``(N_total,)`` per-sample
            weight tensor; forwarded to :func:`train_one_epoch`
            for sample-weighted cross-entropy training.
        sample_weights_per_index: Optional ``(N_total,)`` per-sample
            weight tensor; forwarded to :func:`train_one_epoch`
            for sample-weighted cross-entropy training.
        log_every: Forwarded to :func:`train_one_epoch`.

    Returns:
        :class:`TrainingResult` summarizing the run.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    state = TrainingState()
    history: list[tuple[int, EpochMetrics, EpochMetrics]] = []

    use_mlflow = mlflow_run_name is not None and _MLFLOW_AVAILABLE
    mlflow_ctx: AbstractContextManager[object]
    if use_mlflow:
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("fairface_baseline")
        mlflow_ctx = mlflow.start_run(run_name=mlflow_run_name)
    else:
        mlflow_ctx = _NullContext()

    with mlflow_ctx:
        for epoch in range(1, max_epochs + 1):
            state.epoch = epoch
            logger.info("Epoch {}/{} starting", epoch, max_epochs)

            train_metrics = train_one_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                sample_weights_per_index=sample_weights_per_index,
                log_every=log_every,
            )
            val_metrics = evaluate(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
            )

            if scheduler is not None:
                scheduler.step()

            train_total = train_metrics.loss["total"]
            val_total = val_metrics.loss["total"]
            train_acc = train_metrics.metrics.race.accuracy
            val_acc = val_metrics.metrics.race.accuracy
            logger.info(
                "Epoch {} done | train loss {:.4f} acc(race) {:.3f}"
                " | val loss {:.4f} acc(race) {:.3f}",
                epoch,
                train_total,
                train_acc,
                val_total,
                val_acc,
            )

            if use_mlflow:
                flat = {
                    **train_metrics.to_flat_dict(prefix="train/"),
                    **val_metrics.to_flat_dict(prefix="val/"),
                }
                mlflow.log_metrics(flat, step=epoch)

            history.append((epoch, train_metrics, val_metrics))

            improved = val_total < state.best_val_loss
            if improved:
                state.best_val_loss = val_total
                state.best_epoch = epoch
                state.patience_counter = 0
                _atomic_save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_loss": val_total,
                    },
                    output_dir / "best.pt",
                )
                logger.info("New best val loss {:.4f}, checkpoint saved", val_total)
            else:
                state.patience_counter += 1
                if state.patience_counter >= patience:
                    logger.info(
                        "Early stopping at epoch {} (patience={} exhausted)",
                        epoch,
                        patience,
                    )
                    break

        _atomic_save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": state.epoch,
                "val_loss": val_total,
            },
            output_dir / "last.pt",
        )

    return TrainingResult(
        best_val_loss=state.best_val_loss,
        best_epoch=state.best_epoch,
        final_epoch=state.epoch,
        history=history,
    )


class _NullContext:
    """No-op context manager used when MLflow is disabled."""

    def __enter__(self) -> _NullContext:
        """Return self; no setup is required."""
        return self

    def __exit__(self, *_: object) -> None:
        """Return None; nothing to clean up."""
        return None
