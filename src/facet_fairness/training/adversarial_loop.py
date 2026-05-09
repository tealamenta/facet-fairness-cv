"""Training loop for adversarial debiasing (Phase 3.E.3).

This module implements the joint optimization scheme of Zhang, Lemoine,
and Mitchell (AIES 2018): the task loss (race / gender / age
multi-task cross-entropy) is combined with an adversarial loss
(per-sample race classification from the post-GRL features) into a
single scalar that is minimized end-to-end. The Gradient Reversal
Layer flips the sign of the adversarial gradient flowing back to the
shared backbone, so that the optimizer effectively maximises the
adversary's loss with respect to the backbone parameters while still
minimising it with respect to the adversary's own parameters.

The interface mirrors :func:`facet_fairness.training.loop.train_baseline`
to keep the surrounding plumbing (early stopping, MLflow, checkpointing)
identical between baseline and adversarial runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from loguru import logger
from torch import nn

from facet_fairness.training.loop import (
    EpochMetrics,
    TrainingResult,
    TrainingState,
    _NullContext,
    evaluate,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from contextlib import AbstractContextManager
    from pathlib import Path

    from torch.optim import Optimizer
    from torch.optim.lr_scheduler import LRScheduler

    from facet_fairness.fairness.adversarial import (
        AdversarialBaseline,
        AdversarialOutput,
    )
    from facet_fairness.training.loss import LossOutput, MultiTaskLoss

try:
    import mlflow

    _MLFLOW_AVAILABLE = True
except ImportError:
    _MLFLOW_AVAILABLE = False


@dataclass(frozen=True, slots=True)
class AdversarialEpochMetrics:
    """Per-epoch summary that extends :class:`EpochMetrics` with adv stats.

    Attributes:
        epoch: Epoch number (1-indexed).
        loss: Mapping ``{"race", "gender", "age", "total", "task", "adv"}``
            of mean losses over the epoch.
        accuracy: Mapping ``{"race", "gender", "age", "adv_race"}`` of
            top-1 accuracies. ``adv_race`` is the adversarial head's
            accuracy on race (we want it LOW after debiasing).
    """

    epoch: int
    loss: dict[str, float]
    accuracy: dict[str, float]


def _adversarial_one_epoch(
    *,
    model: AdversarialBaseline,
    dataloader: Iterable[dict[str, torch.Tensor]],
    task_criterion: MultiTaskLoss,
    adv_criterion: nn.CrossEntropyLoss,
    optimizer: Optimizer,
    device: torch.device,
    lambda_adv: float,
    log_every: int = 20,
) -> AdversarialEpochMetrics:
    """Run a single training epoch with the adversarial objective."""
    model.train()
    n_seen = 0
    sum_task = 0.0
    sum_adv = 0.0
    sum_race = 0.0
    sum_gender = 0.0
    sum_age = 0.0
    correct_race = 0
    correct_gender = 0
    correct_age = 0
    correct_adv_race = 0

    for step, batch in enumerate(dataloader):
        images = batch["image"].to(device, non_blocking=True)
        race_labels = batch["race"].to(device, non_blocking=True)
        gender_labels = batch["gender"].to(device, non_blocking=True)
        age_labels = batch["age"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        out: AdversarialOutput = model(images)

        task_loss: LossOutput = task_criterion(
            race_logits=out.task.race,
            gender_logits=out.task.gender,
            age_logits=out.task.age,
            race_labels=race_labels,
            gender_labels=gender_labels,
            age_labels=age_labels,
        )
        adv_loss = adv_criterion(out.adv_logits, race_labels)
        total_loss = task_loss.total + lambda_adv * adv_loss

        # NaN/Inf guard: see train_one_epoch for the rationale.
        if not torch.isfinite(total_loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        total_loss.backward()
        # Gradient clipping (same rationale as in train_one_epoch):
        # adversarial training combines two losses, which compounds the
        # risk of gradient explosion in the first batches. max_norm=1.0
        # is the HuggingFace / Lightning / DeepSpeed default.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Bookkeeping
        bs = images.size(0)
        n_seen += bs
        sum_task += float(task_loss.total.detach().item()) * bs
        sum_adv += float(adv_loss.detach().item()) * bs
        sum_race += float(task_loss.race.detach().item()) * bs
        sum_gender += float(task_loss.gender.detach().item()) * bs
        sum_age += float(task_loss.age.detach().item()) * bs
        correct_race += int((out.task.race.argmax(dim=1) == race_labels).sum().item())
        correct_gender += int((out.task.gender.argmax(dim=1) == gender_labels).sum().item())
        correct_age += int((out.task.age.argmax(dim=1) == age_labels).sum().item())
        correct_adv_race += int((out.adv_logits.argmax(dim=1) == race_labels).sum().item())

        if (step + 1) % log_every == 0:
            logger.debug(
                "  step {} | task {:.4f} | adv {:.4f} | total {:.4f}",
                step + 1,
                sum_task / n_seen,
                sum_adv / n_seen,
                (sum_task + lambda_adv * sum_adv) / n_seen,
            )

    return AdversarialEpochMetrics(
        epoch=0,  # filled in by the outer loop
        loss={
            "race": sum_race / n_seen,
            "gender": sum_gender / n_seen,
            "age": sum_age / n_seen,
            "task": sum_task / n_seen,
            "adv": sum_adv / n_seen,
            "total": (sum_task + lambda_adv * sum_adv) / n_seen,
        },
        accuracy={
            "race": correct_race / n_seen,
            "gender": correct_gender / n_seen,
            "age": correct_age / n_seen,
            "adv_race": correct_adv_race / n_seen,
        },
    )


def train_adversarial(
    *,
    model: AdversarialBaseline,
    train_loader: Iterable[dict[str, torch.Tensor]],
    val_loader: Iterable[dict[str, torch.Tensor]],
    task_criterion: MultiTaskLoss,
    adv_criterion: nn.CrossEntropyLoss,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    device: torch.device,
    max_epochs: int,
    patience: int,
    output_dir: Path,
    lambda_adv: float = 1.0,
    mlflow_run_name: str | None = None,
    log_every: int = 20,
) -> TrainingResult:
    """Train an :class:`AdversarialBaseline` with joint task + adversarial loss.

    Args:
        model: An :class:`AdversarialBaseline` (built via
            :func:`build_adversarial_baseline`).
        train_loader: Iterable of training batches.
        val_loader: Iterable of validation batches.
        task_criterion: Multi-task loss used for race / gender / age.
        adv_criterion: ``nn.CrossEntropyLoss`` for the race-prediction
            adversary. We typically use plain CE here -- the adversary
            only needs to be a competent race classifier.
        optimizer: A single optimizer covering both backbone and
            adversarial-head parameters.
        scheduler: Optional LR scheduler stepped after each epoch.
        device: Compute device.
        max_epochs: Maximum number of epochs.
        patience: Early stopping patience.
        output_dir: Where ``best.pt`` and ``last.pt`` are written.
        lambda_adv: Strength of the adversarial term in the joint loss.
            ``0.0`` recovers the baseline (no adversarial signal).
        mlflow_run_name: If given AND MLflow is available, log to MLflow.
        log_every: Forwarded to the inner loop.

    Returns:
        A :class:`TrainingResult` summarising the run.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    state = TrainingState()
    history: list[tuple[int, AdversarialEpochMetrics, EpochMetrics]] = []

    use_mlflow = mlflow_run_name is not None and _MLFLOW_AVAILABLE
    mlflow_ctx: AbstractContextManager[object]
    if use_mlflow:
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("fairface_adversarial")
        mlflow_ctx = mlflow.start_run(run_name=mlflow_run_name)
    else:
        mlflow_ctx = _NullContext()

    with mlflow_ctx:
        if use_mlflow:
            mlflow.log_params(
                {
                    "max_epochs": max_epochs,
                    "patience": patience,
                    "lambda_adv": lambda_adv,
                }
            )
        for epoch in range(1, max_epochs + 1):
            state.epoch = epoch
            logger.info("Epoch {}/{} starting (adversarial)", epoch, max_epochs)

            train_metrics = _adversarial_one_epoch(
                model=model,
                dataloader=train_loader,
                task_criterion=task_criterion,
                adv_criterion=adv_criterion,
                optimizer=optimizer,
                device=device,
                lambda_adv=lambda_adv,
                log_every=log_every,
            )
            train_metrics = AdversarialEpochMetrics(
                epoch=epoch,
                loss=train_metrics.loss,
                accuracy=train_metrics.accuracy,
            )

            # For validation we use the standard evaluate() on the
            # main task only; the adversary's val accuracy is also
            # of interest but is computed in the inner loop above.
            # We wrap the adversarial model so evaluate() sees the
            # underlying multi-task baseline (model.base).
            val_metrics = evaluate(
                model=cast("nn.Module", model.base),
                dataloader=val_loader,
                criterion=task_criterion,
                device=device,
            )
            history.append((epoch, train_metrics, val_metrics))

            if scheduler is not None:
                scheduler.step()

            logger.info(
                "Epoch {} | train task {:.4f} | train adv {:.4f} (acc {:.3f}) | val total {:.4f}",
                epoch,
                train_metrics.loss["task"],
                train_metrics.loss["adv"],
                train_metrics.accuracy["adv_race"],
                val_metrics.loss["total"],
            )

            if use_mlflow:
                mlflow.log_metrics(
                    {
                        "train_task_loss": train_metrics.loss["task"],
                        "train_adv_loss": train_metrics.loss["adv"],
                        "train_total_loss": train_metrics.loss["total"],
                        "train_adv_race_acc": train_metrics.accuracy["adv_race"],
                        "val_total_loss": val_metrics.loss["total"],
                    },
                    step=epoch,
                )

            # Early stopping on val_total_loss (same as baseline).
            improved = val_metrics.loss["total"] < state.best_val_loss
            if improved:
                state.best_val_loss = val_metrics.loss["total"]
                state.best_epoch = epoch
                state.patience_counter = 0
                _save_checkpoint(model, optimizer, epoch, output_dir / "best.pt")
            else:
                state.patience_counter += 1

            _save_checkpoint(model, optimizer, epoch, output_dir / "last.pt")

            if state.patience_counter >= patience:
                logger.info(
                    "Early stopping triggered after {} epochs without improvement.",
                    patience,
                )
                break

    return TrainingResult(
        best_val_loss=state.best_val_loss,
        best_epoch=state.best_epoch,
        final_epoch=state.epoch,
    )


def _save_checkpoint(
    model: AdversarialBaseline,
    optimizer: Optimizer,
    epoch: int,
    path: Path,
) -> None:
    """Atomically save (model, optimizer, epoch) to ``path``."""
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        tmp,
    )
    tmp.replace(path)
