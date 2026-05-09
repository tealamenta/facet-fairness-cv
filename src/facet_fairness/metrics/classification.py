"""Classification metrics for FairFace multi-task evaluation.

This module exposes a small set of GPU/MPS-friendly metric functions
operating on logits and integer labels:

- :func:`accuracy_top_k`: top-k accuracy with k=1 the default.
- :func:`per_class_accuracy`: per-class recall (= accuracy among
  samples whose ground truth equals each class).
- :class:`PerTaskMetrics`: convenient container aggregating accuracy
  and per-class accuracy for race / gender / age.
- :func:`compute_per_task_metrics`: end-to-end helper consuming a
  :class:`HeadOutput` and the corresponding label tensors.

Per-class metrics are central to fairness measurement: a model with
high overall accuracy may still concentrate errors on a single
protected group, and per-class recall is the simplest signal to
detect this situation prior to the Phase 3 fairness analysis.

References:
    Buolamwini, J., and Gebru, T. (2018). Gender Shades. FAT*.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_RACE_CLASSES,
)

# Logits are expected to be 2D tensors of shape (batch, num_classes).
_EXPECTED_LOGITS_NDIM: int = 2


def accuracy_top_k(logits: torch.Tensor, labels: torch.Tensor, *, k: int = 1) -> float:
    """Compute top-``k`` classification accuracy.

    Args:
        logits: Tensor of shape ``(B, C)``.
        labels: Long tensor of shape ``(B,)`` with values in ``[0, C)``.
        k: Number of top predictions considered correct.

    Returns:
        Scalar Python float in ``[0, 1]``.

    Raises:
        ValueError: If ``k`` is non-positive or larger than ``C``.
    """
    if logits.ndim != _EXPECTED_LOGITS_NDIM:
        msg = f"logits must be 2D, got shape {tuple(logits.shape)}."
        raise ValueError(msg)
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        msg = (
            f"labels must be 1D with same batch size as logits; got "
            f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)}."
        )
        raise ValueError(msg)
    n_classes = logits.shape[1]
    if not 1 <= k <= n_classes:
        msg = f"k must lie in [1, {n_classes}], got {k}."
        raise ValueError(msg)

    with torch.no_grad():
        top_k = logits.topk(k, dim=1).indices  # (B, k)
        correct = (top_k == labels.unsqueeze(1)).any(dim=1)  # (B,)
        return float(correct.float().mean().item())


def per_class_accuracy(
    logits: torch.Tensor, labels: torch.Tensor, *, num_classes: int
) -> dict[int, float]:
    """Compute per-class recall (accuracy conditioned on ground truth).

    For each class ``c`` in ``[0, num_classes)``, returns the fraction
    of samples with ``label == c`` that the model classifies correctly.
    Classes with no samples in the batch map to ``float('nan')`` to
    avoid division-by-zero artefacts.

    Args:
        logits: Tensor of shape ``(B, num_classes)``.
        labels: Long tensor of shape ``(B,)`` with values in
            ``[0, num_classes)``.
        num_classes: Number of distinct classes for the task.

    Returns:
        Mapping ``{class_id -> recall}``.

    Raises:
        ValueError: If shapes are inconsistent.
    """
    if logits.ndim != _EXPECTED_LOGITS_NDIM or logits.shape[1] != num_classes:
        msg = f"logits must have shape (B, {num_classes}), got {tuple(logits.shape)}."
        raise ValueError(msg)
    if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
        msg = (
            f"labels must be 1D with same batch size as logits; got "
            f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)}."
        )
        raise ValueError(msg)

    with torch.no_grad():
        preds = logits.argmax(dim=1)
        result: dict[int, float] = {}
        for c in range(num_classes):
            mask = labels == c
            count = int(mask.sum().item())
            if count == 0:
                result[c] = float("nan")
            else:
                correct = int((preds[mask] == c).sum().item())
                result[c] = correct / count
    return result


@dataclass(frozen=True, slots=True)
class TaskMetrics:
    """Per-task accuracy metrics.

    Attributes:
        accuracy: Top-1 accuracy.
        per_class_accuracy: Mapping ``{class_id -> recall}``.
    """

    accuracy: float
    per_class_accuracy: dict[int, float]


@dataclass(frozen=True, slots=True)
class PerTaskMetrics:
    """Container aggregating per-task metrics for race / gender / age.

    Attributes:
        race: :class:`TaskMetrics` for the race head.
        gender: :class:`TaskMetrics` for the gender head.
        age: :class:`TaskMetrics` for the age head.
    """

    race: TaskMetrics
    gender: TaskMetrics
    age: TaskMetrics

    def to_flat_dict(self) -> dict[str, float]:
        """Flatten into a string-keyed dict for MLflow logging."""
        flat: dict[str, float] = {
            "race/accuracy": self.race.accuracy,
            "gender/accuracy": self.gender.accuracy,
            "age/accuracy": self.age.accuracy,
        }
        for task_name, metrics in (
            ("race", self.race),
            ("gender", self.gender),
            ("age", self.age),
        ):
            for class_id, recall in metrics.per_class_accuracy.items():
                flat[f"{task_name}/recall/class_{class_id}"] = recall
        return flat


def compute_per_task_metrics(
    *,
    race_logits: torch.Tensor,
    gender_logits: torch.Tensor,
    age_logits: torch.Tensor,
    race_labels: torch.Tensor,
    gender_labels: torch.Tensor,
    age_labels: torch.Tensor,
) -> PerTaskMetrics:
    """Compute :class:`TaskMetrics` for each head in one call.

    Args:
        race_logits: ``(B, 7)`` race logits.
        gender_logits: ``(B, 2)`` gender logits.
        age_logits: ``(B, 9)`` age logits.
        race_labels: ``(B,)`` race targets.
        gender_labels: ``(B,)`` gender targets.
        age_labels: ``(B,)`` age targets.

    Returns:
        A populated :class:`PerTaskMetrics`.
    """
    return PerTaskMetrics(
        race=TaskMetrics(
            accuracy=accuracy_top_k(race_logits, race_labels),
            per_class_accuracy=per_class_accuracy(
                race_logits, race_labels, num_classes=NUM_RACE_CLASSES
            ),
        ),
        gender=TaskMetrics(
            accuracy=accuracy_top_k(gender_logits, gender_labels),
            per_class_accuracy=per_class_accuracy(
                gender_logits, gender_labels, num_classes=NUM_GENDER_CLASSES
            ),
        ),
        age=TaskMetrics(
            accuracy=accuracy_top_k(age_logits, age_labels),
            per_class_accuracy=per_class_accuracy(
                age_logits, age_labels, num_classes=NUM_AGE_CLASSES
            ),
        ),
    )
