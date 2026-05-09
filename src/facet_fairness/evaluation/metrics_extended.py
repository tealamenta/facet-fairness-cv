"""Extended classification metrics with statistical confidence intervals.

This module complements :mod:`facet_fairness.metrics.classification`
(plain accuracy and per-class recall) with metrics required for a
publication-grade evaluation: precision, recall, F1, ROC-AUC, and
Wilson score confidence intervals on accuracy estimates.

Why Wilson over normal approximation:
    The normal approximation for binomial proportions performs poorly
    for small sample sizes and proportions near 0 or 1, both of which
    occur in fairness analysis (e.g. recall on a 22-sample minority
    subgroup). The Wilson score interval (Wilson, 1927) is the
    standard recommendation in modern statistical practice (Brown,
    Cai, DasGupta, 2001).

References:
    Wilson, E. B. (1927). Probable inference, the law of succession,
        and statistical inference. Journal of the American Statistical
        Association.
    Brown, L. D., Cai, T. T., and DasGupta, A. (2001). Interval
        estimation for a binomial proportion. Statistical Science.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

if TYPE_CHECKING:
    import torch


# Z-score for the standard 95% two-sided confidence interval.
_WILSON_Z_95: float = 1.959963984540054


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Symmetric or asymmetric confidence interval on a proportion.

    Attributes:
        point: Point estimate (e.g. accuracy in [0, 1]).
        lower: Lower CI bound.
        upper: Upper CI bound.
        n_samples: Sample size used to derive the interval.
        method: Name of the interval method (e.g. ``"wilson"``).
    """

    point: float
    lower: float
    upper: float
    n_samples: int
    method: str

    def to_dict(self) -> dict[str, float | int | str]:
        """Serialize to a JSON-friendly dict."""
        return {
            "point": float(self.point),
            "lower": float(self.lower),
            "upper": float(self.upper),
            "n_samples": int(self.n_samples),
            "method": str(self.method),
        }


def wilson_interval(successes: int, n: int, *, z: float = _WILSON_Z_95) -> ConfidenceInterval:
    """Compute a Wilson score confidence interval for a binomial proportion.

    Args:
        successes: Number of correct predictions (0 <= successes <= n).
        n: Total number of trials.
        z: Standard score for the desired confidence level (default
            ``1.96`` for a 95 percent two-sided interval).

    Returns:
        A :class:`ConfidenceInterval` with the Wilson bounds.

    Raises:
        ValueError: If ``successes`` is not in ``[0, n]`` or ``n == 0``.
    """
    if n <= 0:
        msg = f"n must be positive, got {n}."
        raise ValueError(msg)
    if not 0 <= successes <= n:
        msg = f"successes must lie in [0, {n}], got {successes}."
        raise ValueError(msg)

    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p_hat + z2 / (2 * n)) / denom
    half_width = (z * math.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n))) / denom
    lower = max(0.0, centre - half_width)
    upper = min(1.0, centre + half_width)
    return ConfidenceInterval(
        point=p_hat,
        lower=lower,
        upper=upper,
        n_samples=n,
        method="wilson",
    )


def accuracy_with_ci(predictions: torch.Tensor, labels: torch.Tensor) -> ConfidenceInterval:
    """Top-1 accuracy with a Wilson 95 percent confidence interval.

    Args:
        predictions: ``(N,)`` long tensor of class predictions.
        labels: ``(N,)`` long tensor of ground-truth labels.

    Returns:
        A :class:`ConfidenceInterval`.

    Raises:
        ValueError: If shapes mismatch or are empty.
    """
    if predictions.shape != labels.shape:
        msg = (
            f"predictions and labels must have identical shapes; "
            f"got {tuple(predictions.shape)} vs {tuple(labels.shape)}."
        )
        raise ValueError(msg)
    n = int(predictions.numel())
    if n == 0:
        msg = "predictions is empty."
        raise ValueError(msg)
    successes = int((predictions == labels).sum().item())
    return wilson_interval(successes, n)


@dataclass(frozen=True, slots=True)
class ExtendedTaskMetrics:
    """Extended per-task metrics suitable for a fairness evaluation.

    Attributes:
        accuracy: Wilson-CI-wrapped top-1 accuracy.
        precision_macro: Sklearn macro precision.
        recall_macro: Sklearn macro recall.
        f1_macro: Sklearn macro F1.
        auc_ovr: One-vs-rest macro ROC-AUC, or ``None`` when only one
            class is present in ``labels``.
    """

    accuracy: ConfidenceInterval
    precision_macro: float
    recall_macro: float
    f1_macro: float
    auc_ovr: float | None

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict."""
        return {
            "accuracy": self.accuracy.to_dict(),
            "precision_macro": float(self.precision_macro),
            "recall_macro": float(self.recall_macro),
            "f1_macro": float(self.f1_macro),
            "auc_ovr": None if self.auc_ovr is None else float(self.auc_ovr),
        }


def compute_extended_metrics(
    *,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    probabilities: torch.Tensor | None = None,
) -> ExtendedTaskMetrics:
    """Compute the full set of extended metrics for a single task.

    Args:
        predictions: ``(N,)`` argmax predictions.
        labels: ``(N,)`` ground-truth labels.
        probabilities: Optional ``(N, C)`` softmax probabilities,
            required for ROC-AUC. If omitted, ``auc_ovr`` is ``None``.

    Returns:
        A populated :class:`ExtendedTaskMetrics`.
    """
    preds_np = predictions.cpu().numpy()
    labels_np = labels.cpu().numpy()

    accuracy = accuracy_with_ci(predictions, labels)
    precision = float(precision_score(labels_np, preds_np, average="macro", zero_division=0))
    recall = float(recall_score(labels_np, preds_np, average="macro", zero_division=0))
    f1 = float(f1_score(labels_np, preds_np, average="macro", zero_division=0))

    auc: float | None = None
    if probabilities is not None and len(np.unique(labels_np)) > 1:
        try:
            auc = float(
                roc_auc_score(
                    labels_np,
                    probabilities.cpu().numpy(),
                    multi_class="ovr",
                    average="macro",
                )
            )
        except ValueError:
            # AUC undefined for some pathological label distributions
            # (e.g. only one class present in labels even after the
            # unique check, due to NaN handling). Fail safe.
            auc = None

    return ExtendedTaskMetrics(
        accuracy=accuracy,
        precision_macro=precision,
        recall_macro=recall,
        f1_macro=f1,
        auc_ovr=auc,
    )
