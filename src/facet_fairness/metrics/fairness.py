"""Group-fairness metrics for FairFace evaluation.

This module implements three complementary fairness metrics adapted
from the standard supervised-learning fairness literature:

- :func:`demographic_parity_difference`: difference in positive-prediction
  rate across protected groups, regardless of the ground-truth label.
  Captures representation bias.
- :func:`equalized_odds_difference`: maximum gap in TPR or FPR across
  protected groups. Captures error-rate bias.
- :func:`equal_opportunity_difference`: TPR gap only (Hardt et al. 2016).
  The most widely-used single-number fairness metric.

All metrics are reported as gaps (max minus min over groups), with
``0.0`` denoting perfect parity. Per-group component values are also
returned through :class:`FairnessReport` for full transparency.

References:
    Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity
        in supervised learning. NeurIPS.
    Karkkainen, K., and Joo, J. (2021). FairFace. WACV.
    Verma, S., and Rubin, J. (2018). Fairness definitions explained.
        FairWare workshop, ICSE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# A fairness gap requires at least two distinct protected groups.
_MIN_GROUPS_FOR_GAP: int = 2

# Threshold below which a per-group sample size is flagged as too small
# for reliable fairness inference (matches the Phase 1.H low-confidence
# convention used in DatasetBiasReport).
_LOW_CONFIDENCE_THRESHOLD: int = 50


@dataclass(frozen=True, slots=True)
class GroupRates:
    """Per-group rates used by the three fairness metrics.

    Attributes:
        group: Identifier of the protected group (e.g. race index).
        n_samples: Number of samples in the group.
        positive_prediction_rate: Fraction predicted positive (any label).
        true_positive_rate: TPR (recall) on the positive class. ``NaN``
            when the group has no positive samples.
        false_positive_rate: FPR on the positive class. ``NaN`` when the
            group has no negative samples.
        is_low_confidence: ``True`` when ``n_samples < 50``.
    """

    group: int
    n_samples: int
    positive_prediction_rate: float
    true_positive_rate: float
    false_positive_rate: float
    is_low_confidence: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict."""
        return {
            "group": int(self.group),
            "n_samples": int(self.n_samples),
            "positive_prediction_rate": float(self.positive_prediction_rate),
            "true_positive_rate": float(self.true_positive_rate),
            "false_positive_rate": float(self.false_positive_rate),
            "is_low_confidence": bool(self.is_low_confidence),
        }


@dataclass(frozen=True, slots=True)
class FairnessReport:
    """Complete fairness report for one binary task across protected groups.

    Attributes:
        per_group: List of :class:`GroupRates`, one entry per group.
        demographic_parity_gap: max - min of positive_prediction_rate.
        equalized_odds_gap: max(TPR_gap, FPR_gap).
        equal_opportunity_gap: max - min of true_positive_rate.
        target_label: Numeric label treated as the positive class.
        n_low_confidence_groups: Count of groups flagged low-confidence.
    """

    per_group: list[GroupRates]
    demographic_parity_gap: float
    equalized_odds_gap: float
    equal_opportunity_gap: float
    target_label: int = 1
    n_low_confidence_groups: int = field(default=0)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict."""
        return {
            "per_group": [g.to_dict() for g in self.per_group],
            "demographic_parity_gap": float(self.demographic_parity_gap),
            "equalized_odds_gap": float(self.equalized_odds_gap),
            "equal_opportunity_gap": float(self.equal_opportunity_gap),
            "target_label": int(self.target_label),
            "n_low_confidence_groups": int(self.n_low_confidence_groups),
        }


def _compute_group_rates(
    *,
    predictions: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    group_mask: np.ndarray[Any, Any],
    group_id: int,
    target_label: int,
) -> GroupRates:
    """Compute the four rates for a single group."""
    n_samples = int(group_mask.sum())
    if n_samples == 0:
        return GroupRates(
            group=group_id,
            n_samples=0,
            positive_prediction_rate=float("nan"),
            true_positive_rate=float("nan"),
            false_positive_rate=float("nan"),
            is_low_confidence=True,
        )

    preds_g = predictions[group_mask]
    labels_g = labels[group_mask]

    pred_positive = preds_g == target_label
    true_positive = labels_g == target_label
    true_negative = ~true_positive

    n_positive = int(true_positive.sum())
    n_negative = int(true_negative.sum())

    pos_pred_rate = float(pred_positive.mean())
    tpr = float(pred_positive[true_positive].mean()) if n_positive > 0 else float("nan")
    fpr = float(pred_positive[true_negative].mean()) if n_negative > 0 else float("nan")

    return GroupRates(
        group=group_id,
        n_samples=n_samples,
        positive_prediction_rate=pos_pred_rate,
        true_positive_rate=tpr,
        false_positive_rate=fpr,
        is_low_confidence=n_samples < _LOW_CONFIDENCE_THRESHOLD,
    )


def _safe_gap(values: list[float]) -> float:
    """Compute max - min ignoring NaN; return 0.0 if fewer than two valid values."""
    finite = [v for v in values if not np.isnan(v)]
    if len(finite) < _MIN_GROUPS_FOR_GAP:
        return 0.0
    return max(finite) - min(finite)


def compute_fairness_report(
    *,
    predictions: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    sensitive: np.ndarray[Any, Any],
    target_label: int = 1,
) -> FairnessReport:
    """Compute a full fairness report for a binary classification task.

    Args:
        predictions: ``(N,)`` integer array of model predictions.
        labels: ``(N,)`` integer array of ground-truth labels.
        sensitive: ``(N,)`` integer array of sensitive-group labels.
        target_label: Numeric label considered the positive class
            (default ``1``; for FairFace gender, ``1`` is "Female").

    Returns:
        A populated :class:`FairnessReport`.

    Raises:
        ValueError: If shapes mismatch or arrays are empty.
    """
    if predictions.shape != labels.shape or predictions.shape != sensitive.shape:
        msg = (
            "predictions, labels, and sensitive must have identical shapes; "
            f"got {predictions.shape}, {labels.shape}, {sensitive.shape}."
        )
        raise ValueError(msg)
    if predictions.size == 0:
        msg = "predictions is empty."
        raise ValueError(msg)

    unique_groups = np.unique(sensitive)
    per_group: list[GroupRates] = []
    for g in unique_groups:
        mask = sensitive == g
        rates = _compute_group_rates(
            predictions=predictions,
            labels=labels,
            group_mask=mask,
            group_id=int(g),
            target_label=target_label,
        )
        per_group.append(rates)

    pos_rates = [g.positive_prediction_rate for g in per_group]
    tpr_values = [g.true_positive_rate for g in per_group]
    fpr_values = [g.false_positive_rate for g in per_group]

    demographic_parity_gap = _safe_gap(pos_rates)
    tpr_gap = _safe_gap(tpr_values)
    fpr_gap = _safe_gap(fpr_values)
    equalized_odds_gap = max(tpr_gap, fpr_gap)
    equal_opportunity_gap = tpr_gap

    n_low_confidence = sum(1 for g in per_group if g.is_low_confidence)

    return FairnessReport(
        per_group=per_group,
        demographic_parity_gap=demographic_parity_gap,
        equalized_odds_gap=equalized_odds_gap,
        equal_opportunity_gap=equal_opportunity_gap,
        target_label=target_label,
        n_low_confidence_groups=n_low_confidence,
    )
