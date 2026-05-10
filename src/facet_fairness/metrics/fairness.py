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


# ---------------------------------------------------------------------------
# Worst-Case Intersectional Subgroup Disparity (Phase 6.A)
# ---------------------------------------------------------------------------
# Reference:
#   Foulds, J. R. et al. (2020). An Intersectional Definition of Fairness.
#   IEEE ICDE; arXiv:1807.08362.
#   Extended to worst-case ratio framing as in Ghosh et al. (2021),
#   "Characterizing Intersectional Group Fairness with Worst-Case
#   Comparisons", arXiv:2101.01673.
#
# Rationale: a max - min gap on a single sensitive attribute can hide
# systematic disadvantage of small intersectional cells (e.g. dark-skinned
# women in Buolamwini & Gebru 2018). The worst-case subgroup ratio
# computes accuracy on every (race, gender) cell and reports the
# min / max ratio: a value of 1.0 indicates perfect parity across all
# 14 cells, while 0.0 means the worst cell has zero accuracy.

# Minimum number of samples in a cell to consider its accuracy reliable.
_MIN_CELL_SAMPLES_FOR_RELIABLE_ACC: int = 30


@dataclass(frozen=True, slots=True)
class WorstCaseSubgroupResult:
    """Output of worst_case_subgroup_ratio.

    Attributes:
        min_accuracy: Lowest cell accuracy across all (race, gender) cells.
        max_accuracy: Highest cell accuracy across all cells.
        ratio: ``min_accuracy / max_accuracy`` in ``[0, 1]``. 1.0 means
            perfect parity, 0.0 means the worst cell predicts nothing.
        worst_cell: ``(race_idx, gender_idx)`` of the worst-performing cell.
        best_cell: ``(race_idx, gender_idx)`` of the best-performing cell.
        cell_accuracies: dict mapping ``(race_idx, gender_idx)`` to
            (accuracy, n_samples). Cells with n_samples below the
            reliability threshold are still included but should be
            interpreted with caution; ``low_confidence_cells`` lists them.
        low_confidence_cells: list of ``(race_idx, gender_idx)`` where
            n_samples < _MIN_CELL_SAMPLES_FOR_RELIABLE_ACC.
    """

    min_accuracy: float
    max_accuracy: float
    ratio: float
    worst_cell: tuple[int, int]
    best_cell: tuple[int, int]
    cell_accuracies: dict[tuple[int, int], tuple[float, int]]
    low_confidence_cells: list[tuple[int, int]]


def worst_case_subgroup_ratio(
    *,
    predictions: np.ndarray[Any, Any],
    labels: np.ndarray[Any, Any],
    race: np.ndarray[Any, Any],
    gender: np.ndarray[Any, Any],
    n_races: int = 7,
    n_genders: int = 2,
) -> WorstCaseSubgroupResult:
    """Compute worst-case intersectional accuracy ratio across (race, gender).

    For each of the ``n_races * n_genders`` cells, computes the per-cell
    accuracy ``P(pred == label | race, gender)``. Returns the minimum,
    maximum, and their ratio, plus the argmin / argmax cells.

    Args:
        predictions: ``(N,)`` predicted class indices.
        labels: ``(N,)`` ground-truth class indices.
        race: ``(N,)`` integer race labels in ``[0, n_races)``.
        gender: ``(N,)`` integer gender labels in ``[0, n_genders)``.
        n_races: Number of race classes (default 7 for FairFace).
        n_genders: Number of gender classes (default 2 for FairFace).

    Returns:
        A :class:`WorstCaseSubgroupResult`.

    Raises:
        ValueError: If input arrays have mismatched shapes or are empty.
    """
    if not (predictions.shape == labels.shape == race.shape == gender.shape):
        msg = (
            "predictions, labels, race, gender must share the same shape; "
            f"got {predictions.shape}, {labels.shape}, "
            f"{race.shape}, {gender.shape}."
        )
        raise ValueError(msg)
    if predictions.size == 0:
        msg = "Input arrays are empty."
        raise ValueError(msg)

    correct = (predictions == labels).astype(np.float64)
    cell_accuracies: dict[tuple[int, int], tuple[float, int]] = {}
    low_confidence: list[tuple[int, int]] = []
    for race_idx in range(n_races):
        for gender_idx in range(n_genders):
            mask = (race == race_idx) & (gender == gender_idx)
            n_in_cell = int(mask.sum())
            if n_in_cell == 0:
                continue
            cell_acc = float(correct[mask].mean())
            cell_accuracies[(race_idx, gender_idx)] = (cell_acc, n_in_cell)
            if n_in_cell < _MIN_CELL_SAMPLES_FOR_RELIABLE_ACC:
                low_confidence.append((race_idx, gender_idx))

    if not cell_accuracies:
        msg = "No (race, gender) cells found in the inputs."
        raise ValueError(msg)

    accs = {cell: acc for cell, (acc, _n) in cell_accuracies.items()}
    worst_cell = min(accs, key=lambda c: accs[c])
    best_cell = max(accs, key=lambda c: accs[c])
    min_acc = accs[worst_cell]
    max_acc = accs[best_cell]
    ratio = min_acc / max_acc if max_acc > 0.0 else 0.0

    return WorstCaseSubgroupResult(
        min_accuracy=min_acc,
        max_accuracy=max_acc,
        ratio=ratio,
        worst_cell=worst_cell,
        best_cell=best_cell,
        cell_accuracies=cell_accuracies,
        low_confidence_cells=low_confidence,
    )
