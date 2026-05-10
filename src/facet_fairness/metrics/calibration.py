"""Per-group expected calibration error (ECE) for fairness analysis (Phase 6.B).

This module implements:
  * Standard top-1 ECE following Naeini et al. (2015) and Guo et al. (2017),
    which estimates the average gap between confidence and accuracy across
    equal-width binnings of the predicted probability.
  * A per-group extension that computes ECE separately for each value of a
    sensitive attribute (e.g. race), exposing systematic miscalibration
    that is invisible to overall ECE. Such per-group calibration gaps are
    a complementary fairness diagnostic to accuracy-based gaps:
    Pleiss et al. (NeurIPS 2017) showed that calibration and equalized
    odds are mutually exclusive in general, so a model can satisfy one
    while violating the other.

Reference:
    Naeini, M. P., Cooper, G. F., Hauskrecht, M. (2015). Obtaining
    Well Calibrated Probabilities Using Bayesian Binning. AAAI.
    Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017).
    On Calibration of Modern Neural Networks. ICML.
    Pleiss, G. et al. (2017). On Fairness and Calibration. NeurIPS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Default number of equal-width confidence bins.
_DEFAULT_N_BINS: int = 10
# Minimum samples in a (group, bin) pair to count it; smaller pairs are
# excluded from the ECE summation rather than skewed.
_MIN_BIN_COUNT: int = 1
# Minimum samples in a group to compute its ECE reliably.
_MIN_GROUP_SAMPLES: int = 50


@dataclass(frozen=True, slots=True)
class CalibrationBin:
    """One reliability-diagram bin.

    Attributes:
        lower: Lower edge of the bin in ``[0, 1]``.
        upper: Upper edge of the bin in ``[0, 1]``.
        n_samples: Count of predictions whose confidence fell in the bin.
        mean_confidence: Mean predicted probability of those samples.
        mean_accuracy: Mean correctness of those predictions.
    """

    lower: float
    upper: float
    n_samples: int
    mean_confidence: float
    mean_accuracy: float


@dataclass(frozen=True, slots=True)
class ECEResult:
    """Output of compute_ece for one (sub)set of predictions.

    Attributes:
        ece: Scalar expected calibration error in ``[0, 1]``.
        n_bins: Number of bins used.
        n_samples: Total predictions counted.
        bins: List of :class:`CalibrationBin` for plotting reliability
            diagrams. Bins with zero samples are still returned but
            with all NaN means.
    """

    ece: float
    n_bins: int
    n_samples: int
    bins: list[CalibrationBin]


@dataclass(frozen=True, slots=True)
class PerGroupECEResult:
    """Output of compute_per_group_ece.

    Attributes:
        per_group_ece: dict mapping group index to its scalar ECE.
        per_group_results: dict mapping group index to its :class:`ECEResult`.
        gap: ``max - min`` of per-group ECEs (worst-case calibration gap).
        worst_group: Group index with the highest ECE.
        best_group: Group index with the lowest ECE.
        low_confidence_groups: Groups with fewer than
            ``_MIN_GROUP_SAMPLES`` samples; their ECE is reported but
            should be interpreted with caution.
    """

    per_group_ece: dict[int, float]
    per_group_results: dict[int, ECEResult]
    gap: float
    worst_group: int
    best_group: int
    low_confidence_groups: list[int]


def compute_ece(
    *,
    confidences: np.ndarray[Any, Any],
    correctness: np.ndarray[Any, Any],
    n_bins: int = _DEFAULT_N_BINS,
) -> ECEResult:
    """Compute top-1 expected calibration error.

    Args:
        confidences: ``(N,)`` predicted probabilities for the predicted
            class (i.e. ``softmax(logits).max(axis=1)``).
        correctness: ``(N,)`` binary indicators (0 or 1) of whether the
            predicted class equals the ground-truth label.
        n_bins: Number of equal-width bins on ``[0, 1]``.

    Returns:
        An :class:`ECEResult`.

    Raises:
        ValueError: If shapes mismatch, inputs are empty, or
            ``confidences`` lies outside ``[0, 1]``.
    """
    if confidences.shape != correctness.shape:
        msg = (
            "confidences and correctness must share shape; got "
            f"{confidences.shape} and {correctness.shape}."
        )
        raise ValueError(msg)
    if confidences.size == 0:
        msg = "Inputs are empty."
        raise ValueError(msg)
    if (confidences < 0.0).any() or (confidences > 1.0).any():
        msg = "confidences must lie in [0, 1]."
        raise ValueError(msg)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = int(confidences.size)
    bins: list[CalibrationBin] = []
    weighted_gap = 0.0

    for i in range(n_bins):
        lower = float(bin_edges[i])
        upper = float(bin_edges[i + 1])
        # Last bin is right-inclusive to capture confidences == 1.0.
        if i == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)
        n_in_bin = int(mask.sum())
        if n_in_bin < _MIN_BIN_COUNT:
            bins.append(
                CalibrationBin(
                    lower=lower,
                    upper=upper,
                    n_samples=0,
                    mean_confidence=float("nan"),
                    mean_accuracy=float("nan"),
                )
            )
            continue
        mean_conf = float(confidences[mask].mean())
        mean_acc = float(correctness[mask].mean())
        bins.append(
            CalibrationBin(
                lower=lower,
                upper=upper,
                n_samples=n_in_bin,
                mean_confidence=mean_conf,
                mean_accuracy=mean_acc,
            )
        )
        weighted_gap += (n_in_bin / n_total) * abs(mean_acc - mean_conf)

    return ECEResult(
        ece=float(weighted_gap),
        n_bins=n_bins,
        n_samples=n_total,
        bins=bins,
    )


def compute_per_group_ece(
    *,
    confidences: np.ndarray[Any, Any],
    correctness: np.ndarray[Any, Any],
    sensitive: np.ndarray[Any, Any],
    n_bins: int = _DEFAULT_N_BINS,
) -> PerGroupECEResult:
    """Compute ECE separately for each value of a sensitive attribute.

    Args:
        confidences: ``(N,)`` top-1 predicted probabilities.
        correctness: ``(N,)`` 0/1 correctness indicators.
        sensitive: ``(N,)`` integer group labels (e.g. race).
        n_bins: Bins per group.

    Returns:
        A :class:`PerGroupECEResult` with per-group ECEs and the
        max - min gap.

    Raises:
        ValueError: On shape mismatch, empty inputs, or invalid
            confidence range (delegated to compute_ece).
    """
    if not (confidences.shape == correctness.shape == sensitive.shape):
        msg = (
            "confidences, correctness, sensitive must share shape; got "
            f"{confidences.shape}, {correctness.shape}, {sensitive.shape}."
        )
        raise ValueError(msg)
    if confidences.size == 0:
        msg = "Inputs are empty."
        raise ValueError(msg)

    per_group_ece: dict[int, float] = {}
    per_group_results: dict[int, ECEResult] = {}
    low_confidence: list[int] = []

    for group in np.unique(sensitive):
        group_int = int(group)
        mask = sensitive == group
        n_in_group = int(mask.sum())
        result = compute_ece(
            confidences=confidences[mask],
            correctness=correctness[mask],
            n_bins=n_bins,
        )
        per_group_ece[group_int] = result.ece
        per_group_results[group_int] = result
        if n_in_group < _MIN_GROUP_SAMPLES:
            low_confidence.append(group_int)

    if not per_group_ece:
        msg = "No groups found in sensitive."
        raise ValueError(msg)

    eces = list(per_group_ece.values())
    worst_group = max(per_group_ece, key=lambda g: per_group_ece[g])
    best_group = min(per_group_ece, key=lambda g: per_group_ece[g])
    gap = float(max(eces) - min(eces))

    return PerGroupECEResult(
        per_group_ece=per_group_ece,
        per_group_results=per_group_results,
        gap=gap,
        worst_group=worst_group,
        best_group=best_group,
        low_confidence_groups=low_confidence,
    )
