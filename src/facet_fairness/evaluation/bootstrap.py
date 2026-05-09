"""Bootstrap confidence intervals and p-values for fairness gaps.

This module implements non-parametric bootstrap resampling to assess
the statistical reliability of observed fairness disparities. The core
primitive :func:`bootstrap_fairness_gap` resamples the test set with
replacement, recomputes the gap on each resample, and returns:

- the observed (point) gap on the original sample,
- a 95 percent percentile confidence interval,
- a one-sided p-value testing the null hypothesis ``gap == 0``.

References:
    Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife.
        Annals of Statistics.
    Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity
        in supervised learning. NeurIPS.
"""

from __future__ import annotations

from collections.abc import Callable  # noqa: TC003 -- runtime annotation
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_N_RESAMPLES: int = 1000
DEFAULT_ALPHA: float = 0.05

# A fairness gap requires at least two distinct groups to be defined.
_MIN_GROUPS_FOR_GAP: int = 2


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Output of a non-parametric bootstrap on a fairness gap."""

    observed: float
    ci_lower: float
    ci_upper: float
    p_value_zero: float
    n_resamples: int
    alpha: float

    def to_dict(self) -> dict[str, float | int]:
        """Serialize to a JSON-friendly dict."""
        return {
            "observed": float(self.observed),
            "ci_lower": float(self.ci_lower),
            "ci_upper": float(self.ci_upper),
            "p_value_zero": float(self.p_value_zero),
            "n_resamples": int(self.n_resamples),
            "alpha": float(self.alpha),
        }


def per_group_accuracy_gap(correct: np.ndarray[Any, Any], sensitive: np.ndarray[Any, Any]) -> float:
    """Compute max minus min per-group accuracy on a single sample."""
    unique_groups = np.unique(sensitive)
    if len(unique_groups) < _MIN_GROUPS_FOR_GAP:
        return 0.0

    accuracies: list[float] = []
    for g in unique_groups:
        mask = sensitive == g
        if mask.sum() == 0:
            continue
        accuracies.append(float(correct[mask].mean()))
    if len(accuracies) < _MIN_GROUPS_FOR_GAP:
        return 0.0
    return max(accuracies) - min(accuracies)


def bootstrap_fairness_gap(
    *,
    correct: np.ndarray[Any, Any],
    sensitive: np.ndarray[Any, Any],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 42,
    statistic_fn: Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], float] | None = None,
) -> BootstrapResult:
    """Bootstrap a fairness gap statistic with percentile CI and p-value."""
    if correct.shape != sensitive.shape:
        msg = (
            f"correct and sensitive must have identical shapes; "
            f"got {correct.shape} vs {sensitive.shape}."
        )
        raise ValueError(msg)
    if correct.size == 0:
        msg = "correct is empty."
        raise ValueError(msg)
    if n_resamples <= 0:
        msg = f"n_resamples must be positive, got {n_resamples}."
        raise ValueError(msg)
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must lie in (0, 1), got {alpha}."
        raise ValueError(msg)

    fn = statistic_fn if statistic_fn is not None else per_group_accuracy_gap
    rng = np.random.default_rng(seed)

    observed = fn(correct, sensitive)
    n = correct.size

    replicates = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        indices = rng.integers(0, n, size=n)
        replicates[i] = fn(correct[indices], sensitive[indices])

    lower_q = alpha / 2
    upper_q = 1.0 - alpha / 2
    ci_lower = float(np.quantile(replicates, lower_q))
    ci_upper = float(np.quantile(replicates, upper_q))

    p_one_sided = float(np.mean(replicates <= 0.0))
    p_value = min(1.0, 2.0 * p_one_sided)

    return BootstrapResult(
        observed=float(observed),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_value_zero=p_value,
        n_resamples=n_resamples,
        alpha=alpha,
    )
