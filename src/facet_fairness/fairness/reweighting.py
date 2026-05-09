"""Pre-processing fairness via Kamiran-Calders sample reweighting.

This module implements the reweighting strategy of Kamiran and Calders
(2012): each training sample is assigned a non-negative weight chosen
so that the joint distribution of (sensitive attribute, target) becomes
indistinguishable from the product of the marginals (i.e. statistical
independence). When the multi-task loss is computed as a weighted mean,
the optimizer effectively trains on a re-balanced dataset without
duplicating or discarding any sample.

For a sensitive attribute ``A`` and target ``Y``, the weight of a sample
with ``A=a`` and ``Y=t`` is::

    w(a, t) = [P(A=a) * P(Y=t)] / P(A=a, Y=t)

When sensitive and target are already independent, all weights collapse
to 1.0 and the method is a no-op. When they are correlated, weights
greater than 1 are assigned to under-represented cells and weights less
than 1 to over-represented cells, with the sum of weights remaining
equal to the sample count.

References:
    Kamiran, F., and Calders, T. (2012). Data preprocessing techniques
        for classification without discrimination. KAIS.
    Karkkainen, K., and Joo, J. (2021). FairFace. WACV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ReweightingResult:
    """Output of Kamiran-Calders weight computation.

    Attributes:
        sample_weights: ``(N,)`` array of per-sample weights.
        cell_weights: Mapping ``(sensitive, target) -> weight`` documenting
            the per-cell multiplier. Useful for diagnostics and for
            applying the same weights to a held-out validation set.
        n_samples: Total number of samples reweighted.
    """

    sample_weights: np.ndarray[Any, Any]
    cell_weights: dict[tuple[int, int], float]
    n_samples: int

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict."""
        return {
            "cell_weights": {f"{a}_{t}": float(w) for (a, t), w in self.cell_weights.items()},
            "n_samples": int(self.n_samples),
            "weight_min": float(self.sample_weights.min()),
            "weight_max": float(self.sample_weights.max()),
            "weight_mean": float(self.sample_weights.mean()),
        }


def compute_kamiran_calders_weights(
    *,
    sensitive: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
) -> ReweightingResult:
    """Compute Kamiran-Calders sample weights enforcing target/sensitive independence.

    Args:
        sensitive: ``(N,)`` integer array of sensitive-attribute labels.
        target: ``(N,)`` integer array of target labels.

    Returns:
        A populated :class:`ReweightingResult` with per-sample weights
        and the per-cell weight table.

    Raises:
        ValueError: If shapes mismatch or arrays are empty.
    """
    if sensitive.shape != target.shape:
        msg = (
            f"sensitive and target must have identical shapes; "
            f"got {sensitive.shape} vs {target.shape}."
        )
        raise ValueError(msg)
    if sensitive.size == 0:
        msg = "sensitive is empty."
        raise ValueError(msg)

    n = sensitive.size
    unique_sensitive = np.unique(sensitive)
    unique_target = np.unique(target)

    # Marginal probabilities P(A) and P(Y).
    p_sensitive = {int(a): float((sensitive == a).sum()) / n for a in unique_sensitive}
    p_target = {int(t): float((target == t).sum()) / n for t in unique_target}

    # Joint probabilities P(A, Y) and per-cell weights.
    cell_weights: dict[tuple[int, int], float] = {}
    for a in unique_sensitive:
        for t in unique_target:
            mask = (sensitive == a) & (target == t)
            n_at = int(mask.sum())
            if n_at == 0:
                # Empty cell: weight is undefined. We assign 0.0 so that
                # any future sample landing in this cell contributes
                # nothing rather than producing NaN or infinite loss.
                cell_weights[int(a), int(t)] = 0.0
                continue
            p_joint = n_at / n
            p_indep = p_sensitive[int(a)] * p_target[int(t)]
            cell_weights[int(a), int(t)] = p_indep / p_joint

    # Broadcast cell weights back to the per-sample array.
    sample_weights = np.empty(n, dtype=np.float64)
    for (a, t), w in cell_weights.items():
        mask = (sensitive == a) & (target == t)
        sample_weights[mask] = w

    return ReweightingResult(
        sample_weights=sample_weights,
        cell_weights=cell_weights,
        n_samples=n,
    )


def apply_cell_weights(
    *,
    sensitive: np.ndarray[Any, Any],
    target: np.ndarray[Any, Any],
    cell_weights: dict[tuple[int, int], float],
) -> np.ndarray[Any, Any]:
    """Broadcast a precomputed cell-weight table onto a held-out set.

    Used to apply the SAME weights (computed on training data) to the
    validation or test set, ensuring consistency.

    Args:
        sensitive: ``(N,)`` sensitive-attribute labels.
        target: ``(N,)`` target labels.
        cell_weights: Mapping produced by
            :func:`compute_kamiran_calders_weights`.

    Returns:
        ``(N,)`` array of per-sample weights.

    Raises:
        ValueError: If shapes mismatch or arrays are empty.
    """
    if sensitive.shape != target.shape:
        msg = (
            f"sensitive and target must have identical shapes; "
            f"got {sensitive.shape} vs {target.shape}."
        )
        raise ValueError(msg)
    if sensitive.size == 0:
        msg = "sensitive is empty."
        raise ValueError(msg)

    weights = np.empty(sensitive.size, dtype=np.float64)
    for i in range(sensitive.size):
        key = (int(sensitive[i]), int(target[i]))
        # Cells unseen at training time receive weight 0.0 (consistent
        # with empty-cell handling in compute_kamiran_calders_weights).
        weights[i] = cell_weights.get(key, 0.0)
    return weights
