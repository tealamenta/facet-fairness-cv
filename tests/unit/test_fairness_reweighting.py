"""Unit tests for Kamiran-Calders reweighting."""

from __future__ import annotations

import math

import numpy as np
import pytest

from facet_fairness.fairness.reweighting import (
    ReweightingResult,
    apply_cell_weights,
    compute_kamiran_calders_weights,
)


class TestKamiranCaldersWeights:
    def test_returns_result(self) -> None:
        rng = np.random.default_rng(0)
        sensitive = rng.integers(0, 3, size=100)
        target = rng.integers(0, 2, size=100)
        result = compute_kamiran_calders_weights(sensitive=sensitive, target=target)
        assert isinstance(result, ReweightingResult)

    def test_independent_yields_uniform_weights(self) -> None:
        # Construct a perfectly balanced 2x2 dataset:
        # 25 samples in each (sensitive, target) cell.
        n_per_cell = 25
        sensitive = np.repeat([0, 0, 1, 1], n_per_cell)
        target = np.tile([0, 1, 0, 1], n_per_cell)
        result = compute_kamiran_calders_weights(sensitive=sensitive, target=target)
        assert result.n_samples == 4 * n_per_cell
        # All four cells should have weight 1.0.
        for w in result.cell_weights.values():
            assert math.isclose(w, 1.0, abs_tol=1e-9)
        assert np.allclose(result.sample_weights, 1.0)

    def test_correlated_yields_nonuniform_weights(self) -> None:
        # Strong correlation: most (0, 0) and (1, 1), few (0, 1) and (1, 0).
        sensitive = np.array([0] * 90 + [1] * 90 + [0] * 10 + [1] * 10)
        target = np.array([0] * 90 + [1] * 90 + [1] * 10 + [0] * 10)
        result = compute_kamiran_calders_weights(sensitive=sensitive, target=target)
        # Cells (0, 0) and (1, 1) are over-represented -> weights < 1.
        # Cells (0, 1) and (1, 0) are under-represented -> weights > 1.
        assert result.cell_weights[0, 0] < 1.0
        assert result.cell_weights[1, 1] < 1.0
        assert result.cell_weights[0, 1] > 1.0
        assert result.cell_weights[1, 0] > 1.0

    def test_sum_of_weights_equals_n(self) -> None:
        # The construction guarantees sum(sample_weights) ~= N.
        rng = np.random.default_rng(42)
        sensitive = rng.integers(0, 3, size=500)
        target = rng.integers(0, 2, size=500)
        result = compute_kamiran_calders_weights(sensitive=sensitive, target=target)
        # Note: equality holds when all (a, t) cells are non-empty.
        assert math.isclose(result.sample_weights.sum(), 500.0, rel_tol=1e-9)

    def test_empty_cell_yields_zero_weight(self) -> None:
        # No samples with (sensitive=1, target=0).
        sensitive = np.array([0, 0, 0, 1, 1, 1])
        target = np.array([0, 1, 0, 1, 1, 1])
        result = compute_kamiran_calders_weights(sensitive=sensitive, target=target)
        # Cell (1, 0) is empty -> weight 0.0
        assert result.cell_weights[1, 0] == 0.0

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="identical shapes"):
            compute_kamiran_calders_weights(
                sensitive=np.array([0, 1, 0]),
                target=np.array([0, 1]),
            )

    def test_empty_arrays_raise(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            compute_kamiran_calders_weights(
                sensitive=np.array([], dtype=int),
                target=np.array([], dtype=int),
            )


class TestApplyCellWeights:
    def test_applies_known_weights_correctly(self) -> None:
        cell_weights = {(0, 0): 0.5, (0, 1): 1.5, (1, 0): 1.5, (1, 1): 0.5}
        sensitive = np.array([0, 1, 0, 1])
        target = np.array([0, 0, 1, 1])
        weights = apply_cell_weights(
            sensitive=sensitive,
            target=target,
            cell_weights=cell_weights,
        )
        expected = np.array([0.5, 1.5, 1.5, 0.5])
        assert np.allclose(weights, expected)

    def test_unseen_cell_receives_zero(self) -> None:
        # Training data never produced (1, 0) -> apply returns 0.0 there.
        cell_weights = {(0, 0): 1.0, (0, 1): 1.0, (1, 1): 1.0}
        sensitive = np.array([0, 1, 1])
        target = np.array([0, 0, 1])  # second sample is (1, 0), unseen.
        weights = apply_cell_weights(
            sensitive=sensitive,
            target=target,
            cell_weights=cell_weights,
        )
        assert weights[0] == 1.0
        assert weights[1] == 0.0
        assert weights[2] == 1.0

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="identical shapes"):
            apply_cell_weights(
                sensitive=np.array([0]),
                target=np.array([0, 1]),
                cell_weights={},
            )


class TestSerialization:
    def test_to_dict_contains_summary(self) -> None:
        sensitive = np.array([0, 0, 1, 1])
        target = np.array([0, 1, 0, 1])
        result = compute_kamiran_calders_weights(sensitive=sensitive, target=target)
        d = result.to_dict()
        assert "cell_weights" in d
        assert "n_samples" in d
        assert "weight_min" in d
        assert "weight_max" in d
        assert "weight_mean" in d
        # Cell weights serialized as "{a}_{t}" string keys
        assert "0_0" in d["cell_weights"]
