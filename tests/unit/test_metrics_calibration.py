"""Unit tests for facet_fairness.metrics.calibration (Phase 6.B)."""

from __future__ import annotations

import numpy as np
import pytest

from facet_fairness.metrics.calibration import (
    CalibrationBin,
    ECEResult,
    PerGroupECEResult,
    compute_ece,
    compute_per_group_ece,
)

_PERFECT_TOLERANCE: float = 1e-6


class TestComputeECE:
    """Tests for compute_ece."""

    def test_perfectly_calibrated_yields_zero_ece(self) -> None:
        """When mean_confidence == mean_accuracy in every bin, ECE = 0."""
        # 100 samples with confidence 0.7, 70 of which are correct.
        n = 100
        confidences = np.full(n, 0.7)
        correctness = np.zeros(n)
        correctness[:70] = 1.0  # 70% accuracy at confidence 0.7
        result = compute_ece(confidences=confidences, correctness=correctness, n_bins=10)
        assert abs(result.ece - 0.0) < _PERFECT_TOLERANCE

    def test_overconfident_yields_positive_ece(self) -> None:
        """If confidence=1.0 but correctness=0, ECE must be 1.0."""
        n = 100
        confidences = np.ones(n)
        correctness = np.zeros(n)
        result = compute_ece(confidences=confidences, correctness=correctness, n_bins=10)
        # All confidence=1.0 falls in the last bin; gap = |0 - 1| = 1.0.
        assert abs(result.ece - 1.0) < _PERFECT_TOLERANCE

    def test_returns_ece_result_with_bins(self) -> None:
        """Output is an ECEResult containing CalibrationBin objects."""
        n = 100
        rng = np.random.default_rng(0)
        confidences = rng.uniform(0.0, 1.0, n)
        correctness = (rng.random(n) < confidences).astype(np.float64)
        result = compute_ece(confidences=confidences, correctness=correctness, n_bins=10)
        assert isinstance(result, ECEResult)
        assert result.n_bins == 10
        assert result.n_samples == n
        assert len(result.bins) == 10
        assert all(isinstance(b, CalibrationBin) for b in result.bins)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="share shape"):
            compute_ece(
                confidences=np.zeros(10),
                correctness=np.zeros(5),
                n_bins=10,
            )

    def test_empty_inputs_raise(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            compute_ece(
                confidences=np.zeros(0),
                correctness=np.zeros(0),
                n_bins=10,
            )

    def test_confidence_outside_unit_interval_raises(self) -> None:
        confidences = np.array([0.5, 1.2, 0.3])
        correctness = np.array([1.0, 1.0, 0.0])
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            compute_ece(confidences=confidences, correctness=correctness, n_bins=10)


class TestComputePerGroupECE:
    """Tests for compute_per_group_ece."""

    def test_two_equally_calibrated_groups_yield_zero_gap(self) -> None:
        """If both groups have ECE=0, the gap is 0."""
        n = 100
        confidences = np.full(2 * n, 0.7)
        correctness = np.tile(np.concatenate([np.ones(70), np.zeros(30)]), 2)
        sensitive = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int64)
        result = compute_per_group_ece(
            confidences=confidences,
            correctness=correctness,
            sensitive=sensitive,
            n_bins=10,
        )
        assert abs(result.gap) < _PERFECT_TOLERANCE
        assert result.per_group_ece[0] == pytest.approx(0.0, abs=_PERFECT_TOLERANCE)
        assert result.per_group_ece[1] == pytest.approx(0.0, abs=_PERFECT_TOLERANCE)

    def test_one_overconfident_group_creates_gap(self) -> None:
        """Group A is well-calibrated, Group B is overconfident -> gap > 0."""
        n = 100
        # Group 0: confidence 0.7, accuracy 70% -> ECE 0.
        conf_0 = np.full(n, 0.7)
        corr_0 = np.concatenate([np.ones(70), np.zeros(30)])
        # Group 1: confidence 1.0, accuracy 50% -> ECE 0.5.
        conf_1 = np.ones(n)
        corr_1 = np.concatenate([np.ones(50), np.zeros(50)])
        confidences = np.concatenate([conf_0, conf_1])
        correctness = np.concatenate([corr_0, corr_1])
        sensitive = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.int64)
        result = compute_per_group_ece(
            confidences=confidences,
            correctness=correctness,
            sensitive=sensitive,
            n_bins=10,
        )
        assert result.worst_group == 1
        assert result.best_group == 0
        assert result.gap > 0.4

    def test_returns_per_group_result_object(self) -> None:
        n = 100
        rng = np.random.default_rng(0)
        confidences = rng.uniform(0.0, 1.0, n)
        correctness = (rng.random(n) < confidences).astype(np.float64)
        sensitive = rng.integers(0, 3, n)
        result = compute_per_group_ece(
            confidences=confidences,
            correctness=correctness,
            sensitive=sensitive,
            n_bins=10,
        )
        assert isinstance(result, PerGroupECEResult)
        assert set(result.per_group_ece.keys()) == {0, 1, 2}
        assert all(isinstance(r, ECEResult) for r in result.per_group_results.values())

    def test_low_confidence_group_flagged(self) -> None:
        """Groups with fewer than 50 samples are flagged."""
        # 100 samples in group 0, only 10 in group 1.
        confidences = np.concatenate([np.full(100, 0.5), np.full(10, 0.5)])
        correctness = np.concatenate([np.zeros(50), np.ones(50), np.zeros(5), np.ones(5)])
        sensitive = np.concatenate([np.zeros(100), np.ones(10)]).astype(np.int64)
        result = compute_per_group_ece(
            confidences=confidences,
            correctness=correctness,
            sensitive=sensitive,
            n_bins=10,
        )
        assert 1 in result.low_confidence_groups
        assert 0 not in result.low_confidence_groups
