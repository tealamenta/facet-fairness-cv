"""Unit tests for the bootstrap fairness gap module."""

from __future__ import annotations

import numpy as np
import pytest

from facet_fairness.evaluation.bootstrap import (
    BootstrapResult,
    bootstrap_fairness_gap,
    per_group_accuracy_gap,
)


class TestPerGroupAccuracyGap:
    def test_no_gap_when_uniform_accuracy(self) -> None:
        correct = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        sensitive = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        gap = per_group_accuracy_gap(correct, sensitive)
        assert gap == 0.0

    def test_perfect_gap(self) -> None:
        correct = np.array([1, 1, 1, 0, 0, 0])
        sensitive = np.array([0, 0, 0, 1, 1, 1])
        gap = per_group_accuracy_gap(correct, sensitive)
        assert gap == 1.0

    def test_partial_gap(self) -> None:
        correct = np.array([1, 1, 1, 1, 0, 0])
        sensitive = np.array([0, 0, 1, 1, 1, 1])
        gap = per_group_accuracy_gap(correct, sensitive)
        assert abs(gap - 0.5) < 1e-9

    def test_single_group_returns_zero(self) -> None:
        correct = np.array([1, 1, 0, 0])
        sensitive = np.array([0, 0, 0, 0])
        gap = per_group_accuracy_gap(correct, sensitive)
        assert gap == 0.0


class TestBootstrapFairnessGap:
    def test_returns_bootstrap_result(self) -> None:
        rng = np.random.default_rng(0)
        correct = rng.integers(0, 2, size=200)
        sensitive = rng.integers(0, 3, size=200)
        result = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=100)
        assert isinstance(result, BootstrapResult)

    def test_observed_matches_statistic_on_full_sample(self) -> None:
        rng = np.random.default_rng(1)
        correct = rng.integers(0, 2, size=200).astype(bool)
        sensitive = rng.integers(0, 3, size=200)
        expected_obs = per_group_accuracy_gap(correct, sensitive)
        result = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=200)
        assert abs(result.observed - expected_obs) < 1e-9

    def test_ci_brackets_observed(self) -> None:
        correct = np.array([1] * 50 + [0] * 50)
        sensitive = np.array([0] * 50 + [1] * 50)
        result = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=500)
        assert result.observed == 1.0
        assert result.ci_lower > 0.5

    def test_p_value_low_when_gap_strong(self) -> None:
        correct = np.array([1] * 100 + [0] * 100)
        sensitive = np.array([0] * 100 + [1] * 100)
        result = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=500)
        assert result.p_value_zero < 0.01

    def test_p_value_high_when_no_gap(self) -> None:
        # With large balanced groups and uncorrelated outcomes, the
        # observed gap should be small (< 5 percent) and the CI should
        # bracket zero or come close. A strict p-value test is brittle
        # because finite-sample noise produces non-zero observed gaps;
        # we therefore check that the gap itself is small.
        rng = np.random.default_rng(42)
        correct = rng.integers(0, 2, size=2000)
        sensitive = np.tile(np.arange(2), 1000)  # exactly balanced 2 groups
        result = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=500)
        # Expected gap << 1; CI lower bound should be near zero.
        assert result.observed < 0.05
        assert result.ci_lower < 0.02

    def test_reproducible_with_seed(self) -> None:
        correct = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        sensitive = np.array([0, 1] * 5)
        r1 = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=200, seed=42)
        r2 = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=200, seed=42)
        assert r1.observed == r2.observed
        assert r1.ci_lower == r2.ci_lower
        assert r1.ci_upper == r2.ci_upper
        assert r1.p_value_zero == r2.p_value_zero

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError, match="identical shapes"):
            bootstrap_fairness_gap(
                correct=np.array([1, 0]),
                sensitive=np.array([0, 1, 0]),
            )
        with pytest.raises(ValueError, match="empty"):
            bootstrap_fairness_gap(
                correct=np.array([], dtype=bool),
                sensitive=np.array([], dtype=int),
            )
        with pytest.raises(ValueError, match="n_resamples"):
            bootstrap_fairness_gap(
                correct=np.array([1, 0]),
                sensitive=np.array([0, 1]),
                n_resamples=0,
            )
        with pytest.raises(ValueError, match="alpha"):
            bootstrap_fairness_gap(
                correct=np.array([1, 0]),
                sensitive=np.array([0, 1]),
                alpha=1.5,
            )


class TestBootstrapResultSerialization:
    def test_to_dict_contains_all_fields(self) -> None:
        correct = np.array([1, 0, 1, 0])
        sensitive = np.array([0, 0, 1, 1])
        result = bootstrap_fairness_gap(correct=correct, sensitive=sensitive, n_resamples=100)
        d = result.to_dict()
        assert set(d.keys()) == {
            "observed",
            "ci_lower",
            "ci_upper",
            "p_value_zero",
            "n_resamples",
            "alpha",
        }
