"""Unit tests for fairness metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from facet_fairness.metrics.fairness import (
    GroupRates,
    compute_fairness_report,
    worst_case_subgroup_ratio,
)


class TestPerfectFairness:
    def test_zero_gaps_when_predictions_equal_labels(self) -> None:
        # Both groups perfectly classified -> all gaps must be 0.
        predictions = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        sensitive = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        assert report.demographic_parity_gap == 0.0
        assert report.equalized_odds_gap == 0.0
        assert report.equal_opportunity_gap == 0.0


class TestDemographicParity:
    def test_dp_gap_when_only_pred_rates_differ(self) -> None:
        # Group 0: predicts 1 every time. Group 1: predicts 0 every time.
        # Labels are arbitrary -- DP only looks at predictions.
        predictions = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        sensitive = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        # Group 0 PPR = 1.0, Group 1 PPR = 0.0 -> gap = 1.0.
        assert math.isclose(report.demographic_parity_gap, 1.0, abs_tol=1e-9)

    def test_dp_zero_when_pred_rates_match(self) -> None:
        predictions = np.array([1, 0, 1, 0, 1, 0, 1, 0])
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        sensitive = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        # Both groups predict positive 50% of the time.
        assert math.isclose(report.demographic_parity_gap, 0.0, abs_tol=1e-9)


class TestEqualizedOdds:
    def test_equalized_odds_gap_from_tpr_difference(self) -> None:
        # Group 0: TPR=1.0 (4/4 positives correctly predicted).
        # Group 1: TPR=0.5 (2/4 positives correctly predicted).
        # FPR identical at 0.0 -> EO gap is the TPR gap.
        predictions = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0])
        labels = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1])
        sensitive = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        # Group 0: TPR = 4/4 = 1.0, FPR = 0/2 = 0.0
        # Group 1: TPR = 2/4 = 0.5, FPR = 0/2 = 0.0
        # TPR gap = 0.5; FPR gap = 0.0; EO = max = 0.5.
        assert math.isclose(report.equalized_odds_gap, 0.5, abs_tol=1e-9)
        assert math.isclose(report.equal_opportunity_gap, 0.5, abs_tol=1e-9)


class TestEqualOpportunity:
    def test_equal_opportunity_only_uses_tpr(self) -> None:
        # FPR differs across groups but TPR is identical -> EO gap = 0.
        predictions = np.array([1, 1, 1, 0, 1, 1, 0, 0])
        labels = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        sensitive = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        # Group 0: TPR=2/2=1.0, FPR=1/2=0.5
        # Group 1: TPR=2/2=1.0, FPR=0/2=0.0
        # TPR gap = 0 (equal opportunity holds), FPR gap = 0.5.
        # EO_full = max(0, 0.5) = 0.5; EO (opportunity only) = 0.
        assert math.isclose(report.equal_opportunity_gap, 0.0, abs_tol=1e-9)
        assert math.isclose(report.equalized_odds_gap, 0.5, abs_tol=1e-9)


class TestPerGroupRates:
    def test_per_group_count_matches_unique_sensitive(self) -> None:
        rng = np.random.default_rng(0)
        predictions = rng.integers(0, 2, size=300)
        labels = rng.integers(0, 2, size=300)
        sensitive = rng.integers(0, 4, size=300)
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        assert len(report.per_group) == 4
        for g in report.per_group:
            assert isinstance(g, GroupRates)

    def test_low_confidence_flag_below_50(self) -> None:
        # Build a sensitive vector with one tiny group (n=10).
        predictions = np.zeros(60, dtype=int)
        labels = np.zeros(60, dtype=int)
        sensitive = np.concatenate([np.zeros(50, dtype=int), np.ones(10, dtype=int)])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        # Group 0: n=50 -> NOT flagged (threshold is < 50, exclusive).
        # Group 1: n=10 -> flagged.
        flags = {g.group: g.is_low_confidence for g in report.per_group}
        assert flags[0] is False
        assert flags[1] is True
        assert report.n_low_confidence_groups == 1


class TestEdgeCases:
    def test_single_group_yields_zero_gaps(self) -> None:
        predictions = np.array([1, 0, 1, 0])
        labels = np.array([1, 1, 0, 0])
        sensitive = np.array([0, 0, 0, 0])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        assert report.demographic_parity_gap == 0.0
        assert report.equalized_odds_gap == 0.0
        assert report.equal_opportunity_gap == 0.0

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="identical shapes"):
            compute_fairness_report(
                predictions=np.array([0, 1]),
                labels=np.array([0, 1, 1]),
                sensitive=np.array([0, 1]),
            )

    def test_empty_arrays_raise(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            compute_fairness_report(
                predictions=np.array([], dtype=int),
                labels=np.array([], dtype=int),
                sensitive=np.array([], dtype=int),
            )

    def test_target_label_zero(self) -> None:
        # Treat label 0 as the positive class.
        predictions = np.array([0, 0, 1, 1])
        labels = np.array([0, 0, 1, 1])
        sensitive = np.array([0, 0, 1, 1])
        report = compute_fairness_report(
            predictions=predictions,
            labels=labels,
            sensitive=sensitive,
            target_label=0,
        )
        assert report.target_label == 0
        # Group 0: PPR(label=0) = 2/2 = 1.0
        # Group 1: PPR(label=0) = 0/2 = 0.0
        assert math.isclose(report.demographic_parity_gap, 1.0, abs_tol=1e-9)


class TestSerialization:
    def test_to_dict_round_trip(self) -> None:
        predictions = np.array([1, 0, 1, 0])
        labels = np.array([1, 1, 0, 0])
        sensitive = np.array([0, 0, 1, 1])
        report = compute_fairness_report(
            predictions=predictions, labels=labels, sensitive=sensitive
        )
        d = report.to_dict()
        assert "per_group" in d
        assert "demographic_parity_gap" in d
        assert "equalized_odds_gap" in d
        assert "equal_opportunity_gap" in d
        assert "target_label" in d
        assert "n_low_confidence_groups" in d
        assert isinstance(d["per_group"], list)
        assert all(isinstance(g, dict) for g in d["per_group"])


class TestWorstCaseSubgroupRatio:
    """Tests for worst_case_subgroup_ratio (Phase 6.A)."""

    def test_perfect_equality_returns_ratio_one(self) -> None:
        """When every cell has 100% accuracy, ratio must be 1.0."""
        n = 280  # 14 cells x 20 samples
        race = np.repeat(np.arange(7), 40)
        gender = np.tile(np.repeat(np.arange(2), 20), 7)
        labels = np.zeros(n, dtype=np.int64)
        predictions = np.zeros(n, dtype=np.int64)
        result = worst_case_subgroup_ratio(
            predictions=predictions, labels=labels, race=race, gender=gender
        )
        assert result.ratio == 1.0
        assert result.min_accuracy == 1.0
        assert result.max_accuracy == 1.0

    def test_one_bad_cell_yields_low_ratio(self) -> None:
        """If one cell has 0% accuracy and others 100%, ratio = 0.0."""
        n = 280
        race = np.repeat(np.arange(7), 40)
        gender = np.tile(np.repeat(np.arange(2), 20), 7)
        labels = np.zeros(n, dtype=np.int64)
        predictions = np.zeros(n, dtype=np.int64)
        # Make cell (race=0, gender=0) entirely wrong.
        bad_mask = (race == 0) & (gender == 0)
        predictions[bad_mask] = 1  # wrong on every sample of that cell
        result = worst_case_subgroup_ratio(
            predictions=predictions, labels=labels, race=race, gender=gender
        )
        assert result.ratio == 0.0
        assert result.worst_cell == (0, 0)
        assert result.min_accuracy == 0.0

    def test_mismatched_shapes_raises(self) -> None:
        """Mismatched input shapes must raise ValueError."""
        with pytest.raises(ValueError, match="same shape"):
            worst_case_subgroup_ratio(
                predictions=np.zeros(10, dtype=np.int64),
                labels=np.zeros(10, dtype=np.int64),
                race=np.zeros(5, dtype=np.int64),
                gender=np.zeros(10, dtype=np.int64),
            )

    def test_empty_inputs_raise(self) -> None:
        """Empty input arrays must raise ValueError."""
        empty = np.zeros(0, dtype=np.int64)
        with pytest.raises(ValueError, match="empty"):
            worst_case_subgroup_ratio(predictions=empty, labels=empty, race=empty, gender=empty)

    def test_low_confidence_cells_flagged(self) -> None:
        """Cells with fewer than 30 samples must be flagged."""
        # 5 samples in cell (6, 1) only.
        race = np.full(5, 6, dtype=np.int64)
        gender = np.full(5, 1, dtype=np.int64)
        labels = np.zeros(5, dtype=np.int64)
        predictions = np.zeros(5, dtype=np.int64)
        result = worst_case_subgroup_ratio(
            predictions=predictions, labels=labels, race=race, gender=gender
        )
        assert (6, 1) in result.low_confidence_cells
