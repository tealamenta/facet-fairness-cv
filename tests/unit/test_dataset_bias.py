"""Unit tests for dataset-level bias metrics."""

from __future__ import annotations

import math

import pytest

from facet_fairness.metrics.dataset_bias import (
    DatasetBiasReport,
    GroupRepresentation,
    IntersectionalReport,
    build_dataset_bias_report,
    gini_coefficient,
    group_representation,
    intersectional_report,
)


class TestGroupRepresentation:
    def test_balanced_dataset(self) -> None:
        labels = [0, 1, 2] * 100
        rep = group_representation(labels, attribute="race")
        assert rep.total == 300
        for ratio in rep.ratios.values():
            assert math.isclose(ratio, 1 / 3, abs_tol=1e-9)
        assert rep.representation_gap == 0.0

    def test_imbalanced_dataset(self) -> None:
        labels = [0] * 80 + [1] * 15 + [2] * 5
        rep = group_representation(labels, attribute="race")
        assert rep.counts == {0: 80, 1: 15, 2: 5}
        assert math.isclose(rep.max_ratio, 0.80)
        assert math.isclose(rep.min_ratio, 0.05)
        assert math.isclose(rep.representation_gap, 0.75)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            group_representation([], attribute="race")


class TestGiniCoefficient:
    def test_perfect_parity(self) -> None:
        assert gini_coefficient([10, 10, 10, 10]) == pytest.approx(0.0, abs=1e-9)

    def test_all_zero(self) -> None:
        assert gini_coefficient([0, 0, 0]) == 0.0

    def test_single_group(self) -> None:
        assert gini_coefficient([100]) == 0.0

    def test_total_concentration(self) -> None:
        # All weight in one group, four groups total.
        # Theoretical max for k groups is (k-1)/k.
        result = gini_coefficient([100, 0, 0, 0])
        assert result == pytest.approx(0.75, abs=1e-9)

    def test_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            gini_coefficient([10, -1, 5])


class TestIntersectionalReport:
    def test_two_attribute_report(self) -> None:
        # 2 attributes, cardinalities (3, 2) -> 6 theoretical cells.
        labels = {
            "race": [0, 0, 1, 1, 2, 2],
            "gender": [0, 1, 0, 1, 0, 1],
        }
        cards = {"race": 3, "gender": 2}
        rep = intersectional_report(labels, cards)
        assert rep.n_cells_observed == 6
        assert rep.n_cells_total == 6
        assert rep.coverage == 1.0
        assert rep.min_cell_count == 1
        assert rep.max_cell_count == 1
        assert rep.disparity_ratio == 1.0

    def test_imbalanced_cells(self) -> None:
        labels = {
            "race": [0, 0, 0, 0, 1, 1],
            "gender": [0, 0, 0, 1, 0, 1],
        }
        cards = {"race": 2, "gender": 2}
        rep = intersectional_report(labels, cards)
        # Cells: (0,0)=3, (0,1)=1, (1,0)=1, (1,1)=1
        assert rep.n_cells_observed == 4
        assert rep.n_cells_total == 4
        assert rep.coverage == 1.0
        assert rep.min_cell_count == 1
        assert rep.max_cell_count == 3
        assert rep.disparity_ratio == 3.0

    def test_partial_coverage(self) -> None:
        # Cardinalities say 3*3=9 cells, but only 2 cells observed.
        labels = {
            "race": [0, 0, 1, 1],
            "gender": [0, 1, 0, 1],
        }
        cards = {"race": 3, "gender": 3}
        rep = intersectional_report(labels, cards)
        assert rep.n_cells_total == 9
        assert rep.n_cells_observed == 4
        assert rep.coverage == pytest.approx(4 / 9)

    def test_inconsistent_lengths_raises(self) -> None:
        labels = {"race": [0, 1], "gender": [0]}
        cards = {"race": 2, "gender": 2}
        with pytest.raises(ValueError, match="same length"):
            intersectional_report(labels, cards)

    def test_inconsistent_keys_raises(self) -> None:
        labels = {"race": [0, 1], "gender": [0, 1]}
        cards = {"race": 2}
        with pytest.raises(ValueError, match="differ"):
            intersectional_report(labels, cards)


class TestBuildDatasetBiasReport:
    def test_complete_report(self) -> None:
        labels = {
            "race": [0, 0, 0, 1, 1, 2],
            "gender": [0, 1, 0, 1, 0, 1],
        }
        cards = {"race": 3, "gender": 2}
        report = build_dataset_bias_report(labels, cards)
        assert isinstance(report, DatasetBiasReport)
        assert report.n_samples == 6
        assert "race" in report.per_attribute
        assert "gender" in report.per_attribute
        assert isinstance(report.per_attribute["race"], GroupRepresentation)
        assert isinstance(report.intersectional, IntersectionalReport)
        assert "race" in report.gini_per_attribute
        assert 0.0 <= report.gini_per_attribute["race"] <= 1.0

    def test_serialization_round_trip(self) -> None:
        labels = {
            "race": [0, 0, 1, 1, 2, 2],
            "gender": [0, 1, 0, 1, 0, 1],
        }
        cards = {"race": 3, "gender": 2}
        report = build_dataset_bias_report(labels, cards)
        payload = report.to_dict()
        # Sanity checks on the JSON-serializable shape.
        assert payload["n_samples"] == 6
        assert "per_attribute" in payload
        assert "intersectional" in payload
        assert payload["intersectional"]["n_cells_observed"] == 6

    def test_single_attribute_no_intersection(self) -> None:
        labels = {"race": [0, 1, 2, 0, 1]}
        cards = {"race": 3}
        report = build_dataset_bias_report(labels, cards)
        assert report.intersectional is None
