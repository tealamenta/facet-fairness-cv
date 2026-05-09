"""Unit tests for extended metrics with confidence intervals."""

from __future__ import annotations

import math

import pytest
import torch

from facet_fairness.evaluation.metrics_extended import (
    ExtendedTaskMetrics,
    accuracy_with_ci,
    compute_extended_metrics,
    wilson_interval,
)


class TestWilsonInterval:
    def test_perfect_predictions(self) -> None:
        ci = wilson_interval(successes=100, n=100)
        assert ci.point == 1.0
        assert 0.95 < ci.lower < 1.0
        assert ci.upper == 1.0

    def test_zero_successes(self) -> None:
        ci = wilson_interval(successes=0, n=100)
        assert ci.point == 0.0
        # Wilson formula can yield tiny float dust (~1e-18) instead of 0.0
        assert ci.lower < 1e-10
        assert 0.0 < ci.upper < 0.05

    def test_balanced_proportion_50pct(self) -> None:
        ci = wilson_interval(successes=50, n=100)
        assert ci.point == 0.5
        # 95% Wilson CI for p=0.5, n=100 is approximately [0.404, 0.596].
        assert 0.39 < ci.lower < 0.42
        assert 0.58 < ci.upper < 0.61

    def test_small_sample_wide_interval(self) -> None:
        ci_small = wilson_interval(successes=15, n=20)  # 75% on 20 samples
        ci_large = wilson_interval(successes=750, n=1000)  # 75% on 1000 samples
        # Smaller n should yield a wider interval at the same proportion.
        assert (ci_small.upper - ci_small.lower) > (ci_large.upper - ci_large.lower)

    def test_invalid_n_raises(self) -> None:
        with pytest.raises(ValueError, match="n must be positive"):
            wilson_interval(successes=0, n=0)

    def test_successes_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="successes must lie"):
            wilson_interval(successes=101, n=100)
        with pytest.raises(ValueError, match="successes must lie"):
            wilson_interval(successes=-1, n=100)


class TestAccuracyWithCI:
    def test_perfect_predictions(self) -> None:
        preds = torch.tensor([0, 1, 2, 3])
        labels = torch.tensor([0, 1, 2, 3])
        ci = accuracy_with_ci(preds, labels)
        assert ci.point == 1.0
        assert ci.n_samples == 4

    def test_random_predictions(self) -> None:
        torch.manual_seed(0)
        preds = torch.randint(0, 5, (1000,))
        labels = torch.randint(0, 5, (1000,))
        ci = accuracy_with_ci(preds, labels)
        # Accuracy should be near 1/5 with a valid 95% CI bracketing it.
        assert ci.lower < 0.2 < ci.upper
        assert ci.method == "wilson"

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="identical shapes"):
            accuracy_with_ci(torch.tensor([0, 1, 2]), torch.tensor([0, 1]))

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            accuracy_with_ci(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))


class TestComputeExtendedMetrics:
    def test_perfect_predictions_no_probs(self) -> None:
        preds = torch.tensor([0, 1, 2, 3])
        labels = torch.tensor([0, 1, 2, 3])
        m = compute_extended_metrics(predictions=preds, labels=labels)
        assert isinstance(m, ExtendedTaskMetrics)
        assert m.accuracy.point == 1.0
        assert m.precision_macro == 1.0
        assert m.recall_macro == 1.0
        assert m.f1_macro == 1.0
        assert m.auc_ovr is None  # no probabilities provided

    def test_with_probabilities_returns_auc(self) -> None:
        torch.manual_seed(0)
        n_samples, n_classes = 200, 3
        labels = torch.randint(0, n_classes, (n_samples,))
        probs = torch.softmax(torch.randn(n_samples, n_classes), dim=1)
        preds = probs.argmax(dim=1)
        m = compute_extended_metrics(predictions=preds, labels=labels, probabilities=probs)
        assert m.auc_ovr is not None
        assert 0.0 <= m.auc_ovr <= 1.0

    def test_to_dict_serialization(self) -> None:
        preds = torch.tensor([0, 1, 0, 1])
        labels = torch.tensor([0, 1, 1, 1])
        m = compute_extended_metrics(predictions=preds, labels=labels)
        d = m.to_dict()
        assert "accuracy" in d
        assert "precision_macro" in d
        assert "recall_macro" in d
        assert "f1_macro" in d
        assert d["auc_ovr"] is None
        # accuracy is itself a CI dict
        acc = d["accuracy"]
        assert isinstance(acc, dict)
        assert "point" in acc
        assert "lower" in acc
        assert "upper" in acc


class TestConfidenceIntervalToDict:
    def test_round_trip_preserves_values(self) -> None:
        ci = wilson_interval(successes=42, n=100)
        d = ci.to_dict()
        assert math.isclose(float(d["point"]), 0.42)
        assert d["n_samples"] == 100
        assert d["method"] == "wilson"
