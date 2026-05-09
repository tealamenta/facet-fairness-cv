"""Unit tests for classification metrics."""

from __future__ import annotations

import math

import pytest
import torch

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_RACE_CLASSES,
)
from facet_fairness.metrics.classification import (
    PerTaskMetrics,
    TaskMetrics,
    accuracy_top_k,
    compute_per_task_metrics,
    per_class_accuracy,
)


class TestAccuracyTopK:
    def test_perfect_predictions_top1(self) -> None:
        logits = torch.eye(4) * 10.0  # one-hot-like, max on diagonal
        labels = torch.arange(4)
        assert accuracy_top_k(logits, labels) == 1.0

    def test_random_predictions_unbiased(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(1000, 5)
        labels = torch.randint(0, 5, (1000,))
        acc = accuracy_top_k(logits, labels)
        assert 0.15 < acc < 0.25  # near 1/5 = 0.2

    def test_top_k_accepts_correct_in_topk(self) -> None:
        # Logits where label is always the runner-up (rank 2).
        logits = torch.tensor([[0.9, 0.8, 0.1], [0.9, 0.8, 0.1], [0.9, 0.8, 0.1]])
        labels = torch.tensor([1, 1, 1])
        assert accuracy_top_k(logits, labels, k=1) == 0.0
        assert accuracy_top_k(logits, labels, k=2) == 1.0

    def test_invalid_k_raises(self) -> None:
        logits = torch.randn(2, 5)
        labels = torch.tensor([0, 1])
        with pytest.raises(ValueError, match="k must lie"):
            accuracy_top_k(logits, labels, k=0)
        with pytest.raises(ValueError, match="k must lie"):
            accuracy_top_k(logits, labels, k=10)

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="logits"):
            accuracy_top_k(torch.randn(2, 3, 4), torch.tensor([0, 1]))
        with pytest.raises(ValueError, match="labels"):
            accuracy_top_k(torch.randn(4, 3), torch.tensor([0, 1]))


class TestPerClassAccuracy:
    def test_perfect_predictions(self) -> None:
        logits = torch.eye(3) * 10.0
        labels = torch.arange(3)
        out = per_class_accuracy(logits, labels, num_classes=3)
        assert out == {0: 1.0, 1: 1.0, 2: 1.0}

    def test_class_with_no_samples_is_nan(self) -> None:
        logits = torch.tensor([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        labels = torch.tensor([0, 0])  # only class 0 present
        out = per_class_accuracy(logits, labels, num_classes=3)
        assert out[0] == 1.0
        assert math.isnan(out[1])
        assert math.isnan(out[2])

    def test_imbalanced_predictions(self) -> None:
        # 4 samples, all class 0; predictions 75% correct on class 0.
        logits = torch.tensor([[10.0, 0.0], [10.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
        labels = torch.tensor([0, 0, 0, 0])
        out = per_class_accuracy(logits, labels, num_classes=2)
        assert out[0] == pytest.approx(0.75)
        assert math.isnan(out[1])


class TestComputePerTaskMetrics:
    def test_returns_per_task_metrics(self) -> None:
        torch.manual_seed(0)
        race = compute_per_task_metrics(
            race_logits=torch.randn(8, NUM_RACE_CLASSES),
            gender_logits=torch.randn(8, NUM_GENDER_CLASSES),
            age_logits=torch.randn(8, NUM_AGE_CLASSES),
            race_labels=torch.randint(0, NUM_RACE_CLASSES, (8,)),
            gender_labels=torch.randint(0, NUM_GENDER_CLASSES, (8,)),
            age_labels=torch.randint(0, NUM_AGE_CLASSES, (8,)),
        )
        assert isinstance(race, PerTaskMetrics)
        assert isinstance(race.race, TaskMetrics)
        assert isinstance(race.gender, TaskMetrics)
        assert isinstance(race.age, TaskMetrics)

    def test_accuracies_in_unit_interval(self) -> None:
        torch.manual_seed(1)
        m = compute_per_task_metrics(
            race_logits=torch.randn(16, NUM_RACE_CLASSES),
            gender_logits=torch.randn(16, NUM_GENDER_CLASSES),
            age_logits=torch.randn(16, NUM_AGE_CLASSES),
            race_labels=torch.randint(0, NUM_RACE_CLASSES, (16,)),
            gender_labels=torch.randint(0, NUM_GENDER_CLASSES, (16,)),
            age_labels=torch.randint(0, NUM_AGE_CLASSES, (16,)),
        )
        for acc in (m.race.accuracy, m.gender.accuracy, m.age.accuracy):
            assert 0.0 <= acc <= 1.0


class TestToFlatDict:
    def test_includes_accuracies_and_recalls(self) -> None:
        torch.manual_seed(0)
        m = compute_per_task_metrics(
            race_logits=torch.randn(8, NUM_RACE_CLASSES),
            gender_logits=torch.randn(8, NUM_GENDER_CLASSES),
            age_logits=torch.randn(8, NUM_AGE_CLASSES),
            race_labels=torch.randint(0, NUM_RACE_CLASSES, (8,)),
            gender_labels=torch.randint(0, NUM_GENDER_CLASSES, (8,)),
            age_labels=torch.randint(0, NUM_AGE_CLASSES, (8,)),
        )
        flat = m.to_flat_dict()
        assert "race/accuracy" in flat
        assert "gender/accuracy" in flat
        assert "age/accuracy" in flat
        # Should also contain at least one recall key per task
        race_recalls = [k for k in flat if k.startswith("race/recall/")]
        assert len(race_recalls) == NUM_RACE_CLASSES
