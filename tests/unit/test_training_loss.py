"""Unit tests for the MultiTaskLoss module."""

from __future__ import annotations

import math

import pytest
import torch

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_RACE_CLASSES,
)
from facet_fairness.training.loss import (
    LossOutput,
    MultiTaskLoss,
    TaskClassWeights,
)


def _fake_batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    """Build a synthetic batch of logits and labels."""
    torch.manual_seed(0)
    return {
        "race_logits": torch.randn(batch_size, NUM_RACE_CLASSES),
        "gender_logits": torch.randn(batch_size, NUM_GENDER_CLASSES),
        "age_logits": torch.randn(batch_size, NUM_AGE_CLASSES),
        "race_labels": torch.randint(0, NUM_RACE_CLASSES, (batch_size,)),
        "gender_labels": torch.randint(0, NUM_GENDER_CLASSES, (batch_size,)),
        "age_labels": torch.randint(0, NUM_AGE_CLASSES, (batch_size,)),
    }


class TestConstruction:
    def test_default_construction(self) -> None:
        loss = MultiTaskLoss()
        assert loss.race_weight == 1.0
        assert loss.gender_weight == 1.0
        assert loss.age_weight == 1.0

    def test_custom_weights(self) -> None:
        loss = MultiTaskLoss(race_weight=2.0, gender_weight=0.5, age_weight=1.5)
        assert loss.race_weight == 2.0
        assert loss.gender_weight == 0.5
        assert loss.age_weight == 1.5

    def test_negative_weight_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            MultiTaskLoss(race_weight=-1.0)

    def test_invalid_label_smoothing_raises(self) -> None:
        with pytest.raises(ValueError, match="label_smoothing"):
            MultiTaskLoss(label_smoothing=1.0)


class TestForward:
    def test_returns_loss_output(self) -> None:
        loss = MultiTaskLoss()
        out = loss(**_fake_batch())
        assert isinstance(out, LossOutput)

    def test_total_equals_weighted_sum_default(self) -> None:
        loss = MultiTaskLoss()
        out = loss(**_fake_batch())
        expected = out.race + out.gender + out.age
        assert torch.allclose(out.total, expected, atol=1e-7)

    def test_total_equals_weighted_sum_custom(self) -> None:
        loss = MultiTaskLoss(race_weight=2.0, gender_weight=0.5, age_weight=3.0)
        out = loss(**_fake_batch())
        expected = 2.0 * out.race + 0.5 * out.gender + 3.0 * out.age
        assert torch.allclose(out.total, expected, atol=1e-7)

    def test_zero_weight_drops_task(self) -> None:
        # Setting a task weight to 0 must remove its contribution to total.
        loss = MultiTaskLoss(race_weight=0.0)
        out = loss(**_fake_batch())
        expected = out.gender + out.age
        assert torch.allclose(out.total, expected, atol=1e-7)

    def test_gradients_flow_to_logits(self) -> None:
        loss = MultiTaskLoss()
        batch = _fake_batch()
        for k in ("race_logits", "gender_logits", "age_logits"):
            batch[k] = batch[k].clone().requires_grad_(True)
        out = loss(**batch)
        out.total.backward()
        for k in ("race_logits", "gender_logits", "age_logits"):
            assert batch[k].grad is not None
            assert batch[k].grad.shape == batch[k].shape

    def test_class_weights_change_loss(self) -> None:
        # Force at least one race label to be class 0 so that the upweighted
        # class actually contributes to the cross-entropy.
        batch = _fake_batch()
        batch["race_labels"] = torch.tensor([0, 1, 2, 3])
        plain = MultiTaskLoss()(**batch)
        # Strongly penalize class 0 of race.
        cw = TaskClassWeights(race=torch.tensor([5.0] + [1.0] * (NUM_RACE_CLASSES - 1)))
        weighted = MultiTaskLoss(class_weights=cw)(**batch)
        assert not torch.allclose(plain.race, weighted.race)


class TestDetachToDict:
    def test_returns_python_floats(self) -> None:
        out = MultiTaskLoss()(**_fake_batch())
        d = out.detach_to_dict()
        assert set(d.keys()) == {"total", "race", "gender", "age"}
        for v in d.values():
            assert isinstance(v, float)
            assert math.isfinite(v)


class TestSampleWeights:
    def test_uniform_weights_match_unweighted(self) -> None:
        loss_fn = MultiTaskLoss()
        batch = _fake_batch(batch_size=8)
        unweighted = loss_fn(**batch)
        weights = torch.ones(8)
        weighted = loss_fn(**batch, sample_weights=weights)
        assert torch.allclose(unweighted.race, weighted.race, atol=1e-6)
        assert torch.allclose(unweighted.gender, weighted.gender, atol=1e-6)
        assert torch.allclose(unweighted.age, weighted.age, atol=1e-6)
        assert torch.allclose(unweighted.total, weighted.total, atol=1e-6)

    def test_nonuniform_weights_change_loss(self) -> None:
        loss_fn = MultiTaskLoss()
        batch = _fake_batch(batch_size=8)
        unweighted = loss_fn(**batch)
        weights = torch.tensor([2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5])
        weighted = loss_fn(**batch, sample_weights=weights)
        assert not torch.allclose(unweighted.total, weighted.total)

    def test_zero_weights_still_finite(self) -> None:
        loss_fn = MultiTaskLoss()
        batch = _fake_batch(batch_size=4)
        weights = torch.tensor([0.0, 1.0, 0.0, 1.0])
        out = loss_fn(**batch, sample_weights=weights)
        assert torch.isfinite(out.total)
