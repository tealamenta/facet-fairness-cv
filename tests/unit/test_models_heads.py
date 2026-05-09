"""Unit tests for the UnifiedHead module."""

from __future__ import annotations

import pytest
import torch

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_OUTPUT_LOGITS,
    NUM_RACE_CLASSES,
)
from facet_fairness.models.heads import (
    HeadOutput,
    UnifiedHead,
    num_classes_per_task,
)


class TestUnifiedHeadConstruction:
    def test_default_construction(self) -> None:
        head = UnifiedHead(in_features=960)
        assert head.in_features == 960
        assert head.out_features == NUM_OUTPUT_LOGITS

    def test_invalid_in_features_raises(self) -> None:
        with pytest.raises(ValueError, match="in_features"):
            UnifiedHead(in_features=0)

    def test_invalid_dropout_raises(self) -> None:
        with pytest.raises(ValueError, match="dropout"):
            UnifiedHead(in_features=960, dropout=1.0)
        with pytest.raises(ValueError, match="dropout"):
            UnifiedHead(in_features=960, dropout=-0.1)


class TestUnifiedHeadForward:
    def test_output_shapes(self) -> None:
        head = UnifiedHead(in_features=960)
        x = torch.randn(4, 960)
        out = head(x)
        assert out.race.shape == (4, NUM_RACE_CLASSES)
        assert out.gender.shape == (4, NUM_GENDER_CLASSES)
        assert out.age.shape == (4, NUM_AGE_CLASSES)
        assert out.unified.shape == (4, NUM_OUTPUT_LOGITS)

    def test_unified_is_concatenation_of_heads(self) -> None:
        head = UnifiedHead(in_features=960, dropout=0.0)
        head.eval()
        x = torch.randn(2, 960)
        out = head(x)
        rebuilt = torch.cat([out.race, out.gender, out.age], dim=-1)
        assert torch.allclose(rebuilt, out.unified, atol=1e-7)

    def test_features_dim_mismatch_raises(self) -> None:
        head = UnifiedHead(in_features=960)
        x = torch.randn(4, 512)  # wrong feature dim
        with pytest.raises(ValueError, match="last dim"):
            head(x)

    def test_gradients_flow(self) -> None:
        head = UnifiedHead(in_features=64, dropout=0.0)
        x = torch.randn(2, 64, requires_grad=True)
        out = head(x)
        loss = out.race.sum() + out.gender.sum() + out.age.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert head.linear.weight.grad is not None


class TestHeadOutput:
    def test_from_unified_correct_shape(self) -> None:
        logits = torch.randn(3, NUM_OUTPUT_LOGITS)
        out = HeadOutput.from_unified(logits)
        assert out.race.shape == (3, NUM_RACE_CLASSES)
        assert out.gender.shape == (3, NUM_GENDER_CLASSES)
        assert out.age.shape == (3, NUM_AGE_CLASSES)

    def test_from_unified_wrong_dim_raises(self) -> None:
        logits = torch.randn(3, 17)
        with pytest.raises(ValueError, match="last dim 18"):
            HeadOutput.from_unified(logits)


class TestNumClassesPerTask:
    def test_returns_three_tasks(self) -> None:
        d = num_classes_per_task()
        assert set(d.keys()) == {"race", "gender", "age"}
        assert d["race"] == NUM_RACE_CLASSES
        assert d["gender"] == NUM_GENDER_CLASSES
        assert d["age"] == NUM_AGE_CLASSES
