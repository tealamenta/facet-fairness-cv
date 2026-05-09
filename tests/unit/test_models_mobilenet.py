"""Unit tests for the MobileNetV3-Large + UnifiedHead baseline."""

from __future__ import annotations

import pytest
import torch

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_OUTPUT_LOGITS,
    NUM_RACE_CLASSES,
)
from facet_fairness.models.heads import HeadOutput
from facet_fairness.models.mobilenet import (
    MOBILENET_V3_LARGE_HEAD_FEATURES,
    MobileNetV3FairFace,
    build_baseline_model,
)


@pytest.fixture
def model() -> MobileNetV3FairFace:
    """Build a non-pretrained model (avoids ImageNet weights download)."""
    return build_baseline_model(pretrained=False, freeze_backbone=False)


class TestConstruction:
    def test_default_factory(self, model: MobileNetV3FairFace) -> None:
        assert isinstance(model, MobileNetV3FairFace)
        assert model.head.in_features == MOBILENET_V3_LARGE_HEAD_FEATURES
        assert model.head.out_features == NUM_OUTPUT_LOGITS

    def test_freeze_backbone_only_head_trainable(self) -> None:
        m = build_baseline_model(pretrained=False, freeze_backbone=True)
        head_params = sum(p.numel() for p in m.head.parameters() if p.requires_grad)
        total_trainable = m.num_trainable_parameters()
        assert head_params == total_trainable
        assert m.num_total_parameters() > total_trainable

    def test_unfrozen_all_trainable(self, model: MobileNetV3FairFace) -> None:
        assert model.num_trainable_parameters() == model.num_total_parameters()


class TestForward:
    def test_output_is_head_output(self, model: MobileNetV3FairFace) -> None:
        model.eval()
        with torch.no_grad():
            x = torch.randn(2, 3, 224, 224)
            out = model(x)
        assert isinstance(out, HeadOutput)

    def test_output_shapes(self, model: MobileNetV3FairFace) -> None:
        model.eval()
        with torch.no_grad():
            x = torch.randn(4, 3, 224, 224)
            out = model(x)
        assert out.race.shape == (4, NUM_RACE_CLASSES)
        assert out.gender.shape == (4, NUM_GENDER_CLASSES)
        assert out.age.shape == (4, NUM_AGE_CLASSES)
        assert out.unified.shape == (4, NUM_OUTPUT_LOGITS)

    def test_gradients_flow_end_to_end(self, model: MobileNetV3FairFace) -> None:
        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        out = model(x)
        loss = out.race.sum() + out.gender.sum() + out.age.sum()
        loss.backward()
        assert x.grad is not None
        # At least one head parameter must have a grad.
        assert any(p.grad is not None for p in model.head.parameters())

    def test_frozen_backbone_no_backbone_grads(self) -> None:
        m = build_baseline_model(pretrained=False, freeze_backbone=True)
        x = torch.randn(2, 3, 224, 224)
        out = m(x)
        loss = out.unified.sum()
        loss.backward()
        # Backbone params: requires_grad=False so .grad is None for all.
        for module in (m.features, m.avgpool, m.classifier_pre):
            for p in module.parameters():
                assert p.grad is None
        # Head params do receive gradients.
        assert any(p.grad is not None for p in m.head.parameters())


class TestParameterCounts:
    def test_total_count_is_positive(self, model: MobileNetV3FairFace) -> None:
        assert model.num_total_parameters() > 1_000_000  # MobileNetV3-L is ~5M

    def test_trainable_strictly_less_when_frozen(self) -> None:
        m_frozen = build_baseline_model(pretrained=False, freeze_backbone=True)
        m_full = build_baseline_model(pretrained=False, freeze_backbone=False)
        assert m_frozen.num_trainable_parameters() < m_full.num_trainable_parameters()
