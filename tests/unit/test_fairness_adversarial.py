"""Unit tests for adversarial debiasing components."""

from __future__ import annotations

import pytest
import torch

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_OUTPUT_LOGITS,
    NUM_RACE_CLASSES,
)
from facet_fairness.fairness.adversarial import (
    AdversarialBaseline,
    AdversarialHead,
    AdversarialOutput,
    GradientReversal,
    build_adversarial_baseline,
)
from facet_fairness.models.heads import HeadOutput


class TestGradientReversal:
    def test_forward_is_identity(self) -> None:
        grl = GradientReversal(lambda_=1.0)
        x = torch.randn(4, 16)
        y = grl(x)
        assert torch.equal(x, y)

    def test_backward_negates_gradient(self) -> None:
        # With lambda=1.0, the gradient w.r.t. input should be exactly
        # the negation of the gradient flowing in.
        grl = GradientReversal(lambda_=1.0)
        x = torch.randn(4, 8, requires_grad=True)
        y = grl(x)
        loss = y.sum()
        loss.backward()
        assert x.grad is not None
        # d(loss)/dy = ones; with GRL, d(loss)/dx = -1 * ones.
        expected = -torch.ones_like(x)
        assert torch.allclose(x.grad, expected, atol=1e-6)

    def test_lambda_scales_backward(self) -> None:
        grl = GradientReversal(lambda_=3.5)
        x = torch.randn(2, 4, requires_grad=True)
        y = grl(x)
        y.sum().backward()
        assert x.grad is not None
        expected = -3.5 * torch.ones_like(x)
        assert torch.allclose(x.grad, expected, atol=1e-6)

    def test_lambda_zero_kills_gradient(self) -> None:
        grl = GradientReversal(lambda_=0.0)
        x = torch.randn(2, 4, requires_grad=True)
        y = grl(x)
        y.sum().backward()
        assert x.grad is not None
        assert torch.allclose(x.grad, torch.zeros_like(x), atol=1e-6)

    def test_set_lambda_updates(self) -> None:
        grl = GradientReversal(lambda_=1.0)
        grl.set_lambda(2.5)
        assert grl.lambda_ == 2.5

    def test_negative_lambda_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            GradientReversal(lambda_=-0.1)
        grl = GradientReversal(lambda_=1.0)
        with pytest.raises(ValueError, match="non-negative"):
            grl.set_lambda(-1.0)


class TestAdversarialHead:
    def test_output_shape(self) -> None:
        head = AdversarialHead(in_features=128, num_classes=NUM_RACE_CLASSES, hidden=64)
        x = torch.randn(4, 128)
        out = head(x)
        assert out.shape == (4, NUM_RACE_CLASSES)

    def test_gradients_flow(self) -> None:
        head = AdversarialHead(in_features=64, num_classes=NUM_RACE_CLASSES)
        x = torch.randn(2, 64, requires_grad=True)
        out = head(x)
        out.sum().backward()
        assert x.grad is not None


class TestAdversarialBaseline:
    @pytest.fixture
    def model(self) -> AdversarialBaseline:
        torch.manual_seed(0)
        # pretrained=False to avoid downloading ImageNet weights in tests.
        return build_adversarial_baseline(pretrained=False, lambda_adv=1.0)

    def test_returns_adversarial_output(self, model: AdversarialBaseline) -> None:
        model.eval()
        with torch.no_grad():
            x = torch.randn(2, 3, 224, 224)
            out = model(x)
        assert isinstance(out, AdversarialOutput)
        assert isinstance(out.task, HeadOutput)

    def test_output_shapes(self, model: AdversarialBaseline) -> None:
        model.eval()
        with torch.no_grad():
            x = torch.randn(3, 3, 224, 224)
            out = model(x)
        # Main task outputs.
        assert out.task.race.shape == (3, NUM_RACE_CLASSES)
        assert out.task.gender.shape == (3, NUM_GENDER_CLASSES)
        assert out.task.age.shape == (3, NUM_AGE_CLASSES)
        assert out.task.unified.shape == (3, NUM_OUTPUT_LOGITS)
        # Adversarial outputs.
        assert out.adv_logits.shape == (3, NUM_RACE_CLASSES)

    def test_gradients_flow_to_backbone(self, model: AdversarialBaseline) -> None:
        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        out = model(x)
        # Combine task and adversarial losses (same direction here for
        # gradient flow check; the GRL will invert the adv contribution
        # at the backbone level).
        loss = out.task.unified.sum() + out.adv_logits.sum()
        loss.backward()
        assert x.grad is not None

    def test_set_lambda_adv_updates_grl(self, model: AdversarialBaseline) -> None:
        model.set_lambda_adv(0.5)
        assert model.grl.lambda_ == 0.5


class TestGRLIntegrationInModel:
    def test_zero_lambda_isolates_backbone_from_adv_head(self) -> None:
        # When lambda=0, the adversarial loss does not contribute any
        # gradient back to the backbone (only to the adv head itself).
        torch.manual_seed(0)
        model = build_adversarial_baseline(pretrained=False, lambda_adv=0.0)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        adv_loss = out.adv_logits.sum()
        adv_loss.backward()

        # adv_head parameters DO receive gradients.
        adv_head_grads = [p.grad for p in model.adv_head.parameters() if p.grad is not None]
        assert len(adv_head_grads) > 0

        # Backbone (features) parameters do NOT receive gradients from
        # the adversarial branch when lambda=0 (the GRL multiplies by 0).
        for p in model.base.features.parameters():
            assert p.grad is None or torch.allclose(p.grad, torch.zeros_like(p.grad), atol=1e-6)


class TestFactory:
    def test_default_factory_returns_model(self) -> None:
        m = build_adversarial_baseline(pretrained=False)
        assert isinstance(m, AdversarialBaseline)
        assert m.grl.lambda_ == 1.0

    def test_factory_lambda_setting(self) -> None:
        m = build_adversarial_baseline(pretrained=False, lambda_adv=0.3)
        assert m.grl.lambda_ == 0.3
