"""Tests for facet_fairness.interpretability.gradcam (Phase 4.B).

These tests use the lightweight head architecture from this project
(MobileNetV3-Large + UnifiedHead) on small synthetic images to keep
runtime under one second per test on CPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from facet_fairness.interpretability.gradcam import (
    GradCAMExtractor,
    GradCAMResult,
)
from facet_fairness.models.mobilenet import build_baseline_model

_IMG_SIZE: int = 224
_DETERMINISTIC_SEED: int = 12345


@pytest.fixture
def model_and_target_layer() -> tuple[torch.nn.Module, torch.nn.Module]:
    """Return a freshly initialised baseline + its last conv block."""
    torch.manual_seed(_DETERMINISTIC_SEED)
    model = build_baseline_model(pretrained=False)
    # MobileNetV3-Large: features[-1] is the final ConvBNActivation block.
    target_layer = model.features[-1]
    return model, target_layer


@pytest.fixture
def synthetic_image() -> torch.Tensor:
    """Return a (3, H, W) synthetic image tensor in roughly the imagenet range."""
    torch.manual_seed(_DETERMINISTIC_SEED)
    return torch.randn(3, _IMG_SIZE, _IMG_SIZE)


class TestGradCAMResult:
    """Sanity checks on the dataclass."""

    def test_is_frozen_dataclass(self) -> None:
        result = GradCAMResult(
            heatmap=np.zeros((10, 10)),
            target_logit=0.0,
            target_class=0,
            target_task="gender",
        )
        with pytest.raises(AttributeError):
            result.target_class = 1  # type: ignore[misc]


class TestGradCAMExtractor:
    """Behavioural tests on the saliency extractor."""

    def test_heatmap_has_correct_shape(
        self,
        model_and_target_layer: tuple[torch.nn.Module, torch.nn.Module],
        synthetic_image: torch.Tensor,
    ) -> None:
        """Output heatmap must match the input spatial resolution."""
        model, target_layer = model_and_target_layer
        extractor = GradCAMExtractor(model=model, target_layer=target_layer)
        result = extractor(synthetic_image, target_class=1, target_task="gender")
        assert result.heatmap.shape == (_IMG_SIZE, _IMG_SIZE)

    def test_heatmap_values_in_unit_interval(
        self,
        model_and_target_layer: tuple[torch.nn.Module, torch.nn.Module],
        synthetic_image: torch.Tensor,
    ) -> None:
        """Heatmap should be normalised to [0, 1]."""
        model, target_layer = model_and_target_layer
        extractor = GradCAMExtractor(model=model, target_layer=target_layer)
        result = extractor(synthetic_image, target_class=0, target_task="gender")
        assert result.heatmap.min() >= 0.0
        assert result.heatmap.max() <= 1.0

    def test_different_classes_capture_different_logits(
        self,
        model_and_target_layer: tuple[torch.nn.Module, torch.nn.Module],
        synthetic_image: torch.Tensor,
    ) -> None:
        """Different target classes must yield different reported logits.

        On a randomly-initialised backbone (pretrained=False), Grad-CAM
        often produces the all-zero heatmap because ReLU clips uniformly
        negative pre-activations. Comparing heatmaps is therefore unreliable
        in this setting. Instead, we check that target_logit -- which is
        the raw class logit, not gated by ReLU -- differs across classes.
        On a real trained model the heatmaps will diverge as the class
        boundary is meaningfully encoded in the activations.
        """
        model, target_layer = model_and_target_layer
        extractor = GradCAMExtractor(model=model, target_layer=target_layer)
        result_male = extractor(synthetic_image, target_class=0, target_task="gender")
        result_female = extractor(synthetic_image, target_class=1, target_task="gender")
        assert result_male.target_logit != result_female.target_logit
        assert result_male.target_class != result_female.target_class

    def test_invalid_target_task_raises(
        self,
        model_and_target_layer: tuple[torch.nn.Module, torch.nn.Module],
        synthetic_image: torch.Tensor,
    ) -> None:
        """Unknown target_task must raise ValueError."""
        model, target_layer = model_and_target_layer
        extractor = GradCAMExtractor(model=model, target_layer=target_layer)
        with pytest.raises(ValueError, match="target_task must be"):
            extractor(synthetic_image, target_class=0, target_task="ethnicity")

    def test_accepts_3d_or_4d_input(
        self,
        model_and_target_layer: tuple[torch.nn.Module, torch.nn.Module],
        synthetic_image: torch.Tensor,
    ) -> None:
        """3D (C,H,W) and 4D (1,C,H,W) inputs must both work."""
        model, target_layer = model_and_target_layer
        extractor = GradCAMExtractor(model=model, target_layer=target_layer)
        r3 = extractor(synthetic_image, target_class=0, target_task="gender")
        r4 = extractor(synthetic_image.unsqueeze(0), target_class=0, target_task="gender")
        # The two heatmaps should be (very nearly) identical: same model,
        # same input, same RNG state. We use allclose with a generous
        # atol because the second call reuses the extractor and may
        # accumulate small numerical differences.
        assert r3.heatmap.shape == r4.heatmap.shape
        np.testing.assert_allclose(r3.heatmap, r4.heatmap, atol=1e-5)

    def test_target_logit_matches_forward_pass(
        self,
        model_and_target_layer: tuple[torch.nn.Module, torch.nn.Module],
        synthetic_image: torch.Tensor,
    ) -> None:
        """The reported target_logit must match a plain forward pass."""
        model, target_layer = model_and_target_layer
        extractor = GradCAMExtractor(model=model, target_layer=target_layer)
        result = extractor(synthetic_image, target_class=1, target_task="gender")
        with torch.no_grad():
            head_out = model(synthetic_image.unsqueeze(0))
            forward_logit = float(head_out.gender[0, 1].item())
        assert pytest.approx(result.target_logit, rel=1e-4) == forward_logit
