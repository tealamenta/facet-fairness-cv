"""Unit tests for the FairFace transform builders."""

from __future__ import annotations

import numpy as np
import torch

from facet_fairness.data.transforms import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_train_transform,
    build_val_transform,
)


def _fake_image(h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)


class TestBuildValTransform:
    def test_output_shape_default_size(self) -> None:
        t = build_val_transform()
        out = t(image=_fake_image())["image"]
        assert isinstance(out, torch.Tensor)
        assert out.shape == (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
        assert out.dtype == torch.float32

    def test_output_shape_custom_size(self) -> None:
        t = build_val_transform(image_size=96)
        out = t(image=_fake_image(h=200, w=200))["image"]
        assert out.shape == (3, 96, 96)

    def test_is_deterministic(self) -> None:
        t = build_val_transform()
        img = _fake_image()
        a = t(image=img)["image"]
        b = t(image=img)["image"]
        assert torch.equal(a, b)

    def test_normalization_constants_default(self) -> None:
        t = build_val_transform()
        grey = np.full((100, 100, 3), 128, dtype=np.uint8)
        out = t(image=grey)["image"]
        for c, mean in enumerate(IMAGENET_MEAN):
            channel_value = out[c].mean().item()
            expected = (128.0 / 255.0 - mean) / IMAGENET_STD[c]
            assert abs(channel_value - expected) < 1e-3


class TestBuildTrainTransform:
    def test_output_shape_default(self) -> None:
        t = build_train_transform()
        out = t(image=_fake_image())["image"]
        assert out.shape == (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
        assert out.dtype == torch.float32

    def test_horizontal_flip_can_be_disabled(self) -> None:
        t = build_train_transform(
            horizontal_flip_prob=0.0,
            color_jitter_brightness=0.0,
            color_jitter_contrast=0.0,
            color_jitter_saturation=0.0,
            rotation_degrees=0.0,
        )
        v = build_val_transform()
        img = _fake_image()
        a = t(image=img)["image"]
        b = v(image=img)["image"]
        assert torch.allclose(a, b, atol=1e-6)

    def test_is_stochastic_with_default_settings(self) -> None:
        t = build_train_transform(horizontal_flip_prob=1.0, rotation_degrees=0.0)
        img = _fake_image()
        same_count = 0
        for _ in range(5):
            a = t(image=img)["image"]
            b = t(image=img)["image"]
            if torch.equal(a, b):
                same_count += 1
        assert same_count < 5
