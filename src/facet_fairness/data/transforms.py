"""Image transforms for the FairFace pipeline.

This module centralizes the construction of training, validation, and
robustness-evaluation transforms. All transforms are built with
``albumentations`` and produce ``torch.Tensor`` outputs in CHW format,
ready to be consumed by a CNN backbone.

The split between training and validation transforms is intentional and
strict: only the training transform contains stochastic augmentations.
The validation/test transform must remain fully deterministic so that
fairness measurements are not contaminated by augmentation noise.

References:
    Buslaev, A. et al. (2020). Albumentations: Fast and Flexible Image
    Augmentations. Information, 11(2), 125.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import albumentations as A
from albumentations.pytorch import ToTensorV2

if TYPE_CHECKING:
    from collections.abc import Sequence


IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE: Final[int] = 224


def build_train_transform(
    *,
    image_size: int = DEFAULT_IMAGE_SIZE,
    horizontal_flip_prob: float = 0.5,
    color_jitter_brightness: float = 0.2,
    color_jitter_contrast: float = 0.2,
    color_jitter_saturation: float = 0.2,
    rotation_degrees: float = 10.0,
    normalize_mean: Sequence[float] = IMAGENET_MEAN,
    normalize_std: Sequence[float] = IMAGENET_STD,
) -> A.Compose:
    """Build the stochastic training transform.

    Args:
        image_size: Target side length in pixels (square output).
        horizontal_flip_prob: Probability of applying a horizontal flip.
        color_jitter_brightness: Maximum brightness perturbation in ``[0, 1]``.
        color_jitter_contrast: Maximum contrast perturbation in ``[0, 1]``.
        color_jitter_saturation: Maximum saturation perturbation in ``[0, 1]``.
        rotation_degrees: Maximum absolute rotation angle in degrees.
        normalize_mean: Per-channel normalization means (RGB).
        normalize_std: Per-channel normalization stds (RGB).

    Returns:
        An Albumentations ``Compose`` callable accepting ``image=np.ndarray``
        and returning ``{"image": torch.Tensor}``.
    """
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.HorizontalFlip(p=horizontal_flip_prob),
            A.ColorJitter(
                brightness=color_jitter_brightness,
                contrast=color_jitter_contrast,
                saturation=color_jitter_saturation,
                hue=0.0,
                p=0.5,
            ),
            A.Affine(rotate=(-rotation_degrees, rotation_degrees), p=0.5),
            A.Normalize(mean=tuple(normalize_mean), std=tuple(normalize_std)),
            ToTensorV2(),
        ]
    )


def build_val_transform(
    *,
    image_size: int = DEFAULT_IMAGE_SIZE,
    normalize_mean: Sequence[float] = IMAGENET_MEAN,
    normalize_std: Sequence[float] = IMAGENET_STD,
) -> A.Compose:
    """Build the deterministic validation/test transform.

    Args:
        image_size: Target side length in pixels (square output).
        normalize_mean: Per-channel normalization means (RGB).
        normalize_std: Per-channel normalization stds (RGB).

    Returns:
        An Albumentations ``Compose`` callable; deterministic for a fixed
        input image.
    """
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=tuple(normalize_mean), std=tuple(normalize_std)),
            ToTensorV2(),
        ]
    )
