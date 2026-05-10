"""Standard image perturbations for robustness analysis (Phase 5.A).

Defines a fixed catalogue of five Albumentations transforms used to
probe model robustness to common image corruptions: brightness shift,
Gaussian blur, JPEG compression, Gaussian noise, and horizontal flip.
Each transform is deterministic given a seed (Albumentations exposes
the seed via ``A.Compose(seed=...)``), so robustness evaluations are
reproducible.

The catalogue is opinionated rather than exhaustive: these are the
five perturbations consistently used in the fairness-under-corruption
literature (Hendrycks-Dietterich 2019 for general benchmarks; Joo and
Karkkainen 2020 for face-specific studies). They cover sensor /
acquisition variability (brightness, noise), compression artefacts
(JPEG), focus issues (blur), and orientation (flip).
"""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 -- runtime annotation
from dataclasses import dataclass
from typing import Any, cast

import albumentations as A
import numpy as np  # noqa: TC002 -- runtime annotation

# Canonical names of the perturbations supported by this module. The
# ordering is the one used in robustness figures and tables.
PERTURBATION_NAMES: tuple[str, ...] = (
    "low_brightness",
    "gaussian_blur",
    "jpeg_compression",
    "gaussian_noise",
    "horizontal_flip",
)

# Magnitudes chosen to be visible but not pathological. They are
# documented here so reviewers can reproduce the analysis exactly.
_BRIGHTNESS_DELTA: float = -0.30  # 30% darker.
_BLUR_SIGMA_LIMIT: tuple[float, float] = (2.0, 2.0)  # Fixed sigma=2.
_BLUR_KERNEL: tuple[int, int] = (5, 5)  # 5x5 kernel matches sigma=2.
_JPEG_QUALITY_LO: int = 30
_JPEG_QUALITY_HI: int = 30
_NOISE_VAR_LIMIT: tuple[float, float] = (0.0025, 0.0025)  # sigma~0.05 on [0,1].

# Probability of applying each perturbation (kept at 1.0 so every
# image actually receives the corruption; the goal is to measure
# accuracy under the perturbation, not a stochastic average).
_ALWAYS_APPLY: float = 1.0


@dataclass(frozen=True, slots=True)
class PerturbationSpec:
    """One named perturbation plus its Albumentations transform.

    Attributes:
        name: Canonical perturbation name (matches PERTURBATION_NAMES).
        transform: Albumentations transform that mutates a (H, W, 3)
            uint8 image.
        description: One-line human-readable description for figures
            and reports.
    """

    name: str
    transform: A.BasicTransform
    description: str


def build_perturbation_catalogue() -> Mapping[str, PerturbationSpec]:
    """Return the canonical mapping of name -> PerturbationSpec.

    Each transform is parameterised so that the perturbation is
    applied deterministically with a fixed magnitude when called.
    """
    return {
        "low_brightness": PerturbationSpec(
            name="low_brightness",
            transform=A.RandomBrightnessContrast(
                brightness_limit=(_BRIGHTNESS_DELTA, _BRIGHTNESS_DELTA),
                contrast_limit=0.0,
                p=_ALWAYS_APPLY,
            ),
            description=f"Brightness {_BRIGHTNESS_DELTA:+.0%}",
        ),
        "gaussian_blur": PerturbationSpec(
            name="gaussian_blur",
            transform=A.GaussianBlur(
                blur_limit=_BLUR_KERNEL,
                sigma_limit=_BLUR_SIGMA_LIMIT,
                p=_ALWAYS_APPLY,
            ),
            description=(f"Gaussian blur sigma in {_BLUR_SIGMA_LIMIT}, kernel {_BLUR_KERNEL}"),
        ),
        "jpeg_compression": PerturbationSpec(
            name="jpeg_compression",
            transform=A.ImageCompression(
                quality_range=(_JPEG_QUALITY_LO, _JPEG_QUALITY_HI),
                p=_ALWAYS_APPLY,
            ),
            description=(f"JPEG compression quality {_JPEG_QUALITY_LO}-{_JPEG_QUALITY_HI}"),
        ),
        "gaussian_noise": PerturbationSpec(
            name="gaussian_noise",
            transform=A.GaussNoise(
                var_limit=_NOISE_VAR_LIMIT,
                mean=0.0,
                p=_ALWAYS_APPLY,
            ),
            description=(f"Gaussian noise variance in {_NOISE_VAR_LIMIT}"),
        ),
        "horizontal_flip": PerturbationSpec(
            name="horizontal_flip",
            transform=A.HorizontalFlip(p=_ALWAYS_APPLY),
            description="Horizontal flip",
        ),
    }


def apply_perturbation(
    image: np.ndarray[Any, Any],
    spec: PerturbationSpec,
) -> np.ndarray[Any, Any]:
    """Apply a perturbation to a single image.

    Args:
        image: ``(H, W, 3)`` uint8 image.
        spec: The perturbation to apply.

    Returns:
        The perturbed image, same shape and dtype as ``image``.
    """
    result = spec.transform(image=image)["image"]
    return cast("np.ndarray[Any, Any]", result)
