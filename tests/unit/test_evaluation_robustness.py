"""Tests for facet_fairness.evaluation.robustness (Phase 5.B)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from facet_fairness.evaluation.robustness import (
    PERTURBATION_NAMES,
    PerturbationSpec,
    apply_perturbation,
    build_perturbation_catalogue,
)

_IMG_SIZE: int = 224
_DETERMINISTIC_SEED: int = 12345


@pytest.fixture
def synthetic_image() -> np.ndarray[Any, Any]:
    """Return a (H, W, 3) uint8 image of mid-grey with structured noise."""
    rng = np.random.default_rng(_DETERMINISTIC_SEED)
    base = np.full((_IMG_SIZE, _IMG_SIZE, 3), 128, dtype=np.uint8)
    noise = rng.integers(low=-30, high=30, size=base.shape, dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


class TestCatalogueStructure:
    """Sanity checks on the perturbation catalogue."""

    def test_catalogue_has_five_entries(self) -> None:
        """The catalogue must have exactly five canonical perturbations."""
        catalogue = build_perturbation_catalogue()
        expected_count = 5
        assert len(catalogue) == expected_count

    def test_catalogue_keys_match_canonical_names(self) -> None:
        """Catalogue keys must match the PERTURBATION_NAMES tuple."""
        catalogue = build_perturbation_catalogue()
        assert set(catalogue.keys()) == set(PERTURBATION_NAMES)

    def test_each_entry_is_a_perturbationspec(self) -> None:
        """Each value must be a PerturbationSpec with non-empty description."""
        catalogue = build_perturbation_catalogue()
        for name, spec in catalogue.items():
            assert isinstance(spec, PerturbationSpec)
            assert spec.name == name
            assert len(spec.description) > 0


class TestApplyPerturbation:
    """Behavioural tests on apply_perturbation."""

    def test_output_shape_preserved(
        self,
        synthetic_image: np.ndarray[Any, Any],
    ) -> None:
        """Output must have the same (H, W, 3) shape as input."""
        catalogue = build_perturbation_catalogue()
        for spec in catalogue.values():
            out = apply_perturbation(synthetic_image, spec)
            assert out.shape == synthetic_image.shape

    def test_output_dtype_is_uint8(
        self,
        synthetic_image: np.ndarray[Any, Any],
    ) -> None:
        """All perturbations preserve uint8 dtype."""
        catalogue = build_perturbation_catalogue()
        for spec in catalogue.values():
            out = apply_perturbation(synthetic_image, spec)
            assert out.dtype == np.uint8

    def test_brightness_actually_darkens(
        self,
        synthetic_image: np.ndarray[Any, Any],
    ) -> None:
        """Low-brightness perturbation must reduce mean pixel value."""
        catalogue = build_perturbation_catalogue()
        spec = catalogue["low_brightness"]
        out = apply_perturbation(synthetic_image, spec)
        assert float(out.mean()) < float(synthetic_image.mean())

    def test_horizontal_flip_is_mirror(
        self,
        synthetic_image: np.ndarray[Any, Any],
    ) -> None:
        """Horizontal flip must equal np.fliplr of input."""
        catalogue = build_perturbation_catalogue()
        spec = catalogue["horizontal_flip"]
        out = apply_perturbation(synthetic_image, spec)
        np.testing.assert_array_equal(out, np.fliplr(synthetic_image))

    def test_perturbation_modifies_image(
        self,
        synthetic_image: np.ndarray[Any, Any],
    ) -> None:
        """Every non-flip perturbation must modify pixel values."""
        catalogue = build_perturbation_catalogue()
        for name, spec in catalogue.items():
            if name == "horizontal_flip":
                # Flip is a permutation of pixels; values themselves
                # are unchanged. Skip the equality check for it.
                continue
            out = apply_perturbation(synthetic_image, spec)
            if np.array_equal(out, synthetic_image):
                msg = f"perturbation {name} did not modify the image"
                raise AssertionError(msg)
