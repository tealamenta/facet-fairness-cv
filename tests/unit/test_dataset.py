"""Unit tests for FairFaceDataset using an in-memory fake HF dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from facet_fairness.data.dataset import FairFaceDataset
from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_RACE_CLASSES,
)


class FakeHFDataset:
    """Minimal in-memory stand-in for ``datasets.Dataset``."""

    def __init__(self, n: int = 16, image_size: int = 32) -> None:
        rng = np.random.default_rng(0)
        self._rows: list[dict[str, Any]] = [
            {
                "image": Image.fromarray(
                    rng.integers(0, 255, size=(image_size, image_size, 3), dtype=np.uint8)
                ),
                "race": int(rng.integers(0, NUM_RACE_CLASSES)),
                "gender": int(rng.integers(0, NUM_GENDER_CLASSES)),
                "age": int(rng.integers(0, NUM_AGE_CLASSES)),
            }
            for _ in range(n)
        ]
        self.column_names = ["image", "race", "gender", "age"]

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._rows[idx]


@pytest.fixture
def fake_hf() -> FakeHFDataset:
    return FakeHFDataset(n=16, image_size=32)


class TestConstruction:
    def test_full_length(self, fake_hf: FakeHFDataset) -> None:
        ds = FairFaceDataset(fake_hf)
        assert len(ds) == 16

    def test_subset_length(self, fake_hf: FakeHFDataset) -> None:
        ds = FairFaceDataset(fake_hf, indices=[0, 2, 4])
        assert len(ds) == 3

    def test_missing_columns_raises(self) -> None:
        from typing import ClassVar

        class Bad:
            column_names: ClassVar[list[str]] = ["image", "race"]

            def __len__(self) -> int:
                return 0

            def __getitem__(self, idx: int) -> dict[str, Any]:
                return {}

        with pytest.raises(ValueError, match="missing required columns"):
            FairFaceDataset(Bad())


class TestGetItemNoTransform:
    def test_returns_expected_keys(self, fake_hf: FakeHFDataset) -> None:
        ds = FairFaceDataset(fake_hf)
        sample = ds[0]
        assert set(sample.keys()) == {"image", "race", "gender", "age", "index"}

    def test_image_dtype_and_shape(self, fake_hf: FakeHFDataset) -> None:
        ds = FairFaceDataset(fake_hf)
        sample = ds[0]
        assert sample["image"].dtype == torch.uint8
        assert sample["image"].shape == (32, 32, 3)

    def test_label_dtypes(self, fake_hf: FakeHFDataset) -> None:
        ds = FairFaceDataset(fake_hf)
        sample = ds[0]
        for key in ("race", "gender", "age", "index"):
            assert sample[key].dtype == torch.long
            assert sample[key].ndim == 0

    def test_subset_indexing_is_correct(self, fake_hf: FakeHFDataset) -> None:
        ds = FairFaceDataset(fake_hf, indices=[3, 5, 7])
        sample = ds[1]
        assert int(sample["index"]) == 5

    def test_out_of_range_raises(self, fake_hf: FakeHFDataset) -> None:
        ds = FairFaceDataset(fake_hf, indices=[0, 1])
        with pytest.raises(IndexError, match="out of range"):
            ds[5]


class TestGetItemAlbumentationsLike:
    def test_albumentations_dict_output(self, fake_hf: FakeHFDataset) -> None:
        def transform(image: np.ndarray) -> dict[str, np.ndarray]:
            return {"image": image.astype(np.float32) / 255.0}

        ds = FairFaceDataset(fake_hf, transform=transform)
        sample = ds[0]
        assert sample["image"].dtype == torch.float32
        assert sample["image"].shape == (32, 32, 3)


class TestGetItemTorchvisionLike:
    def test_torchvision_positional_output(self, fake_hf: FakeHFDataset) -> None:
        def transform(pil_image: Image.Image) -> torch.Tensor:
            arr = np.asarray(pil_image).astype(np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)

        ds = FairFaceDataset(fake_hf, transform=transform)
        sample = ds[0]
        assert sample["image"].shape == (3, 32, 32)
        assert sample["image"].dtype == torch.float32
