"""Unit tests for FairFaceDataModule using an in-memory fake HF DatasetDict."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from facet_fairness.data.datamodule import FairFaceDataModule
from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_RACE_CLASSES,
)


class _FakePoolDataset:
    """Minimal stand-in for a HF Dataset split."""

    def __init__(self, n: int = 700) -> None:
        rng = np.random.default_rng(0)
        self._rows: list[dict[str, Any]] = []
        for _ in range(n):
            self._rows.append(
                {
                    "image": Image.fromarray(
                        rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
                    ),
                    "race": int(rng.integers(0, NUM_RACE_CLASSES)),
                    "gender": int(rng.integers(0, NUM_GENDER_CLASSES)),
                    "age": int(rng.integers(0, NUM_AGE_CLASSES)),
                }
            )
        self.column_names = ["image", "race", "gender", "age"]

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._rows[idx]


class _FakeDatasetDict(dict[str, _FakePoolDataset]):
    """Behaves like a HuggingFace ``DatasetDict``."""


@pytest.fixture
def fake_dataset_dict() -> _FakeDatasetDict:
    return _FakeDatasetDict({"train": _FakePoolDataset(n=700)})


@pytest.fixture
def datamodule(tmp_path: Path) -> FairFaceDataModule:
    return FairFaceDataModule(
        cache_dir=tmp_path / "cache",
        splits_dir=tmp_path / "splits",
        subsample_size=None,
        batch_size=8,
        num_workers=0,
        persistent_workers=False,
        image_size=32,
    )


def _patch_load_dataset(fake_dataset_dict: _FakeDatasetDict):
    return patch("facet_fairness.data.datamodule.load_dataset", return_value=fake_dataset_dict)


class TestSetup:
    def test_setup_populates_three_datasets(
        self, datamodule: FairFaceDataModule, fake_dataset_dict: _FakeDatasetDict
    ) -> None:
        with _patch_load_dataset(fake_dataset_dict):
            datamodule.setup()
        s = datamodule.splits
        assert s.total == 700
        assert sum(s.sizes) == 700

    def test_setup_is_idempotent(
        self, datamodule: FairFaceDataModule, fake_dataset_dict: _FakeDatasetDict
    ) -> None:
        with _patch_load_dataset(fake_dataset_dict):
            datamodule.setup()
            first = datamodule.splits
            datamodule.setup()
            second = datamodule.splits
        assert first == second


class TestDataLoaders:
    def test_train_loader_yields_batches(
        self, datamodule: FairFaceDataModule, fake_dataset_dict: _FakeDatasetDict
    ) -> None:
        with _patch_load_dataset(fake_dataset_dict):
            datamodule.setup()
        loader = datamodule.train_dataloader()
        batch = next(iter(loader))
        assert isinstance(batch, dict)
        assert set(batch.keys()) == {"image", "race", "gender", "age", "index"}
        assert batch["image"].shape == (8, 3, 32, 32)
        assert batch["image"].dtype == torch.float32
        assert batch["race"].dtype == torch.long

    def test_val_loader_is_deterministic(
        self, datamodule: FairFaceDataModule, fake_dataset_dict: _FakeDatasetDict
    ) -> None:
        with _patch_load_dataset(fake_dataset_dict):
            datamodule.setup()
        a = next(iter(datamodule.val_dataloader()))
        b = next(iter(datamodule.val_dataloader()))
        assert torch.equal(a["image"], b["image"])

    def test_dataloader_before_setup_raises(self, datamodule: FairFaceDataModule) -> None:
        with pytest.raises(RuntimeError, match="setup"):
            datamodule.train_dataloader()


class TestSubsampling:
    def test_subsample_only_shrinks_train(
        self, fake_dataset_dict: _FakeDatasetDict, tmp_path: Path
    ) -> None:
        # Pool has 700 samples; with 80/10/10 split, val and test get ~70 each.
        # We then subsample train to 140 -> total ~ 140 + 70 + 70 = 280.
        dm = FairFaceDataModule(
            cache_dir=tmp_path / "cache",
            splits_dir=tmp_path / "splits",
            subsample_size=140,
            batch_size=8,
            num_workers=0,
            persistent_workers=False,
            image_size=32,
        )
        with _patch_load_dataset(fake_dataset_dict):
            dm.setup()

        # Train must be capped near subsample_size, val and test stay full.
        n_train, n_val, n_test = dm.splits.sizes
        assert n_train <= 140 + 7  # tolerance for per-group rounding
        assert n_train >= 7 * 15  # at least 15 per race
        assert n_val >= 60  # ~ 10 percent of 700
        assert n_test >= 60

    def test_subsample_larger_than_train_uses_full_train(
        self, fake_dataset_dict: _FakeDatasetDict, tmp_path: Path
    ) -> None:
        dm = FairFaceDataModule(
            cache_dir=tmp_path / "cache",
            splits_dir=tmp_path / "splits",
            subsample_size=100_000,
            batch_size=8,
            num_workers=0,
            persistent_workers=False,
            image_size=32,
        )
        with _patch_load_dataset(fake_dataset_dict):
            dm.setup()
        # Total must equal full pool (no subsampling occurred).
        assert dm.splits.total == 700

    def test_val_and_test_are_invariant_to_subsample_size(
        self, fake_dataset_dict: _FakeDatasetDict, tmp_path: Path
    ) -> None:
        # Splits cache is keyed on the full-pool labels, so val/test indices
        # are bit-for-bit identical regardless of subsample_size.
        dm_a = FairFaceDataModule(
            cache_dir=tmp_path / "cache_a",
            splits_dir=tmp_path / "splits",
            subsample_size=140,
            batch_size=8,
            num_workers=0,
            persistent_workers=False,
            image_size=32,
        )
        dm_b = FairFaceDataModule(
            cache_dir=tmp_path / "cache_b",
            splits_dir=tmp_path / "splits",
            subsample_size=None,
            batch_size=8,
            num_workers=0,
            persistent_workers=False,
            image_size=32,
        )
        with _patch_load_dataset(fake_dataset_dict):
            dm_a.setup()
        with _patch_load_dataset(fake_dataset_dict):
            dm_b.setup()
        assert dm_a.splits.val == dm_b.splits.val
        assert dm_a.splits.test == dm_b.splits.test
