"""End-to-end data module for FairFace.

This module assembles every previously-defined component (HuggingFace
cache, deterministic stratified splits, FairFaceDataset, transforms) into
a single class that downstream training and evaluation code can use as a
sole entry point.

Design notes:
    The class is *not* a subclass of ``pytorch_lightning.LightningDataModule``
    in order to keep dependencies minimal; it nevertheless exposes the same
    three-stage lifecycle (``prepare_data`` -> ``setup`` -> ``*_dataloader``)
    so that a Lightning wrapper can be added later without breaking the API.

References:
    Karkkainen, K., and Joo, J. (2021). FairFace: Face Attribute Dataset
    for Balanced Race, Gender, and Age for Bias Measurement and Mitigation.
    WACV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from datasets import load_dataset
from loguru import logger
from torch.utils.data import DataLoader

from facet_fairness.data.dataset import FairFaceDataset
from facet_fairness.data.splits import DataSplits, get_or_build_splits, verify_stratification
from facet_fairness.data.transforms import (
    DEFAULT_IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_train_transform,
    build_val_transform,
)
from facet_fairness.utils.seeds import seed_worker

if TYPE_CHECKING:
    from collections.abc import Sequence

    from datasets import DatasetDict

    from facet_fairness.data.schema import FairFaceSample


DEFAULT_HF_REPO_ID: Final[str] = "HuggingFaceM4/FairFace"
DEFAULT_HF_CONFIG_NAME: Final[str] = "0.25"
DEFAULT_HF_REVISION: Final[str] = "54d573cdb8b5af490ba8da9da2799628f6e5c496"


@dataclass
class FairFaceDataModule:
    """End-to-end orchestrator for FairFace data.

    Attributes:
        hf_repo_id: HuggingFace dataset identifier.
        hf_config_name: Padding variant ("0.25" or "1.25").
        hf_revision: Pinned commit SHA for reproducibility.
        cache_dir: Local directory where HuggingFace caches the dataset.
        splits_dir: Directory where computed split files are persisted.
        subsample_size: If set, draw a stratified subsample of this size
            before splitting (Stage 1 protocol). ``None`` uses the full
            dataset (Stage 2 protocol).
        subsample_stratify_by: Attribute used to stratify the subsample.
        split_ratios: Train/val/test target ratios.
        split_stratify_by: Attribute used to stratify the splits.
        seed: Master seed used for subsampling and split construction.
        image_size: Side length passed to the transforms.
        normalize_mean / normalize_std: ImageNet normalization stats.
        batch_size, num_workers, pin_memory, persistent_workers, drop_last:
            DataLoader hyperparameters.
        augment_train: If ``True``, the training loader uses the stochastic
            transform; the val/test loaders always use the deterministic
            transform.
    """

    hf_repo_id: str = DEFAULT_HF_REPO_ID
    hf_config_name: str = DEFAULT_HF_CONFIG_NAME
    hf_revision: str = DEFAULT_HF_REVISION
    cache_dir: Path = field(default_factory=lambda: Path("data/raw/fairface/hf_cache_0_25"))
    splits_dir: Path = field(default_factory=lambda: Path("data/processed/splits"))

    subsample_size: int | None = 10_000
    subsample_stratify_by: str = "race"

    split_ratios: tuple[float, float, float] = (0.80, 0.10, 0.10)
    split_stratify_by: str = "race"
    seed: int = 42

    image_size: int = DEFAULT_IMAGE_SIZE
    normalize_mean: Sequence[float] = field(default_factory=lambda: list(IMAGENET_MEAN))
    normalize_std: Sequence[float] = field(default_factory=lambda: list(IMAGENET_STD))

    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = False
    persistent_workers: bool = True
    drop_last: bool = False
    augment_train: bool = True

    # Internal state, populated by ``setup``.
    _train_dataset: FairFaceDataset | None = field(default=None, init=False, repr=False)
    _val_dataset: FairFaceDataset | None = field(default=None, init=False, repr=False)
    _test_dataset: FairFaceDataset | None = field(default=None, init=False, repr=False)
    _splits: DataSplits | None = field(default=None, init=False, repr=False)
    _hf_split_used: str = field(default="train", init=False, repr=False)

    # ---------------------------------------------------------------- API
    def prepare_data(self) -> None:
        """Ensure the HuggingFace cache is present.

        This method is a thin wrapper that invokes ``datasets.load_dataset``
        with ``download_mode='reuse_dataset_if_exists'`` so that no network
        traffic occurs when the cache is already populated.
        """
        logger.info("Preparing FairFace cache: {} (revision {})", self.hf_repo_id, self.hf_revision)
        load_dataset(
            self.hf_repo_id,
            name=self.hf_config_name,
            revision=self.hf_revision,
            cache_dir=str(self.cache_dir),
            download_mode="reuse_dataset_if_exists",
        )

    def setup(self) -> None:
        """Load the dataset, compute splits, and build per-split datasets.

        Protocol:
            1. Stratified train/val/test splits are computed on the *full*
               pool (e.g. all 86,744 FairFace train samples). Validation
               and test partitions therefore retain the canonical
               distribution and never shrink across stages.
            2. If ``subsample_size`` is set (Stage 1 protocol), only the
               *training* partition is stratifiedly subsampled. Validation
               and test partitions are left untouched. This guarantees
               that fairness gaps measured at Stage 1 are statistically
               comparable to Stage 2 (full dataset) gaps.

        Idempotent: a second call does nothing if datasets are already built.
        """
        if self._splits is not None:
            return

        logger.info("Loading FairFace from {} ...", self.cache_dir)
        ds_dict: DatasetDict = load_dataset(
            self.hf_repo_id,
            name=self.hf_config_name,
            revision=self.hf_revision,
            cache_dir=str(self.cache_dir),
            download_mode="reuse_dataset_if_exists",
        )

        pool_split = "train" if "train" in ds_dict else next(iter(ds_dict))
        self._hf_split_used = pool_split
        hf_pool = ds_dict[pool_split]
        logger.info("Using HF split '{}' as pool ({:,} samples)", pool_split, len(hf_pool))

        # ---- 1. Canonical stratified splits on the FULL pool ----
        full_labels = [int(hf_pool[i][self.split_stratify_by]) for i in range(len(hf_pool))]
        full_splits = get_or_build_splits(
            labels=full_labels,
            base_dir=self.splits_dir,
            ratios=self.split_ratios,
            seed=self.seed,
            stratify_by=self.split_stratify_by,
        )
        verify_stratification(full_splits, full_labels)
        logger.info(
            "Canonical splits (full pool): train={:,}, val={:,}, test={:,}",
            *full_splits.sizes,
        )

        # ---- 2. Optional Stage 1 stratified subsample of TRAIN only ----
        train_abs = self._maybe_subsample_train(train_indices=full_splits.train, hf_pool=hf_pool)
        val_abs = full_splits.val
        test_abs = full_splits.test

        if len(train_abs) != len(full_splits.train):
            logger.info(
                "Stage 1 protocol: train subsampled to {:,} (val={:,} and test={:,} kept full).",
                len(train_abs),
                len(val_abs),
                len(test_abs),
            )

        self._splits = DataSplits(
            train=sorted(train_abs),
            val=sorted(val_abs),
            test=sorted(test_abs),
            seed=full_splits.seed,
            stratify_by=full_splits.stratify_by,
            ratios=full_splits.ratios,
        )

        # ---- Build per-split datasets with appropriate transforms ----
        train_transform = (
            build_train_transform(
                image_size=self.image_size,
                normalize_mean=self.normalize_mean,
                normalize_std=self.normalize_std,
            )
            if self.augment_train
            else build_val_transform(
                image_size=self.image_size,
                normalize_mean=self.normalize_mean,
                normalize_std=self.normalize_std,
            )
        )
        val_transform = build_val_transform(
            image_size=self.image_size,
            normalize_mean=self.normalize_mean,
            normalize_std=self.normalize_std,
        )

        self._train_dataset = FairFaceDataset(hf_pool, indices=train_abs, transform=train_transform)
        self._val_dataset = FairFaceDataset(hf_pool, indices=val_abs, transform=val_transform)
        self._test_dataset = FairFaceDataset(hf_pool, indices=test_abs, transform=val_transform)

    def train_dataloader(self) -> DataLoader[FairFaceSample]:
        """Return the training DataLoader (shuffled, augmented)."""
        self._require_setup()
        assert self._train_dataset is not None, "train dataset must be built by setup()"
        return self._make_loader(self._train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader[FairFaceSample]:
        """Return the validation DataLoader (deterministic, no augmentation)."""
        self._require_setup()
        assert self._val_dataset is not None, "val dataset must be built by setup()"
        return self._make_loader(self._val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader[FairFaceSample]:
        """Return the test DataLoader (deterministic, no augmentation)."""
        self._require_setup()
        assert self._test_dataset is not None, "test dataset must be built by setup()"
        return self._make_loader(self._test_dataset, shuffle=False)

    @property
    def splits(self) -> DataSplits:
        """Return the underlying :class:`DataSplits` (after :meth:`setup`)."""
        self._require_setup()
        assert self._splits is not None, "splits must be built by setup()"
        return self._splits

    @property
    def train_dataset(self) -> FairFaceDataset:
        """Return the training :class:`FairFaceDataset` (after :meth:`setup`).

        Used by fairness scripts that need to inspect or relabel the
        training subset (e.g. for Kamiran-Calders reweighting in
        Phase 3.E.2).
        """
        self._require_setup()
        assert self._train_dataset is not None, "train_dataset must be built by setup()"
        return self._train_dataset

    @property
    def test_dataset(self) -> FairFaceDataset:
        """Return the test :class:`FairFaceDataset` (after :meth:`setup`).

        Used by Phase 4.C interpretability scripts that need to sample
        and visualise individual test images. Mirrors the train_dataset
        property added for Phase 3.E.
        """
        self._require_setup()
        assert self._test_dataset is not None, "test_dataset must be built by setup()"
        return self._test_dataset

    @property
    def n_total_samples(self) -> int:
        """Return the size of the underlying full HuggingFace pool.

        This counts every sample in the HuggingFace split that was
        loaded by :meth:`setup`, regardless of whether it ended up in
        train / val / test or was subsampled out. Used by fairness
        scripts to allocate per-index weight tensors.
        """
        self._require_setup()
        assert self._train_dataset is not None, "setup() must populate the datasets first"
        return len(self._train_dataset.hf_dataset)

    # ---------------------------------------------------------- Internals
    def _maybe_subsample_train(self, *, train_indices: list[int], hf_pool: object) -> list[int]:
        """Return either all train indices or a stratified subsample of them.

        Args:
            train_indices: Canonical train indices into ``hf_pool``.
            hf_pool: The HuggingFace dataset split serving as the pool.

        Returns:
            A sorted list of absolute pool indices forming the training set.
        """
        n_train = len(train_indices)
        if self.subsample_size is None or self.subsample_size >= n_train:
            logger.info("Using full canonical training set ({:,} samples)", n_train)
            return list(train_indices)

        rng = np.random.default_rng(self.seed)
        labels = np.asarray(
            [
                int(hf_pool[idx][self.subsample_stratify_by])  # type: ignore[index]
                for idx in train_indices
            ],
            dtype=np.int64,
        )
        unique = np.unique(labels)
        per_group = self.subsample_size // len(unique)
        chosen_local: list[int] = []
        for g in unique:
            group_idx = np.flatnonzero(labels == g)
            picked = rng.choice(group_idx, size=min(per_group, group_idx.size), replace=False)
            chosen_local.extend(picked.tolist())
        rng.shuffle(np.asarray(chosen_local, dtype=np.int64))
        chosen_abs = [int(train_indices[i]) for i in chosen_local]
        logger.info(
            "Stratified subsample of training set: {:,} samples ({} per group on average)",
            len(chosen_abs),
            per_group,
        )
        return sorted(chosen_abs)

    def _make_loader(
        self, dataset: FairFaceDataset, *, shuffle: bool
    ) -> DataLoader[FairFaceSample]:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            drop_last=self.drop_last,
            worker_init_fn=seed_worker,
        )

    def _require_setup(self) -> None:
        if self._splits is None:
            msg = "FairFaceDataModule.setup() must be called before requesting dataloaders."
            raise RuntimeError(msg)
