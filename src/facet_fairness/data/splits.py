"""Deterministic stratified train/val/test splits for FairFace.

This module produces reproducible train / validation / test indices that
preserve the joint distribution of a stratification key (typically the
sensitive attribute, ``race``). Splits are persisted on disk as JSON so
that a second run is bit-for-bit identical and so that downstream code
(notebooks, scripts, tests) can reload the exact same indices without
re-running the splitting logic.

References:
    Buolamwini, J., and Gebru, T. (2018). Gender Shades: Intersectional
    Accuracy Disparities in Commercial Gender Classification. FAT*.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path  # noqa: TC003 -- used at runtime in I/O helpers
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Sequence


# Tolerated absolute deviation between target and realised group-wise ratios.
# Each group must satisfy |actual - target| <= TOLERANCE for every split.
DEFAULT_TOLERANCE: Final[float] = 0.05


@dataclass(frozen=True, slots=True)
class DataSplits:
    """Container for deterministic train/val/test indices.

    Attributes:
        train: Indices into the source dataset for the training split.
        val: Indices into the source dataset for the validation split.
        test: Indices into the source dataset for the test split.
        seed: Random seed used to produce the splits.
        stratify_by: Name of the key on which stratification was performed.
        ratios: Target ratios used for the split (must sum to 1).
    """

    train: list[int]
    val: list[int]
    test: list[int]
    seed: int
    stratify_by: str
    ratios: tuple[float, float, float]

    @property
    def sizes(self) -> tuple[int, int, int]:
        """Return ``(n_train, n_val, n_test)``."""
        return (len(self.train), len(self.val), len(self.test))

    @property
    def total(self) -> int:
        """Return the total number of indices across all splits."""
        return sum(self.sizes)


_NUM_SPLITS: Final[int] = 3


def make_stratified_splits(
    *,
    labels: Sequence[int],
    ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
    seed: int = 42,
    stratify_by: str = "race",
) -> DataSplits:
    """Build deterministic stratified train/val/test splits.

    The function partitions ``range(len(labels))`` into three disjoint
    subsets such that the empirical distribution of ``labels`` within each
    subset is as close as possible to the global distribution.

    Args:
        labels: Per-sample integer labels of the stratification attribute.
        ratios: Target ``(train, val, test)`` proportions; must sum to 1.
        seed: Random seed for reproducibility.
        stratify_by: Name of the stratification attribute (e.g. ``"race"``);
            stored on the returned :class:`DataSplits` for traceability.

    Returns:
        A :class:`DataSplits` instance containing the disjoint indices.

    Raises:
        ValueError: If ``ratios`` is malformed or any group is empty.
    """
    if len(ratios) != _NUM_SPLITS or not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
        msg = f"ratios must be a 3-tuple summing to 1.0, got {ratios}"
        raise ValueError(msg)
    if any(r <= 0 for r in ratios):
        msg = f"all ratios must be strictly positive, got {ratios}"
        raise ValueError(msg)
    if len(labels) == 0:
        msg = "labels is empty; cannot produce splits"
        raise ValueError(msg)

    train_ratio, val_ratio, _ = ratios
    rng = np.random.default_rng(seed)

    # Group indices by stratification label.
    groups: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[int(label)].append(index)

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for label_id in sorted(groups):
        group = np.asarray(groups[label_id], dtype=np.int64)
        if group.size == 0:
            msg = f"group {label_id} is empty; cannot stratify"
            raise ValueError(msg)

        rng.shuffle(group)
        n = group.size
        n_train = round(n * train_ratio)
        n_val = round(n * val_ratio)
        # Floor on extras so the remaining samples go to test.
        n_train = min(n_train, n - 2)  # leave at least 1 for val and test
        n_val = min(n_val, n - n_train - 1)

        train_indices.extend(group[:n_train].tolist())
        val_indices.extend(group[n_train : n_train + n_val].tolist())
        test_indices.extend(group[n_train + n_val :].tolist())

    rng.shuffle(np.asarray(train_indices, dtype=np.int64))
    rng.shuffle(np.asarray(val_indices, dtype=np.int64))
    rng.shuffle(np.asarray(test_indices, dtype=np.int64))

    return DataSplits(
        train=sorted(train_indices),
        val=sorted(val_indices),
        test=sorted(test_indices),
        seed=seed,
        stratify_by=stratify_by,
        ratios=ratios,
    )


def verify_stratification(
    splits: DataSplits,
    labels: Sequence[int],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, dict[int, float]]:
    """Verify that the realised group-wise ratios are close to the target.

    Args:
        splits: The :class:`DataSplits` instance to validate.
        labels: The same label sequence passed to ``make_stratified_splits``.
        tolerance: Maximum absolute deviation tolerated between target and
            realised ratios.

    Returns:
        A nested mapping ``{split_name: {label_id: realised_ratio}}``.

    Raises:
        AssertionError: If any group ratio deviates from the target by more
            than ``tolerance``.
    """
    labels_arr = np.asarray(labels, dtype=np.int64)
    realised: dict[str, dict[int, float]] = {}
    for split_name, indices, target_ratio in (
        ("train", splits.train, splits.ratios[0]),
        ("val", splits.val, splits.ratios[1]),
        ("test", splits.test, splits.ratios[2]),
    ):
        if len(indices) == 0:
            continue
        labels_in_split = labels_arr[np.asarray(indices, dtype=np.int64)]
        unique, counts = np.unique(labels_in_split, return_counts=True)
        realised[split_name] = {
            int(u): float(c) / float(len(indices)) for u, c in zip(unique, counts, strict=True)
        }

        for label_id, count in zip(unique, counts, strict=True):
            global_ratio = float((labels_arr == label_id).sum()) / float(len(labels_arr))
            split_ratio_in_group = float(count) / float((labels_arr == label_id).sum())
            deviation = abs(split_ratio_in_group - target_ratio)
            if deviation > tolerance:
                msg = (
                    f"Stratification check failed: split={split_name}, "
                    f"label={label_id} (global ratio {global_ratio:.3f}), "
                    f"split ratio {split_ratio_in_group:.3f} "
                    f"deviates from target {target_ratio:.3f} by {deviation:.3f} "
                    f"(tolerance={tolerance})"
                )
                raise AssertionError(msg)

    return realised


def _hash_labels(labels: Sequence[int]) -> str:
    """Stable short hash of a label sequence (for cache filenames)."""
    arr = np.asarray(labels, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def splits_cache_path(
    *,
    base_dir: Path,
    seed: int,
    stratify_by: str,
    labels: Sequence[int],
) -> Path:
    """Return the canonical cache path for a given split configuration.

    Args:
        base_dir: Root directory under which split files are stored.
        seed: Seed of the split.
        stratify_by: Stratification key.
        labels: Label sequence used to compute splits (hashed in filename).

    Returns:
        A path of the form ``base_dir/<stratify_by>_seed<seed>_<hash>.json``.
    """
    label_hash = _hash_labels(labels)
    return base_dir / f"{stratify_by}_seed{seed}_{label_hash}.json"


def save_splits(splits: DataSplits, path: Path) -> None:
    """Persist a :class:`DataSplits` to ``path`` as JSON.

    Args:
        splits: The splits to save.
        path: Destination file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(splits)
    payload["ratios"] = list(payload["ratios"])
    path.write_text(json.dumps(payload, indent=2))
    logger.info("Saved splits to {}", path)


def load_splits(path: Path) -> DataSplits:
    """Load a :class:`DataSplits` previously saved with :func:`save_splits`.

    Args:
        path: Source file path.

    Returns:
        The deserialized :class:`DataSplits`.
    """
    payload = cast("dict[str, Any]", json.loads(path.read_text()))
    ratios_list = cast("list[float]", payload["ratios"])
    return DataSplits(
        train=list(cast("list[int]", payload["train"])),
        val=list(cast("list[int]", payload["val"])),
        test=list(cast("list[int]", payload["test"])),
        seed=int(cast("int", payload["seed"])),
        stratify_by=str(payload["stratify_by"]),
        ratios=(ratios_list[0], ratios_list[1], ratios_list[2]),
    )


def get_or_build_splits(
    *,
    labels: Sequence[int],
    base_dir: Path,
    ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
    seed: int = 42,
    stratify_by: str = "race",
    use_cache: bool = True,
) -> DataSplits:
    """Load splits from disk if they exist, otherwise build and save them.

    Args:
        labels: Per-sample integer labels of the stratification attribute.
        base_dir: Directory where the cache file lives.
        ratios: Target split ratios.
        seed: Seed used by :func:`make_stratified_splits`.
        stratify_by: Name of the stratification attribute.
        use_cache: If ``False``, always re-compute and overwrite the cache.

    Returns:
        A :class:`DataSplits` instance.
    """
    cache = splits_cache_path(base_dir=base_dir, seed=seed, stratify_by=stratify_by, labels=labels)
    if use_cache and cache.exists():
        logger.info("Loading cached splits from {}", cache)
        return load_splits(cache)

    splits = make_stratified_splits(
        labels=labels, ratios=ratios, seed=seed, stratify_by=stratify_by
    )
    save_splits(splits, cache)
    return splits
