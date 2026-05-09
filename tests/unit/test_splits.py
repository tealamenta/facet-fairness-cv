"""Unit tests for the deterministic stratified splits module."""

from __future__ import annotations

from pathlib import Path

import pytest

from facet_fairness.data.splits import (
    DataSplits,
    get_or_build_splits,
    load_splits,
    make_stratified_splits,
    save_splits,
    splits_cache_path,
    verify_stratification,
)


def _balanced_labels(n_per_group: int = 200, n_groups: int = 7) -> list[int]:
    return [g for g in range(n_groups) for _ in range(n_per_group)]


def _imbalanced_labels() -> list[int]:
    """Mirror FairFace-like imbalance: most samples in groups 0-2."""
    return [0] * 500 + [1] * 300 + [2] * 200 + [3] * 50 + [4] * 30 + [5] * 20


class TestMakeStratifiedSplits:
    def test_returns_disjoint_indices(self) -> None:
        labels = _balanced_labels()
        splits = make_stratified_splits(labels=labels)
        all_indices = set(splits.train) | set(splits.val) | set(splits.test)
        assert len(all_indices) == len(splits.train) + len(splits.val) + len(splits.test)
        assert all_indices == set(range(len(labels)))

    def test_total_is_preserved(self) -> None:
        labels = _balanced_labels()
        splits = make_stratified_splits(labels=labels)
        assert splits.total == len(labels)

    def test_ratios_are_close_to_target_balanced(self) -> None:
        labels = _balanced_labels(n_per_group=200, n_groups=7)
        splits = make_stratified_splits(labels=labels, ratios=(0.8, 0.1, 0.1))
        n = len(labels)
        assert abs(len(splits.train) / n - 0.8) < 0.02
        assert abs(len(splits.val) / n - 0.1) < 0.02
        assert abs(len(splits.test) / n - 0.1) < 0.02

    def test_ratios_are_close_to_target_imbalanced(self) -> None:
        labels = _imbalanced_labels()
        splits = make_stratified_splits(labels=labels, ratios=(0.8, 0.1, 0.1))
        verify_stratification(splits, labels, tolerance=0.05)

    def test_is_deterministic_under_same_seed(self) -> None:
        labels = _balanced_labels()
        a = make_stratified_splits(labels=labels, seed=42)
        b = make_stratified_splits(labels=labels, seed=42)
        assert a == b

    def test_different_seeds_produce_different_splits(self) -> None:
        labels = _balanced_labels()
        a = make_stratified_splits(labels=labels, seed=1)
        b = make_stratified_splits(labels=labels, seed=2)
        assert a != b

    def test_invalid_ratios_raises(self) -> None:
        labels = _balanced_labels()
        with pytest.raises(ValueError, match="ratios must be a 3-tuple"):
            make_stratified_splits(labels=labels, ratios=(0.5, 0.3))  # type: ignore[arg-type]

    def test_negative_ratios_raises(self) -> None:
        labels = _balanced_labels()
        with pytest.raises(ValueError, match="must be strictly positive"):
            make_stratified_splits(labels=labels, ratios=(0.9, 0.2, -0.1))

    def test_empty_labels_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            make_stratified_splits(labels=[])


class TestVerifyStratification:
    def test_passes_for_correctly_stratified_splits(self) -> None:
        labels = _balanced_labels()
        splits = make_stratified_splits(labels=labels)
        realised = verify_stratification(splits, labels)
        assert "train" in realised and "val" in realised and "test" in realised

    def test_raises_for_corrupted_splits(self) -> None:
        labels = _balanced_labels(n_per_group=200, n_groups=7)
        splits = make_stratified_splits(labels=labels)
        # Corrupt: send all of group 0 to train, none to val/test.
        train = [i for i in range(len(labels)) if labels[i] == 0]
        train.extend([i for i in splits.train if labels[i] != 0])
        bad = DataSplits(
            train=sorted(train),
            val=[i for i in splits.val if labels[i] != 0],
            test=[i for i in splits.test if labels[i] != 0],
            seed=splits.seed,
            stratify_by=splits.stratify_by,
            ratios=splits.ratios,
        )
        with pytest.raises(AssertionError, match="Stratification check failed"):
            verify_stratification(bad, labels, tolerance=0.05)


class TestPersistence:
    def test_round_trip(self, tmp_path: Path) -> None:
        labels = _balanced_labels()
        splits = make_stratified_splits(labels=labels)
        path = tmp_path / "splits.json"
        save_splits(splits, path)
        assert path.exists()
        loaded = load_splits(path)
        assert loaded == splits

    def test_get_or_build_creates_cache(self, tmp_path: Path) -> None:
        labels = _balanced_labels()
        splits = get_or_build_splits(labels=labels, base_dir=tmp_path)
        cache = splits_cache_path(base_dir=tmp_path, seed=42, stratify_by="race", labels=labels)
        assert cache.exists()
        assert splits.total == len(labels)

    def test_get_or_build_reuses_cache(self, tmp_path: Path) -> None:
        labels = _balanced_labels()
        first = get_or_build_splits(labels=labels, base_dir=tmp_path)
        second = get_or_build_splits(labels=labels, base_dir=tmp_path)
        assert first == second

    def test_get_or_build_recomputes_with_use_cache_false(self, tmp_path: Path) -> None:
        labels = _balanced_labels()
        get_or_build_splits(labels=labels, base_dir=tmp_path, seed=42)
        recomputed = get_or_build_splits(labels=labels, base_dir=tmp_path, seed=99, use_cache=False)
        assert recomputed.seed == 99
