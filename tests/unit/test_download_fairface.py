"""Unit tests for the FairFace download script.

These tests validate helper functions without performing any network I/O.
The actual download is covered by an integration test gated behind a marker.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from download_fairface import (  # noqa: E402
    PINNED_REVISION,
    SUPPORTED_CONFIGS,
    _compute_directory_size,
    _human_readable_size,
    download_fairface,
)


class TestHumanReadableSize:
    def test_bytes(self) -> None:
        assert _human_readable_size(0) == "0.00 B"
        assert _human_readable_size(512) == "512.00 B"

    def test_kilobytes(self) -> None:
        assert _human_readable_size(2048) == "2.00 KB"

    def test_megabytes(self) -> None:
        assert _human_readable_size(2 * 1024 * 1024) == "2.00 MB"

    def test_gigabytes(self) -> None:
        assert _human_readable_size(3 * 1024**3) == "3.00 GB"


class TestComputeDirectorySize:
    def test_nonexistent_directory_returns_zero(self, tmp_path: Path) -> None:
        assert _compute_directory_size(tmp_path / "does_not_exist") == 0

    def test_empty_directory_returns_zero(self, tmp_path: Path) -> None:
        assert _compute_directory_size(tmp_path) == 0

    def test_sums_files_recursively(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_bytes(b"x" * 100)
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "b.txt").write_bytes(b"y" * 200)
        assert _compute_directory_size(tmp_path) == 300


class TestDownloadFairface:
    def test_rejects_unsupported_config(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Unsupported FairFace config"):
            download_fairface(config_name="not-a-config", target_dir=tmp_path)

    def test_supported_configs_are_documented(self) -> None:
        assert "0.25" in SUPPORTED_CONFIGS
        assert "1.25" in SUPPORTED_CONFIGS


class TestPinnedRevision:
    def test_pinned_revision_is_a_sha(self) -> None:
        assert isinstance(PINNED_REVISION, str)
        assert len(PINNED_REVISION) == 40
        assert all(c in "0123456789abcdef" for c in PINNED_REVISION)

    def test_pinned_revision_is_documented(self) -> None:
        # Sanity: must not be a mutable branch name like "main".
        assert PINNED_REVISION not in {"main", "master", "develop"}
