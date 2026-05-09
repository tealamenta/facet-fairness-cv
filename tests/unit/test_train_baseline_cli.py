"""Smoke tests for the train_baseline CLI entry point.

These tests do not perform a real training run. They check that the
script imports without errors and exposes the expected --help output.
A genuine end-to-end training test is performed manually in Phase 2.G
on a small subsample (Stage 1 protocol).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "train_baseline.py"


class TestCLISmoke:
    def test_script_exists(self) -> None:
        assert SCRIPT_PATH.is_file()

    def test_help_flag_exits_zero(self) -> None:
        result = subprocess.run(  # noqa: S603 -- trusted local script
            [sys.executable, str(SCRIPT_PATH), "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        # Sanity check: the help output mentions key options.
        assert "--max-epochs" in result.stdout
        assert "--batch-size" in result.stdout
        assert "--subsample-size" in result.stdout
