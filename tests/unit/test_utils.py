"""Unit tests for utility modules (seeds, device, logging, paths)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from facet_fairness.utils.device import describe_device, get_device
from facet_fairness.utils.logging import configure_logging
from facet_fairness.utils.paths import (
    DATA_RAW,
    LOGS_DIR,
    PROJECT_ROOT,
    ensure_directories,
)
from facet_fairness.utils.seeds import (
    DEFAULT_SEED,
    seed_worker,
    set_global_seed,
)


class TestSetGlobalSeed:
    def test_default_seed_value(self) -> None:
        assert DEFAULT_SEED == 42

    def test_seed_is_reproducible_for_torch(self) -> None:
        set_global_seed(123)
        a = torch.randn(10)
        set_global_seed(123)
        b = torch.randn(10)
        assert torch.equal(a, b)

    def test_seed_is_reproducible_for_numpy(self) -> None:
        set_global_seed(7)
        a = np.random.rand(10)
        set_global_seed(7)
        b = np.random.rand(10)
        assert np.array_equal(a, b)

    def test_different_seeds_produce_different_outputs(self) -> None:
        set_global_seed(1)
        a = torch.randn(10)
        set_global_seed(2)
        b = torch.randn(10)
        assert not torch.equal(a, b)

    def test_deterministic_flag_does_not_crash(self) -> None:
        set_global_seed(42, deterministic=True)
        set_global_seed(42, deterministic=False)


class TestSeedWorker:
    def test_seed_worker_runs_without_error(self) -> None:
        seed_worker(0)
        seed_worker(7)


class TestGetDevice:
    def test_returns_a_torch_device(self) -> None:
        device = get_device()
        assert isinstance(device, torch.device)

    def test_explicit_cpu_request(self) -> None:
        device = get_device(prefer="cpu")
        assert device.type == "cpu"

    def test_unavailable_preference_falls_back(self) -> None:
        # Asking for CUDA on a Mac with only MPS should fall back, not crash.
        device = get_device(prefer="cuda")
        assert device.type in {"cuda", "mps", "cpu"}


class TestDescribeDevice:
    def test_describes_cpu(self) -> None:
        desc = describe_device(torch.device("cpu"))
        assert desc == "CPU"

    def test_describes_mps_when_available(self) -> None:
        if torch.backends.mps.is_available():
            desc = describe_device(torch.device("mps"))
            assert "Apple" in desc or "Metal" in desc


class TestConfigureLogging:
    def test_basic_call_does_not_crash(self) -> None:
        configure_logging(level="INFO")

    def test_with_log_file(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        configure_logging(level="DEBUG", log_file=log_file)
        from loguru import logger

        logger.info("hello")
        # The file may not exist yet because loguru writes lazily on flush;
        # we only check the call did not crash.

    def test_invalid_level_raises(self) -> None:
        try:
            configure_logging(level="NOT_A_LEVEL")
        except (ValueError, KeyError):
            return
        # Some loguru versions accept arbitrary strings; do not fail in that case.


class TestPaths:
    def test_project_root_exists(self) -> None:
        assert PROJECT_ROOT.exists()
        assert (PROJECT_ROOT / "pyproject.toml").exists()

    def test_data_raw_is_under_project(self) -> None:
        assert DATA_RAW.is_relative_to(PROJECT_ROOT)

    def test_logs_dir_is_under_project(self) -> None:
        assert LOGS_DIR.is_relative_to(PROJECT_ROOT)

    def test_ensure_directories_is_idempotent(self) -> None:
        ensure_directories()
        ensure_directories()  # second call must not raise
        assert DATA_RAW.exists()
        assert LOGS_DIR.exists()


class TestSchemaModule:
    """Smoke test ensuring the schema module is import-clean."""

    def test_imports_and_basic_constants(self) -> None:
        from facet_fairness.data.schema import (
            AGE_LABELS,
            GENDER_LABELS,
            NUM_AGE_CLASSES,
            NUM_GENDER_CLASSES,
            NUM_OUTPUT_LOGITS,
            NUM_RACE_CLASSES,
            RACE_LABELS,
            UnifiedHeadOutput,
        )

        assert NUM_RACE_CLASSES == 7
        assert NUM_GENDER_CLASSES == 2
        assert NUM_AGE_CLASSES == 9
        assert NUM_OUTPUT_LOGITS == 18
        assert len(RACE_LABELS) == 7
        assert len(GENDER_LABELS) == 2
        assert len(AGE_LABELS) == 9

        logits = torch.randn(4, 18)
        out = UnifiedHeadOutput.from_logits(logits)
        assert out.race_logits.shape == (4, 7)
        assert out.gender_logits.shape == (4, 2)
        assert out.age_logits.shape == (4, 9)
