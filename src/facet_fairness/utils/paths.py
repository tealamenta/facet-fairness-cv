"""Project paths --- a single source of truth for all I/O locations.

All other modules import from here rather than hard-coding paths, which
keeps the codebase portable across machines and CI environments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]

# --- Data ---
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
DATA_RAW: Final[Path] = DATA_DIR / "raw"
DATA_INTERIM: Final[Path] = DATA_DIR / "interim"
DATA_PROCESSED: Final[Path] = DATA_DIR / "processed"
DATA_EXTERNAL: Final[Path] = DATA_DIR / "external"

# --- Outputs ---
OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"
LOGS_DIR: Final[Path] = PROJECT_ROOT / "logs"
MLRUNS_DIR: Final[Path] = PROJECT_ROOT / "mlruns"

# --- Reports ---
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
FIGURES_DIR: Final[Path] = REPORTS_DIR / "figures"
LATEX_DIR: Final[Path] = REPORTS_DIR / "latex"

# --- Configs ---
CONFIGS_DIR: Final[Path] = PROJECT_ROOT / "configs"


def ensure_directories() -> None:
    """Create all output directories if they do not yet exist.

    Safe to call multiple times; existing directories are left untouched.
    """
    for path in (
        DATA_RAW,
        DATA_INTERIM,
        DATA_PROCESSED,
        DATA_EXTERNAL,
        OUTPUTS_DIR,
        LOGS_DIR,
        MLRUNS_DIR,
        FIGURES_DIR,
        LATEX_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
