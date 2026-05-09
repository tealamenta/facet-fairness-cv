#!/usr/bin/env python3
"""Download the FairFace dataset from HuggingFace into ``data/raw/fairface``.

The dataset is downloaded via the ``datasets`` library, which transparently
handles caching, resumability, and integrity checks. This script wraps that
behavior with project-specific defaults, structured logging, and CLI flags.

Usage:
    python scripts/download_fairface.py
    python scripts/download_fairface.py --config 1.25
    python scripts/download_fairface.py --force
    python scripts/download_fairface.py --quiet

References:
    Karkkainen, K., and Joo, J. (2021). FairFace: Face Attribute Dataset
    for Balanced Race, Gender, and Age for Bias Measurement and Mitigation.
    WACV.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

# Ensure the project root is on sys.path so the package can be imported when
# the script is run directly (i.e. without a prior ``pip install -e``).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from facet_fairness.utils.logging import configure_logging  # noqa: E402
from facet_fairness.utils.paths import DATA_RAW, ensure_directories  # noqa: E402

app = typer.Typer(
    name="download-fairface",
    help="Download the FairFace dataset from HuggingFace.",
    add_completion=False,
)

DEFAULT_REPO_ID = "HuggingFaceM4/FairFace"
SUPPORTED_CONFIGS = ("0.25", "1.25")

# Pinned commit SHA for reproducibility and supply-chain security (Bandit B615).
# Updating this constant intentionally upgrades the dataset version. Verified
# against https://huggingface.co/datasets/HuggingFaceM4/FairFace (2024-04-11).
PINNED_REVISION = "54d573cdb8b5af490ba8da9da2799628f6e5c496"


_BYTES_PER_UNIT: float = 1024.0


def _human_readable_size(num_bytes: int) -> str:
    """Format a byte count as a human-readable string (e.g. ``1.5 GB``).

    Args:
        num_bytes: Size in bytes.

    Returns:
        A short string with appropriate unit (KB, MB, GB).
    """
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < _BYTES_PER_UNIT:
            return f"{size:.2f} {unit}"
        size /= _BYTES_PER_UNIT
    return f"{size:.2f} PB"


def _compute_directory_size(directory: Path) -> int:
    """Compute the total size in bytes of all files in a directory tree.

    Args:
        directory: Root directory to scan recursively.

    Returns:
        Total size in bytes; ``0`` if the directory does not exist.
    """
    if not directory.exists():
        return 0
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def download_fairface(
    *,
    config_name: str = "0.25",
    repo_id: str = DEFAULT_REPO_ID,
    target_dir: Path | None = None,
    force: bool = False,
    revision: str = PINNED_REVISION,
) -> Path:
    """Download a FairFace dataset configuration into the project data folder.

    Args:
        config_name: HuggingFace dataset config (``"0.25"`` or ``"1.25"``).
        repo_id: HuggingFace dataset repo identifier.
        target_dir: Destination directory. Defaults to ``data/raw/fairface``.
        force: If ``True``, re-download even when a cached copy exists.
        revision: Immutable commit SHA to pin against (supply-chain security).
            Defaults to ``PINNED_REVISION``.

    Returns:
        Path to the downloaded dataset root.

    Raises:
        ValueError: If ``config_name`` is not a supported FairFace variant.
        RuntimeError: If the download yields zero files.
    """
    if config_name not in SUPPORTED_CONFIGS:
        msg = (
            f"Unsupported FairFace config: {config_name!r}. "
            f"Supported values are {SUPPORTED_CONFIGS}."
        )
        raise ValueError(msg)

    if target_dir is None:
        target_dir = DATA_RAW / "fairface"
    target_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = target_dir / f"hf_cache_{config_name.replace('.', '_')}"

    logger.info("FairFace download")
    logger.info("  repo_id    : {}", repo_id)
    logger.info("  config     : {}", config_name)
    logger.info("  revision   : {}", revision)
    logger.info("  target_dir : {}", target_dir)
    logger.info("  cache_dir  : {}", cache_dir)
    logger.info("  force      : {}", force)

    if cache_dir.exists() and not force:
        existing_size = _compute_directory_size(cache_dir)
        if existing_size > 0:
            logger.info(
                "Cached dataset detected ({}). Skipping download (use --force to re-download).",
                _human_readable_size(existing_size),
            )
            return cache_dir

    # Lazy import to keep --help fast.
    from datasets import load_dataset

    logger.info("Calling datasets.load_dataset(...). This may take several minutes.")
    dataset = load_dataset(
        repo_id,
        name=config_name,
        revision=revision,
        cache_dir=str(cache_dir),
        download_mode="force_redownload" if force else "reuse_dataset_if_exists",
    )

    # Sanity check on what was actually downloaded.
    splits = list(dataset.keys()) if hasattr(dataset, "keys") else ["unknown"]
    total_examples = (
        sum(len(dataset[s]) for s in splits) if hasattr(dataset, "keys") else len(dataset)
    )
    on_disk = _compute_directory_size(cache_dir)

    if total_examples == 0:
        msg = "Download completed but the resulting dataset is empty."
        raise RuntimeError(msg)

    logger.info("Download complete.")
    logger.info("  splits     : {}", splits)
    logger.info("  examples   : {:,}", total_examples)
    logger.info("  size       : {}", _human_readable_size(on_disk))

    return cache_dir


@app.command()
def main(
    config_name: Annotated[
        str,
        typer.Option(
            "--config",
            "-c",
            help="FairFace config name (padding variant): '0.25' or '1.25'.",
        ),
    ] = "0.25",
    repo_id: Annotated[
        str,
        typer.Option(
            "--repo-id",
            help="HuggingFace dataset repo identifier.",
        ),
    ] = DEFAULT_REPO_ID,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Force re-download even if a cached copy exists.",
        ),
    ] = False,
    revision: Annotated[
        str,
        typer.Option(
            "--revision",
            "-r",
            help="HuggingFace dataset revision (commit SHA, tag, or branch).",
        ),
    ] = PINNED_REVISION,
    quiet: Annotated[
        bool,
        typer.Option(
            "--quiet",
            "-q",
            help="Reduce log verbosity (WARNING level).",
        ),
    ] = False,
) -> None:
    """Download the FairFace dataset from HuggingFace."""
    ensure_directories()
    configure_logging(level="WARNING" if quiet else "INFO")

    try:
        path = download_fairface(
            config_name=config_name,
            repo_id=repo_id,
            force=force,
            revision=revision,
        )
    except (ValueError, RuntimeError) as exc:
        logger.error("Download failed: {}", exc)
        raise typer.Exit(code=1) from exc

    logger.info("FairFace ready at: {}", path)


if __name__ == "__main__":
    app()
