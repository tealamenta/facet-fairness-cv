"""Centralized logging configuration using ``loguru``.

A single configuration entry point keeps log formatting consistent
across CLI scripts, training pipelines, and notebooks.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

from loguru import logger

DEFAULT_FORMAT: Final[str] = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)


def configure_logging(
    level: str = "INFO",
    log_file: Path | str | None = None,
    *,
    rotation: str = "10 MB",
    retention: str = "10 days",
) -> None:
    """Configure ``loguru`` with a consistent format and optional file sink.

    Args:
        level: Minimum log level for the stderr sink.
        log_file: Optional path to a log file. If ``None``, file logging
            is disabled.
        rotation: Rotation policy passed to ``loguru.logger.add``.
        retention: Retention policy passed to ``loguru.logger.add``.
    """
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format=DEFAULT_FORMAT,
        colorize=True,
        backtrace=True,
        diagnose=False,
    )

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path,
            level="DEBUG",
            format=DEFAULT_FORMAT,
            rotation=rotation,
            retention=retention,
            encoding="utf-8",
        )
