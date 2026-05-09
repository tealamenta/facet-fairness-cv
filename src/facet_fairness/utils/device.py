"""Device selection utilities with first-class Apple Silicon (MPS) support.

The project is developed primarily on Apple M1; this module provides a
single source of truth for device selection across the codebase.
"""

from __future__ import annotations

from typing import Literal

import torch
from loguru import logger

DeviceType = Literal["cuda", "mps", "cpu"]


def get_device(prefer: DeviceType | None = None) -> torch.device:
    """Return the best available ``torch.device``.

    Selection order:
        1. ``prefer`` if explicitly requested and available.
        2. CUDA if available.
        3. MPS (Apple Silicon) if available.
        4. CPU as fallback.

    Args:
        prefer: Optional preferred device. If unavailable, the function
            falls back silently to the best available device.

    Returns:
        The selected ``torch.device``.
    """
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Return a human-readable description of the given device.

    Args:
        device: PyTorch device to describe.

    Returns:
        A descriptive string with hardware details when available.
    """
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        mem_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
        return f"CUDA: {name} ({mem_gb:.1f} GB)"
    if device.type == "mps":
        return "Apple Silicon GPU (Metal Performance Shaders)"
    return "CPU"


def log_device_info(device: torch.device) -> None:
    """Log device information at INFO level.

    Args:
        device: PyTorch device whose information should be logged.
    """
    logger.info("Selected compute device: {}", describe_device(device))
    logger.info(
        "PyTorch {} | CUDA available: {} | MPS available: {}",
        torch.__version__,
        torch.cuda.is_available(),
        torch.backends.mps.is_available(),
    )
