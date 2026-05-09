"""Deterministic seeding utilities for full reproducibility.

This module centralizes seed management across all sources of randomness
(``random``, ``numpy``, ``torch`` CPU/MPS, and ``PYTHONHASHSEED``) so that
experiments can be reproduced bit-for-bit on the same hardware.

References:
    PyTorch reproducibility: https://pytorch.org/docs/stable/notes/randomness.html
    NumPy random API: https://numpy.org/doc/stable/reference/random/index.html
"""

from __future__ import annotations

import contextlib
import os
import random
from typing import Final

import numpy as np
import torch

DEFAULT_SEED: Final[int] = 42


def set_global_seed(seed: int = DEFAULT_SEED, *, deterministic: bool = True) -> None:
    """Set the global random seed across all libraries used in the project.

    Args:
        seed: Integer seed value.
        deterministic: If ``True``, force PyTorch to use deterministic
            algorithms when available. May reduce performance.

    Notes:
        - The legacy ``np.random.seed`` call is intentionally retained for
          compatibility with libraries that still rely on the global NumPy
          random state (scikit-learn, older torch utilities). New code in
          this project should prefer ``numpy.random.default_rng(seed)``.
        - On Apple Silicon (MPS), full determinism is not yet guaranteed
          by PyTorch. Minor variations across runs may still occur.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- intentional global state for legacy libs
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        with contextlib.suppress(RuntimeError):
            # Some operators do not support deterministic mode on MPS.
            torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(_worker_id: int) -> None:
    """Seed a ``DataLoader`` worker for reproducible data shuffling.

    Pass this function as the ``worker_init_fn`` argument of
    ``torch.utils.data.DataLoader``.

    Args:
        _worker_id: Identifier of the worker process (provided by PyTorch
            but not used; the seed is derived from ``torch.initial_seed``).
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)  # noqa: NPY002 -- DataLoader workers convention
    random.seed(worker_seed)
