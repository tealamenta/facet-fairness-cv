"""PyTorch ``Dataset`` for the FairFace face attribute corpus.

This module wraps a cached HuggingFace ``datasets.Dataset`` and exposes a
``torch.utils.data.Dataset`` compatible with the rest of the project. Each
returned sample is a :class:`FairFaceSample` (TypedDict) carrying the image
tensor and the three integer labels (``race``, ``gender``, ``age``).

The module is designed to be agnostic to the underlying transform library:
both ``albumentations`` callables and plain ``torchvision`` transforms are
accepted. When no transform is provided, images are returned as
``uint8`` HWC tensors.

References:
    Karkkainen, K., and Joo, J. (2021). FairFace: Face Attribute Dataset
    for Balanced Race, Gender, and Age for Bias Measurement and Mitigation.
    WACV.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import torch
from torch.utils.data import Dataset

from facet_fairness.data.schema import FairFaceSample

if TYPE_CHECKING:
    from collections.abc import Sequence

    from datasets import Dataset as HFDataset
    from PIL.Image import Image as PILImage


@runtime_checkable
class ImageTransform(Protocol):
    """Minimal duck-type for transform callables.

    Both ``albumentations.Compose`` (which expects ``image=`` keyword) and
    ``torchvision.transforms.Compose`` (positional) are accepted. The
    dataset detects the convention at call time.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        """Apply the transform; signature is intentionally permissive."""
        ...  # pragma: no cover


class FairFaceDataset(Dataset[FairFaceSample]):  # type: ignore[misc]
    """PyTorch dataset wrapping a HuggingFace FairFace split.

    Args:
        hf_dataset: Underlying HuggingFace ``Dataset`` exposing ``image``,
            ``race``, ``gender``, and ``age`` columns.
        indices: Optional sequence of indices selecting a subset of
            ``hf_dataset``. If ``None``, the full underlying dataset is used.
        transform: Optional image transform. Both Albumentations
            (``transform(image=np.ndarray)``) and torchvision
            (``transform(PIL.Image)``) styles are supported.

    Notes:
        Image decoding is delegated to the HuggingFace dataset's image
        feature, which yields ``PIL.Image`` objects. Albumentations
        operates on ``numpy`` HWC arrays; the dataset converts when needed.
    """

    REQUIRED_COLUMNS: tuple[str, ...] = ("image", "race", "gender", "age")

    def __init__(
        self,
        hf_dataset: HFDataset,
        indices: Sequence[int] | None = None,
        transform: ImageTransform | None = None,
    ) -> None:
        """Initialize the dataset; see class docstring for argument details."""
        self._validate_columns(hf_dataset)
        self._hf_dataset = hf_dataset
        self._indices: list[int] = (
            list(indices) if indices is not None else list(range(len(hf_dataset)))
        )
        self._transform = transform

    # ------------------------------------------------------------------ Dunder
    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self._indices)

    def __getitem__(self, index: int) -> FairFaceSample:
        """Return the sample at position ``index`` of the (possibly sub-) dataset.

        Args:
            index: Zero-based position within ``self._indices``.

        Returns:
            A :class:`FairFaceSample` with image tensor and integer labels.

        Raises:
            IndexError: If ``index`` is outside the range ``[0, len(self))``.
        """
        if not 0 <= index < len(self._indices):
            msg = f"Index {index} out of range for dataset of size {len(self._indices)}"
            raise IndexError(msg)

        underlying_index = self._indices[index]
        row = self._hf_dataset[underlying_index]
        image_tensor = self._apply_transform(row["image"])

        return FairFaceSample(
            image=image_tensor,
            race=torch.tensor(int(row["race"]), dtype=torch.long),
            gender=torch.tensor(int(row["gender"]), dtype=torch.long),
            age=torch.tensor(int(row["age"]), dtype=torch.long),
            index=torch.tensor(underlying_index, dtype=torch.long),
        )

    # ------------------------------------------------------------------ Helpers
    @property
    def indices(self) -> list[int]:
        """Return a copy of the original-pool indices exposed by this dataset.

        Used by fairness scripts that need to map subset positions back
        to indices into the underlying HuggingFace pool (e.g. for
        Kamiran-Calders reweighting in Phase 3.E.2).
        """
        return list(self._indices)

    @property
    def hf_dataset(self) -> HFDataset:
        """Return the underlying HuggingFace ``Dataset``."""
        return self._hf_dataset

    def get_label_array(self, key: str) -> np.ndarray[Any, Any]:
        """Return a numpy array of integer labels for one of the FairFace tasks.

        Args:
            key: One of ``"race"``, ``"gender"``, ``"age"``.

        Returns:
            ``(N,)`` int64 array of labels, where ``N == len(self)``.
        """
        if key not in {"race", "gender", "age"}:
            msg = f"key must be one of race / gender / age, got {key!r}."
            raise ValueError(msg)
        return np.array(
            [self._hf_dataset[i][key] for i in self._indices],
            dtype=np.int64,
        )

    @classmethod
    def _validate_columns(cls, hf_dataset: HFDataset) -> None:
        """Ensure the underlying dataset exposes the required columns.

        Raises:
            ValueError: If a required column is missing.
        """
        column_names = set(getattr(hf_dataset, "column_names", []) or [])
        missing = [c for c in cls.REQUIRED_COLUMNS if c not in column_names]
        if missing:
            msg = (
                f"FairFace dataset is missing required columns: {missing}. "
                f"Available columns: {sorted(column_names)}"
            )
            raise ValueError(msg)

    def _apply_transform(self, image: PILImage) -> torch.Tensor:
        """Apply the configured transform and return a tensor.

        Args:
            image: Source ``PIL.Image`` produced by the HF dataset.

        Returns:
            A ``torch.Tensor`` representing the (possibly augmented) image.
            When no transform is set, the tensor has shape ``(H, W, 3)``
            and dtype ``uint8``.
        """
        if self._transform is None:
            return torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())

        # First try Albumentations convention (image= kwarg returns dict).
        try:
            output = self._transform(image=np.asarray(image))
        except TypeError:
            # Fall back to torchvision-style positional call on the PIL image.
            transformed = self._transform(image)
            return self._coerce_to_tensor(transformed)

        if isinstance(output, dict) and "image" in output:
            return self._coerce_to_tensor(output["image"])
        return self._coerce_to_tensor(output)

    @staticmethod
    def _coerce_to_tensor(value: Any) -> torch.Tensor:  # noqa: ANN401
        """Best-effort conversion from common image types to ``torch.Tensor``.

        Args:
            value: Output of a transform; one of ``torch.Tensor``,
                ``numpy.ndarray``, or any object with ``__array__``.

        Returns:
            A ``torch.Tensor``.

        Raises:
            TypeError: If the value cannot be converted.
        """
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        try:
            return torch.from_numpy(np.asarray(value))
        except (TypeError, ValueError) as exc:
            msg = f"Cannot convert transform output of type {type(value).__name__} to tensor"
            raise TypeError(msg) from exc
