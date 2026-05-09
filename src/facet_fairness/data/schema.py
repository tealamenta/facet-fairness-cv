"""Type definitions and label mappings for the FairFace dataset.

This module is the single source of truth for all FairFace-related types,
label-to-name mappings, and the unified-head output structure. Following
Karkkainen and Joo (WACV 2021), the model produces 18 logits split as
``[race | gender | age]``.

References:
    Karkkainen, K., and Joo, J. (2021). FairFace: Face Attribute Dataset
    for Balanced Race, Gender, and Age for Bias Measurement and Mitigation.
    WACV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypedDict

import torch  # noqa: TC002 -- used at runtime in UnifiedHeadOutput methods

# ----------------------------------------------------------------------------
# Class counts -- the unified head outputs 18 logits in this fixed order.
# ----------------------------------------------------------------------------
NUM_RACE_CLASSES: Final[int] = 7
NUM_GENDER_CLASSES: Final[int] = 2
NUM_AGE_CLASSES: Final[int] = 9
NUM_OUTPUT_LOGITS: Final[int] = NUM_RACE_CLASSES + NUM_GENDER_CLASSES + NUM_AGE_CLASSES

# Slice indices into the 18-dim output vector.
RACE_SLICE: Final[slice] = slice(0, NUM_RACE_CLASSES)
GENDER_SLICE: Final[slice] = slice(NUM_RACE_CLASSES, NUM_RACE_CLASSES + NUM_GENDER_CLASSES)
AGE_SLICE: Final[slice] = slice(NUM_RACE_CLASSES + NUM_GENDER_CLASSES, NUM_OUTPUT_LOGITS)

# ----------------------------------------------------------------------------
# Label-name mappings (canonical order from the FairFace paper).
# ----------------------------------------------------------------------------
RACE_LABELS: Final[tuple[str, ...]] = (
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
)

GENDER_LABELS: Final[tuple[str, ...]] = ("Male", "Female")

AGE_LABELS: Final[tuple[str, ...]] = (
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "more than 70",
)

# Reverse lookups (name -> integer label).
RACE_NAME_TO_ID: Final[dict[str, int]] = {name: i for i, name in enumerate(RACE_LABELS)}
GENDER_NAME_TO_ID: Final[dict[str, int]] = {name: i for i, name in enumerate(GENDER_LABELS)}
AGE_NAME_TO_ID: Final[dict[str, int]] = {name: i for i, name in enumerate(AGE_LABELS)}


# ----------------------------------------------------------------------------
# Sample / batch type definitions (TypedDicts give static-checked dict access).
# ----------------------------------------------------------------------------
class FairFaceSample(TypedDict):
    """Single dataset sample produced by ``FairFaceDataset.__getitem__``.

    Keys:
        image: ``Tensor`` of shape ``(3, H, W)`` after transforms.
        race: ``Tensor`` scalar, integer in ``[0, 7)``.
        gender: ``Tensor`` scalar, integer in ``[0, 2)``.
        age: ``Tensor`` scalar, integer in ``[0, 9)``.
        index: ``Tensor`` scalar, original dataset index (for debugging).
    """

    image: torch.Tensor
    race: torch.Tensor
    gender: torch.Tensor
    age: torch.Tensor
    index: torch.Tensor


class FairFaceBatch(TypedDict):
    """Batched samples produced by the DataLoader (collate_fn output).

    Keys:
        image: ``Tensor`` of shape ``(B, 3, H, W)``.
        race: ``Tensor`` of shape ``(B,)``, dtype long.
        gender: ``Tensor`` of shape ``(B,)``, dtype long.
        age: ``Tensor`` of shape ``(B,)``, dtype long.
        index: ``Tensor`` of shape ``(B,)``, dtype long.
    """

    image: torch.Tensor
    race: torch.Tensor
    gender: torch.Tensor
    age: torch.Tensor
    index: torch.Tensor


@dataclass(frozen=True, slots=True)
class UnifiedHeadOutput:
    """Structured view over the 18-dim unified-head logits.

    Attributes:
        race_logits: ``(B, 7)`` raw logits for the race head.
        gender_logits: ``(B, 2)`` raw logits for the gender head.
        age_logits: ``(B, 9)`` raw logits for the age head.
        all_logits: Original ``(B, 18)`` tensor for backward compatibility.
    """

    race_logits: torch.Tensor
    gender_logits: torch.Tensor
    age_logits: torch.Tensor
    all_logits: torch.Tensor

    @classmethod
    def from_logits(cls, logits: torch.Tensor) -> UnifiedHeadOutput:
        """Build a structured output from the raw 18-dim logits tensor.

        Args:
            logits: ``Tensor`` of shape ``(B, 18)``.

        Returns:
            A new ``UnifiedHeadOutput`` instance.

        Raises:
            ValueError: If ``logits`` does not have 18 features in its last
                dimension.
        """
        if logits.shape[-1] != NUM_OUTPUT_LOGITS:
            msg = f"Expected last dimension of size {NUM_OUTPUT_LOGITS}, " f"got {logits.shape[-1]}"
            raise ValueError(msg)
        return cls(
            race_logits=logits[..., RACE_SLICE],
            gender_logits=logits[..., GENDER_SLICE],
            age_logits=logits[..., AGE_SLICE],
            all_logits=logits,
        )
