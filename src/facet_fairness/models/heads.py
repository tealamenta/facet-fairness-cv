"""Classification heads for FairFace multi-task models.

The :class:`UnifiedHead` projects a feature vector to a single 18-dim
logit tensor that is split into three independent distributions:

- ``logits[..., 0:7]``  -> race  (7 classes)
- ``logits[..., 7:9]``  -> gender (2 classes)
- ``logits[..., 9:18]`` -> age   (9 classes)

This layout follows Karkkainen and Joo (WACV 2021), enabling a single
forward pass and cross-task feature sharing while preserving per-task
softmax independence.

References:
    Karkkainen, K., and Joo, J. (2021). FairFace: Face Attribute
    Dataset for Balanced Race, Gender, and Age for Bias Measurement
    and Mitigation. WACV.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from facet_fairness.data.schema import (
    AGE_SLICE,
    GENDER_SLICE,
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_OUTPUT_LOGITS,
    NUM_RACE_CLASSES,
    RACE_SLICE,
)


@dataclass(frozen=True, slots=True)
class HeadOutput:
    """Container for the three per-task logit tensors.

    Attributes:
        race: Logits of shape ``(B, 7)``.
        gender: Logits of shape ``(B, 2)``.
        age: Logits of shape ``(B, 9)``.
        unified: The full ``(B, 18)`` logit tensor (for in-place ops).
    """

    race: torch.Tensor
    gender: torch.Tensor
    age: torch.Tensor
    unified: torch.Tensor

    @classmethod
    def from_unified(cls, logits: torch.Tensor) -> HeadOutput:
        """Split a unified ``(B, 18)`` tensor into per-task logits.

        Args:
            logits: Unified logit tensor of shape ``(B, 18)``.

        Returns:
            A populated :class:`HeadOutput`.

        Raises:
            ValueError: If the last dimension is not equal to 18.
        """
        if logits.shape[-1] != NUM_OUTPUT_LOGITS:
            msg = (
                f"Unified logits must have last dim {NUM_OUTPUT_LOGITS}, "
                f"got shape {tuple(logits.shape)}."
            )
            raise ValueError(msg)
        return cls(
            race=logits[..., RACE_SLICE],
            gender=logits[..., GENDER_SLICE],
            age=logits[..., AGE_SLICE],
            unified=logits,
        )


class UnifiedHead(nn.Module):  # type: ignore[misc]
    """Linear projection from features to the 18-dim unified logit space.

    The head is intentionally simple (a single ``nn.Linear``) so that the
    inductive bias comes from the backbone and the loss, not from a deep
    classifier on top of frozen features. A dropout layer is included
    before the linear projection for regularization.

    Args:
        in_features: Dimensionality of the backbone feature vector.
            For MobileNetV3-Large this is 960.
        dropout: Probability of zeroing each feature in the dropout layer.
    """

    def __init__(self, in_features: int, *, dropout: float = 0.2) -> None:
        """Initialize the head; see class docstring for argument details."""
        super().__init__()
        if in_features <= 0:
            msg = f"in_features must be strictly positive, got {in_features}."
            raise ValueError(msg)
        if not 0.0 <= dropout < 1.0:
            msg = f"dropout must lie in [0, 1), got {dropout}."
            raise ValueError(msg)

        self.in_features: int = in_features
        self.out_features: int = NUM_OUTPUT_LOGITS
        self.dropout = nn.Dropout(p=dropout)
        self.linear = nn.Linear(in_features, NUM_OUTPUT_LOGITS)

    def forward(self, features: torch.Tensor) -> HeadOutput:
        """Project features and split into per-task logits.

        Args:
            features: Tensor of shape ``(B, in_features)`` returned by
                the backbone.

        Returns:
            A :class:`HeadOutput` with race / gender / age logits.

        Raises:
            ValueError: If the last dimension of ``features`` does not
                match ``self.in_features``.
        """
        if features.shape[-1] != self.in_features:
            msg = (
                f"features last dim {features.shape[-1]} does not match "
                f"in_features {self.in_features}."
            )
            raise ValueError(msg)

        unified = self.linear(self.dropout(features))
        return HeadOutput.from_unified(unified)


def num_classes_per_task() -> dict[str, int]:
    """Return ``{task_name: num_classes}`` for the three FairFace tasks.

    Returns:
        A mapping including ``"race"``, ``"gender"``, and ``"age"``.
    """
    return {
        "race": NUM_RACE_CLASSES,
        "gender": NUM_GENDER_CLASSES,
        "age": NUM_AGE_CLASSES,
    }
