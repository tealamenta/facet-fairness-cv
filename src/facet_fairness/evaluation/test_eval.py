"""Forward pass on a test loader and collect predictions/labels.

This module provides :func:`run_inference`, the foundational primitive
used by every evaluation script in the project. It returns a typed
container of CPU-resident tensors (predictions, true labels) that the
downstream metrics modules consume.

By collecting raw predictions rather than computing metrics on-the-fly,
we keep the pipeline modular: the same inference output feeds plain
classification metrics, per-group fairness metrics, bootstrap analyses,
and figure generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Raw forward-pass artefacts on a held-out loader.

    All tensors live on CPU and have ``len == n_samples``.

    Attributes:
        race_logits: ``(N, 7)`` raw race logits.
        gender_logits: ``(N, 2)`` raw gender logits.
        age_logits: ``(N, 9)`` raw age logits.
        race_labels: ``(N,)`` ground-truth race labels.
        gender_labels: ``(N,)`` ground-truth gender labels.
        age_labels: ``(N,)`` ground-truth age labels.
    """

    race_logits: torch.Tensor
    gender_logits: torch.Tensor
    age_logits: torch.Tensor
    race_labels: torch.Tensor
    gender_labels: torch.Tensor
    age_labels: torch.Tensor

    @property
    def n_samples(self) -> int:
        """Return the number of samples processed."""
        return int(self.race_labels.shape[0])

    @property
    def race_predictions(self) -> torch.Tensor:
        """``(N,)`` argmax race predictions."""
        return self.race_logits.argmax(dim=1)

    @property
    def gender_predictions(self) -> torch.Tensor:
        """``(N,)`` argmax gender predictions."""
        return self.gender_logits.argmax(dim=1)

    @property
    def age_predictions(self) -> torch.Tensor:
        """``(N,)`` argmax age predictions."""
        return self.age_logits.argmax(dim=1)

    @property
    def race_probabilities(self) -> torch.Tensor:
        """``(N, 7)`` softmax race probabilities (for AUC, calibration)."""
        return torch.softmax(self.race_logits, dim=1)

    @property
    def gender_probabilities(self) -> torch.Tensor:
        """``(N, 2)`` softmax gender probabilities."""
        return torch.softmax(self.gender_logits, dim=1)

    @property
    def age_probabilities(self) -> torch.Tensor:
        """``(N, 9)`` softmax age probabilities."""
        return torch.softmax(self.age_logits, dim=1)


def run_inference(
    *,
    model: torch.nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
) -> InferenceResult:
    """Run a no-grad forward pass and collect raw outputs.

    Args:
        model: A model returning a ``HeadOutput`` on forward; will be
            switched to eval mode inside.
        dataloader: Iterable of batches with keys ``image``, ``race``,
            ``gender``, ``age``.
        device: Compute device.

    Returns:
        A populated :class:`InferenceResult` with all logits and labels
        concatenated and moved to CPU.
    """
    model.eval()
    race_logits_chunks: list[torch.Tensor] = []
    gender_logits_chunks: list[torch.Tensor] = []
    age_logits_chunks: list[torch.Tensor] = []
    race_labels_chunks: list[torch.Tensor] = []
    gender_labels_chunks: list[torch.Tensor] = []
    age_labels_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch["image"].to(device, non_blocking=True)
            out = model(images)
            race_logits_chunks.append(out.race.cpu())
            gender_logits_chunks.append(out.gender.cpu())
            age_logits_chunks.append(out.age.cpu())
            race_labels_chunks.append(batch["race"].cpu())
            gender_labels_chunks.append(batch["gender"].cpu())
            age_labels_chunks.append(batch["age"].cpu())

            if (batch_idx + 1) % 50 == 0:
                logger.info("  inference batch {}", batch_idx + 1)

    return InferenceResult(
        race_logits=torch.cat(race_logits_chunks),
        gender_logits=torch.cat(gender_logits_chunks),
        age_logits=torch.cat(age_logits_chunks),
        race_labels=torch.cat(race_labels_chunks),
        gender_labels=torch.cat(gender_labels_chunks),
        age_labels=torch.cat(age_labels_chunks),
    )
