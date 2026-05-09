"""Multi-task loss for FairFace classification.

This module defines :class:`MultiTaskLoss`, the optimisation objective
used to train every model in the project: a weighted sum of three
cross-entropy terms (race, gender, age). The class is deliberately
plain ``nn.Module`` so that downstream extensions (adversarial heads,
reweighting on a per-cell basis, etc.) compose naturally without
disturbing the baseline training code.

Two reweighting mechanisms are supported and orthogonal to each other:

1. **Per-task weights** (``race_weight``, ``gender_weight``, ``age_weight``):
   scale the contribution of each task to the total loss.
2. **Per-class weights** (``class_weights``): standard ``nn.CrossEntropyLoss``
   class weights, one tensor per task, addressing within-task imbalance
   (e.g. the long-tail age distribution observed in the EDA).

References:
    Buolamwini, J., and Gebru, T. (2018). Gender Shades: Intersectional
    Accuracy Disparities in Commercial Gender Classification. FAT*.
    Caruana, R. (1997). Multitask Learning. Machine Learning 28(1).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class LossOutput:
    """Container for the four per-task loss tensors.

    Attributes:
        total: Weighted sum used for backpropagation.
        race: Per-task race cross-entropy (unweighted by task weight).
        gender: Per-task gender cross-entropy.
        age: Per-task age cross-entropy.
    """

    total: torch.Tensor
    race: torch.Tensor
    gender: torch.Tensor
    age: torch.Tensor

    def detach_to_dict(self) -> dict[str, float]:
        """Return a CPU-detached dict of scalar floats for logging."""
        return {
            "total": float(self.total.detach().cpu().item()),
            "race": float(self.race.detach().cpu().item()),
            "gender": float(self.gender.detach().cpu().item()),
            "age": float(self.age.detach().cpu().item()),
        }


@dataclass(frozen=True, slots=True)
class TaskClassWeights:
    """Optional per-class weights for each task's cross-entropy.

    Attributes:
        race: Tensor of shape ``(7,)`` or ``None``.
        gender: Tensor of shape ``(2,)`` or ``None``.
        age: Tensor of shape ``(9,)`` or ``None``.
    """

    race: torch.Tensor | None = None
    gender: torch.Tensor | None = None
    age: torch.Tensor | None = None


class MultiTaskLoss(nn.Module):  # type: ignore[misc]
    """Weighted sum of race / gender / age cross-entropies.

    The ``forward`` signature decouples the call site from the model's
    output container: it accepts the three logit tensors directly,
    making the loss reusable from any architecture (baseline, fairness
    variants, ablations).

    Args:
        race_weight: Positive multiplier on the race CE term.
        gender_weight: Positive multiplier on the gender CE term.
        age_weight: Positive multiplier on the age CE term.
        class_weights: Optional :class:`TaskClassWeights` providing
            per-class weights for each task.
        label_smoothing: Optional label smoothing applied to all three
            cross-entropies (default 0.0, i.e. no smoothing).
    """

    def __init__(
        self,
        *,
        race_weight: float = 1.0,
        gender_weight: float = 1.0,
        age_weight: float = 1.0,
        class_weights: TaskClassWeights | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        """Build the loss; see class docstring for argument details."""
        super().__init__()
        for name, value in (
            ("race_weight", race_weight),
            ("gender_weight", gender_weight),
            ("age_weight", age_weight),
        ):
            if value < 0:
                msg = f"{name} must be non-negative, got {value}."
                raise ValueError(msg)
        if not 0.0 <= label_smoothing < 1.0:
            msg = f"label_smoothing must lie in [0, 1), got {label_smoothing}."
            raise ValueError(msg)

        self.race_weight: float = float(race_weight)
        self.gender_weight: float = float(gender_weight)
        self.age_weight: float = float(age_weight)

        cw = class_weights or TaskClassWeights()
        self.race_ce = nn.CrossEntropyLoss(weight=cw.race, label_smoothing=label_smoothing)
        self.gender_ce = nn.CrossEntropyLoss(weight=cw.gender, label_smoothing=label_smoothing)
        self.age_ce = nn.CrossEntropyLoss(weight=cw.age, label_smoothing=label_smoothing)

    def _weighted_ce(
        self,
        ce: nn.CrossEntropyLoss,
        logits: torch.Tensor,
        labels: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute a per-sample CE and reduce to a weighted mean.

        We construct a fresh ``nn.CrossEntropyLoss`` instance with the
        same class weights and label smoothing as ``ce`` but with
        ``reduction="none"``, so that we get a ``(B,)`` tensor of
        per-sample losses. The weighted mean is then
        ``sum(w_i * l_i) / sum(w_i)`` to keep the loss scale comparable
        to the unweighted case.
        """
        per_sample_ce = nn.functional.cross_entropy(
            logits,
            labels,
            weight=ce.weight,
            label_smoothing=ce.label_smoothing,
            reduction="none",
        )
        weights_sum = sample_weights.sum().clamp(min=1e-12)
        return (per_sample_ce * sample_weights).sum() / weights_sum

    def forward(
        self,
        *,
        race_logits: torch.Tensor,
        gender_logits: torch.Tensor,
        age_logits: torch.Tensor,
        race_labels: torch.Tensor,
        gender_labels: torch.Tensor,
        age_labels: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> LossOutput:
        """Compute the weighted multi-task loss.

        Args:
            race_logits: ``(B, 7)`` race logits.
            gender_logits: ``(B, 2)`` gender logits.
            age_logits: ``(B, 9)`` age logits.
            race_labels: ``(B,)`` long-tensor of race targets.
            gender_labels: ``(B,)`` long-tensor of gender targets.
            age_labels: ``(B,)`` long-tensor of age targets.
            sample_weights: Optional ``(B,)`` per-sample weights. When provided,
                each task's cross-entropy is computed per-sample and reduced
                as a weighted mean.

        Returns:
            A :class:`LossOutput` with the per-task and total losses.
        """
        if sample_weights is None:
            race = self.race_ce(race_logits, race_labels)
            gender = self.gender_ce(gender_logits, gender_labels)
            age = self.age_ce(age_logits, age_labels)
        else:
            race = self._weighted_ce(self.race_ce, race_logits, race_labels, sample_weights)
            gender = self._weighted_ce(self.gender_ce, gender_logits, gender_labels, sample_weights)
            age = self._weighted_ce(self.age_ce, age_logits, age_labels, sample_weights)
        total = self.race_weight * race + self.gender_weight * gender + self.age_weight * age
        return LossOutput(total=total, race=race, gender=gender, age=age)
