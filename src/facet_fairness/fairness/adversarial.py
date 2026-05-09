"""Adversarial debiasing for FairFace (Zhang, Lemoine, Mitchell, AIES 2018).

This module implements the in-processing fairness method known as
adversarial debiasing. The idea is elegant: train the main classifier
normally while simultaneously training a small adversarial network
that tries to predict the sensitive attribute from the same features.
A gradient reversal layer (GRL) inserted between the backbone and the
adversary causes the backbone to learn features that are simultaneously

- useful for the main task (gender prediction in our case), and
- uninformative about the sensitive attribute (race), as measured by
  the adversary's degraded performance.

The strength of the adversarial signal is controlled by ``lambda_adv``:
zero recovers the standard baseline; large values push hard for
race-invariant features at potential cost to task accuracy.

References:
    Ganin, Y., and Lempitsky, V. (2015). Unsupervised domain adaptation
        by backpropagation. ICML.  (origin of GRL)
    Zhang, B. H., Lemoine, B., and Mitchell, M. (2018). Mitigating
        unwanted biases with adversarial learning. AIES.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import nn
from torch.autograd import Function

from facet_fairness.data.schema import NUM_RACE_CLASSES
from facet_fairness.models.heads import HeadOutput  # noqa: TC001 -- runtime cast
from facet_fairness.models.mobilenet import (
    MOBILENET_V3_LARGE_HEAD_FEATURES,
    MobileNetV3FairFace,
    build_baseline_model,
)


class _GradientReversalFunction(Function):  # type: ignore[misc]
    """Custom autograd op: identity forward, scaled-negation backward.

    During forward propagation, the layer is a no-op (the input passes
    through unchanged). During backward propagation, the gradient is
    multiplied by ``-lambda_``, so that gradient descent on the
    downstream loss becomes gradient ascent for the upstream module.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        input_tensor: torch.Tensor,
        lambda_: float,
    ) -> torch.Tensor:
        """Save lambda for the backward pass and return the input."""
        ctx.lambda_ = lambda_
        return input_tensor.view_as(input_tensor)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        """Reverse and scale the gradient with respect to the input."""
        return -ctx.lambda_ * grad_output, None


class GradientReversal(nn.Module):  # type: ignore[misc]
    """Module wrapper around :class:`_GradientReversalFunction`.

    Args:
        lambda_: Scaling factor applied to the negated gradient. Use
            ``0.0`` to disable the adversarial signal (equivalent to
            cutting the gradient between adversary and backbone).
    """

    def __init__(self, lambda_: float = 1.0) -> None:
        """Build the GRL with a configurable scaling factor."""
        super().__init__()
        if lambda_ < 0.0:
            msg = f"lambda_ must be non-negative, got {lambda_}."
            raise ValueError(msg)
        self.lambda_: float = float(lambda_)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply gradient reversal (identity in forward)."""
        return cast(
            "torch.Tensor",
            _GradientReversalFunction.apply(x, self.lambda_),  # type: ignore[no-untyped-call]
        )

    def set_lambda(self, lambda_: float) -> None:
        """Update lambda at run time (useful for warmup schedules)."""
        if lambda_ < 0.0:
            msg = f"lambda_ must be non-negative, got {lambda_}."
            raise ValueError(msg)
        self.lambda_ = float(lambda_)


class AdversarialHead(nn.Module):  # type: ignore[misc]
    """Small classifier predicting the sensitive attribute from features.

    Two-layer MLP: linear -> ReLU -> dropout -> linear. Kept deliberately
    small so that the genuine debiasing pressure comes from the GRL,
    not from a fragile under-powered adversary.

    Args:
        in_features: Dimensionality of the backbone feature vector.
        num_classes: Number of sensitive-attribute classes.
        hidden: Width of the hidden layer.
        dropout: Dropout probability after the hidden activation.
    """

    def __init__(
        self,
        *,
        in_features: int,
        num_classes: int = NUM_RACE_CLASSES,
        hidden: int = 256,
        dropout: float = 0.2,
    ) -> None:
        """Build the adversarial classifier head."""
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Project features to per-class logits."""
        x = self.fc1(features)
        x = self.act(x)
        x = self.dropout(x)
        return cast("torch.Tensor", self.fc2(x))


@dataclass(frozen=True, slots=True)
class AdversarialOutput:
    """Container for the dual outputs of the adversarial baseline.

    Attributes:
        task: :class:`HeadOutput` from the main task head (race / gender / age).
        adv_logits: ``(B, NUM_RACE_CLASSES)`` adversarial race logits.
    """

    task: HeadOutput
    adv_logits: torch.Tensor


class AdversarialBaseline(nn.Module):  # type: ignore[misc]
    """MobileNetV3 baseline augmented with a GRL + adversarial race head.

    The model exposes both the main multi-task logits (for the task
    loss) and the adversarial race logits (for the adversarial loss).
    The GRL between the shared features and the adversary causes the
    backbone to learn race-invariant features when both losses are
    minimized jointly.

    Args:
        pretrained: If ``True``, load ImageNet-pretrained weights.
        freeze_backbone: If ``True``, freeze the backbone (rare for
            adversarial training).
        head_dropout: Dropout in the main UnifiedHead.
        adv_hidden: Hidden width of the adversarial head.
        adv_dropout: Dropout in the adversarial head.
        lambda_adv: GRL scaling factor.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        head_dropout: float = 0.2,
        adv_hidden: int = 256,
        adv_dropout: float = 0.2,
        lambda_adv: float = 1.0,
    ) -> None:
        """Build the dual-headed model."""
        super().__init__()
        self.base: MobileNetV3FairFace = build_baseline_model(
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            head_dropout=head_dropout,
        )
        self.grl = GradientReversal(lambda_=lambda_adv)
        self.adv_head = AdversarialHead(
            in_features=MOBILENET_V3_LARGE_HEAD_FEATURES,
            num_classes=NUM_RACE_CLASSES,
            hidden=adv_hidden,
            dropout=adv_dropout,
        )

    def forward(self, images: torch.Tensor) -> AdversarialOutput:
        """Run a forward pass and return main + adversarial outputs."""
        x = self.base.features(images)
        x = self.base.avgpool(x)
        x = torch.flatten(x, 1)
        features = self.base.classifier_pre(x)

        task_out = cast("HeadOutput", self.base.head(features))
        adv_in = self.grl(features)
        adv_logits = self.adv_head(adv_in)

        return AdversarialOutput(task=task_out, adv_logits=adv_logits)

    def set_lambda_adv(self, lambda_: float) -> None:
        """Update the GRL strength (useful for warmup schedules)."""
        self.grl.set_lambda(lambda_)


def build_adversarial_baseline(
    *,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    head_dropout: float = 0.2,
    adv_hidden: int = 256,
    adv_dropout: float = 0.2,
    lambda_adv: float = 1.0,
) -> AdversarialBaseline:
    """Factory for :class:`AdversarialBaseline`.

    Args:
        pretrained: Load ImageNet-pretrained backbone weights.
        freeze_backbone: Freeze the backbone (rare for adversarial training).
        head_dropout: Dropout in the main UnifiedHead.
        adv_hidden: Hidden width of the adversarial head.
        adv_dropout: Dropout in the adversarial head.
        lambda_adv: GRL scaling factor.

    Returns:
        An :class:`AdversarialBaseline` ready for joint training.
    """
    return AdversarialBaseline(
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        head_dropout=head_dropout,
        adv_hidden=adv_hidden,
        adv_dropout=adv_dropout,
        lambda_adv=lambda_adv,
    )
