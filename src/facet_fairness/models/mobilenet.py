"""MobileNetV3-Large baseline for FairFace multi-task classification.

This module assembles the project's reference model: a MobileNetV3-Large
backbone pretrained on ImageNet, with the final ImageNet classifier
replaced by the project :class:`UnifiedHead`. The model returns a
:class:`HeadOutput` dataclass on every forward pass, ready to be fed
to the multi-task loss.

Two operating modes are supported via the ``freeze_backbone`` flag:
    * ``True``  -- only the new head is trainable (linear probing).
                   Useful for Stage 1 debugging and when MobileNet
                   features are sufficient on their own.
    * ``False`` -- end-to-end fine-tuning (default).

References:
    Howard, A. et al. (2019). Searching for MobileNetV3. ICCV.
    Karkkainen, K., and Joo, J. (2021). FairFace. WACV.
    TrustSkin (2025). Robust face attribute classification under
        demographic shift. (cited as a contemporary reference for
        choosing MobileNetV3 on face tasks.)
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torchvision.models import mobilenet_v3_large
from torchvision.models.mobilenet import MobileNet_V3_Large_Weights

from facet_fairness.models.heads import HeadOutput, UnifiedHead

# Dimensionality at the boundary between MobileNetV3-Large's penultimate
# Linear (960 -> 1280) and the original ImageNet classifier head.
MOBILENET_V3_LARGE_HEAD_FEATURES: int = 1280


class MobileNetV3FairFace(nn.Module):  # type: ignore[misc]
    """MobileNetV3-Large backbone with a project :class:`UnifiedHead`.

    The original ``classifier`` of ``mobilenet_v3_large`` is a 4-layer
    sequential ``[Linear(960, 1280), Hardswish, Dropout, Linear(1280, 1000)]``.
    We keep the first three layers (which project 960 -> 1280 with the
    Hardswish non-linearity and dropout regularization) and append our
    :class:`UnifiedHead` projecting 1280 -> 18 logits.

    Args:
        pretrained: If ``True``, load ImageNet1K_V2 pretrained weights.
        freeze_backbone: If ``True``, set ``requires_grad=False`` on
            every parameter except those of :class:`UnifiedHead`.
        head_dropout: Dropout probability applied inside the
            :class:`UnifiedHead`.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        head_dropout: float = 0.2,
    ) -> None:
        """Build the model; see class docstring for argument details."""
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = mobilenet_v3_large(weights=weights)

        # Keep features + avgpool, then the first three classifier layers
        # (960 -> 1280, Hardswish, Dropout). Drop the final Linear(1280, 1000)
        # used for ImageNet, replace with UnifiedHead.
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier_pre = nn.Sequential(*list(backbone.classifier.children())[:-1])

        self.head = UnifiedHead(
            in_features=MOBILENET_V3_LARGE_HEAD_FEATURES,
            dropout=head_dropout,
        )

        if freeze_backbone:
            self._freeze_all_but_head()

    def forward(self, images: torch.Tensor) -> HeadOutput:
        """Run a forward pass and return per-task logits.

        Args:
            images: Tensor of shape ``(B, 3, H, W)``, normalized with
                ImageNet statistics.

        Returns:
            A :class:`HeadOutput` with race / gender / age logits.
        """
        x = self.features(images)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier_pre(x)
        return cast("HeadOutput", self.head(x))

    def num_trainable_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_total_parameters(self) -> int:
        """Return the total number of parameters (trainable or not)."""
        return sum(p.numel() for p in self.parameters())

    def _freeze_all_but_head(self) -> None:
        """Freeze every backbone parameter; keep ``self.head`` trainable."""
        for module in (self.features, self.avgpool, self.classifier_pre):
            for param in module.parameters():
                param.requires_grad = False


def build_baseline_model(
    *,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    head_dropout: float = 0.2,
) -> MobileNetV3FairFace:
    """Factory for the project baseline model.

    This thin wrapper exists so that Hydra configs can target a single
    function name regardless of architectural changes. Down the line,
    swapping MobileNet for ResNet or a vision transformer requires only
    a new factory and a Hydra group entry, not a refactor of the
    training scripts.

    Args:
        pretrained: If ``True``, load ImageNet1K_V2 pretrained weights.
        freeze_backbone: If ``True``, freeze every backbone parameter.
        head_dropout: Dropout probability applied inside the head.

    Returns:
        A :class:`MobileNetV3FairFace` ready for training or inference.
    """
    return MobileNetV3FairFace(
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        head_dropout=head_dropout,
    )
