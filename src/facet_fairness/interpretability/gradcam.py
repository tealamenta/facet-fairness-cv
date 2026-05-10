"""Grad-CAM saliency extraction for FairFace classifiers (Phase 4.A).

Implements Grad-CAM (Selvaraju et al., ICCV 2017) on the MobileNetV3
backbone. Given a trained model and a target class, returns a 2D
heatmap highlighting the spatial regions most influential for that
prediction.

Reference:
    Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep
    Networks via Gradient-based Localization. ICCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from facet_fairness.models.heads import HeadOutput

_NORMALISATION_EPS: float = 1e-8
_EXPECTED_NCHW_NDIM: int = 4
_EXPECTED_CHW_NDIM: int = 3


@dataclass(frozen=True, slots=True)
class GradCAMResult:
    """Output of one Grad-CAM extraction.

    Attributes:
        heatmap: ``(H, W)`` numpy array in ``[0, 1]``.
        target_logit: Scalar logit for the target class on the input.
        target_class: Index of the explained class.
        target_task: One of ``"race"``, ``"gender"``, ``"age"``.
    """

    heatmap: np.ndarray[Any, Any]
    target_logit: float
    target_class: int
    target_task: str


class GradCAMExtractor:
    """Class-specific saliency map extractor via Grad-CAM."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        """Register forward and backward hooks on the target layer."""
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)  # type: ignore[arg-type]

    def _save_activations(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """Forward hook callback: store activations."""
        self._activations = output.detach()

    def _save_gradients(
        self,
        _module: nn.Module,
        _grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        """Backward hook callback: store gradients."""
        if grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def __call__(
        self,
        image: torch.Tensor,
        target_class: int,
        target_task: str = "gender",
    ) -> GradCAMResult:
        """Compute the Grad-CAM heatmap.

        Args:
            image: ``(1, 3, H, W)`` or ``(3, H, W)`` input tensor.
            target_class: Class index to explain.
            target_task: Task name (``"race"``, ``"gender"``, ``"age"``).

        Returns:
            A :class:`GradCAMResult`.

        Raises:
            ValueError: If ``target_task`` is not supported.
            RuntimeError: If hooks did not capture activations or gradients.
        """
        if target_task not in {"race", "gender", "age"}:
            msg = f"target_task must be race/gender/age, got {target_task!r}."
            raise ValueError(msg)

        self._activations = None
        self._gradients = None

        if image.dim() == _EXPECTED_CHW_NDIM:
            image = image.unsqueeze(0)
        image = image.requires_grad_(True)

        self.model.eval()
        with torch.set_grad_enabled(mode=True):
            head_out = self.model(image)
            target_logit_tensor = self._select_logit(
                head_out, target_task=target_task, target_class=target_class
            )
            self.model.zero_grad()
            target_logit_tensor.backward()  # type: ignore[no-untyped-call]

        if self._activations is None or self._gradients is None:
            msg = "Grad-CAM hooks did not capture activations or gradients."
            raise RuntimeError(msg)

        # Channel weights: GAP over spatial dims of the gradient.
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min < _NORMALISATION_EPS:
            heatmap = np.zeros_like(cam_np)
        else:
            heatmap = (cam_np - cam_min) / (cam_max - cam_min)

        return GradCAMResult(
            heatmap=heatmap,
            target_logit=float(target_logit_tensor.detach().cpu().item()),
            target_class=int(target_class),
            target_task=target_task,
        )

    @staticmethod
    def _select_logit(
        head_out: HeadOutput,
        *,
        target_task: str,
        target_class: int,
    ) -> torch.Tensor:
        """Return the (batch=1) scalar logit for (task, class)."""
        if target_task == "race":
            return head_out.race[0, target_class]
        if target_task == "gender":
            return head_out.gender[0, target_class]
        return head_out.age[0, target_class]
