"""Unit tests for the inference primitive."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_OUTPUT_LOGITS,
    NUM_RACE_CLASSES,
)
from facet_fairness.evaluation.test_eval import InferenceResult, run_inference
from facet_fairness.models.heads import HeadOutput


class TinyModel(nn.Module):
    """Minimal model mapping flattened images to 18-dim unified logits."""

    def __init__(self, image_pixels: int = 12) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(image_pixels, NUM_OUTPUT_LOGITS)

    def forward(self, images: torch.Tensor) -> HeadOutput:
        unified = self.linear(self.flatten(images))
        return HeadOutput.from_unified(unified)


def _fake_batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    return {
        "image": torch.randn(batch_size, 3, 2, 2),
        "race": torch.randint(0, NUM_RACE_CLASSES, (batch_size,)),
        "gender": torch.randint(0, NUM_GENDER_CLASSES, (batch_size,)),
        "age": torch.randint(0, NUM_AGE_CLASSES, (batch_size,)),
    }


@pytest.fixture
def device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture
def model() -> TinyModel:
    torch.manual_seed(0)
    return TinyModel()


class TestRunInference:
    def test_returns_inference_result(self, model: TinyModel, device: torch.device) -> None:
        torch.manual_seed(1)
        loader = [_fake_batch(batch_size=4) for _ in range(3)]
        out = run_inference(model=model, dataloader=loader, device=device)
        assert isinstance(out, InferenceResult)

    def test_shapes_match_total_samples(self, model: TinyModel, device: torch.device) -> None:
        torch.manual_seed(2)
        loader = [_fake_batch(batch_size=4) for _ in range(3)]  # 12 samples total
        out = run_inference(model=model, dataloader=loader, device=device)
        assert out.n_samples == 12
        assert out.race_logits.shape == (12, NUM_RACE_CLASSES)
        assert out.gender_logits.shape == (12, NUM_GENDER_CLASSES)
        assert out.age_logits.shape == (12, NUM_AGE_CLASSES)
        assert out.race_labels.shape == (12,)
        assert out.gender_labels.shape == (12,)
        assert out.age_labels.shape == (12,)

    def test_labels_match_loader_input(self, model: TinyModel, device: torch.device) -> None:
        torch.manual_seed(3)
        b1 = _fake_batch(batch_size=4)
        b2 = _fake_batch(batch_size=2)
        loader = [b1, b2]
        out = run_inference(model=model, dataloader=loader, device=device)
        expected_race = torch.cat([b1["race"], b2["race"]])
        assert torch.equal(out.race_labels, expected_race)

    def test_no_gradient_updates(self, model: TinyModel, device: torch.device) -> None:
        weights_before = {k: v.clone() for k, v in model.state_dict().items()}
        loader = [_fake_batch() for _ in range(2)]
        run_inference(model=model, dataloader=loader, device=device)
        for k, v in model.state_dict().items():
            assert torch.equal(weights_before[k], v), f"weight {k} changed"


class TestProperties:
    def test_predictions_argmax(self, model: TinyModel, device: torch.device) -> None:
        torch.manual_seed(0)
        loader = [_fake_batch() for _ in range(2)]
        out = run_inference(model=model, dataloader=loader, device=device)
        assert torch.equal(out.race_predictions, out.race_logits.argmax(dim=1))
        assert torch.equal(out.gender_predictions, out.gender_logits.argmax(dim=1))
        assert torch.equal(out.age_predictions, out.age_logits.argmax(dim=1))

    def test_probabilities_sum_to_one(self, model: TinyModel, device: torch.device) -> None:
        torch.manual_seed(0)
        loader = [_fake_batch() for _ in range(2)]
        out = run_inference(model=model, dataloader=loader, device=device)
        for probs in (
            out.race_probabilities,
            out.gender_probabilities,
            out.age_probabilities,
        ):
            row_sums = probs.sum(dim=1)
            assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)
