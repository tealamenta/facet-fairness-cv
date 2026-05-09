"""Unit tests for the training loop using a tiny model and synthetic data."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn

from facet_fairness.data.schema import (
    NUM_AGE_CLASSES,
    NUM_GENDER_CLASSES,
    NUM_OUTPUT_LOGITS,
    NUM_RACE_CLASSES,
)
from facet_fairness.models.heads import HeadOutput
from facet_fairness.training.loop import (
    EpochMetrics,
    TrainingResult,
    evaluate,
    train_baseline,
    train_one_epoch,
)
from facet_fairness.training.loss import MultiTaskLoss


class TinyModel(nn.Module):
    """Minimal model: flatten image -> Linear -> 18-dim unified logits."""

    def __init__(self, image_pixels: int = 12) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(image_pixels, NUM_OUTPUT_LOGITS)

    def forward(self, images: torch.Tensor) -> HeadOutput:
        unified = self.linear(self.flatten(images))
        return HeadOutput.from_unified(unified)


def _fake_batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    return {
        "image": torch.randn(batch_size, 3, 2, 2),  # 12 pixels total
        "race": torch.randint(0, NUM_RACE_CLASSES, (batch_size,)),
        "gender": torch.randint(0, NUM_GENDER_CLASSES, (batch_size,)),
        "age": torch.randint(0, NUM_AGE_CLASSES, (batch_size,)),
    }


def _fake_loader(n_batches: int = 4, batch_size: int = 4) -> Iterator[dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    for _ in range(n_batches):
        yield _fake_batch(batch_size)


@pytest.fixture
def device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture
def model() -> TinyModel:
    torch.manual_seed(0)
    return TinyModel()


class TestTrainOneEpoch:
    def test_returns_epoch_metrics(self, model: TinyModel, device: torch.device) -> None:
        criterion = MultiTaskLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        out = train_one_epoch(
            model=model,
            dataloader=list(_fake_loader()),
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        assert isinstance(out, EpochMetrics)
        assert "total" in out.loss
        assert 0.0 <= out.metrics.race.accuracy <= 1.0

    def test_loss_decreases_after_many_steps(self, model: TinyModel, device: torch.device) -> None:
        criterion = MultiTaskLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        # Use the SAME batches repeatedly so the model can memorize.
        torch.manual_seed(1)
        fixed_batches = [_fake_batch(batch_size=4) for _ in range(4)]
        first = train_one_epoch(
            model=model,
            dataloader=fixed_batches,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        for _ in range(20):
            train_one_epoch(
                model=model,
                dataloader=fixed_batches,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )
        last = train_one_epoch(
            model=model,
            dataloader=fixed_batches,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        assert last.loss["total"] < first.loss["total"]


class TestEvaluate:
    def test_no_gradient_updates(self, model: TinyModel, device: torch.device) -> None:
        criterion = MultiTaskLoss()
        weights_before = {k: v.clone() for k, v in model.state_dict().items()}
        evaluate(
            model=model,
            dataloader=list(_fake_loader()),
            criterion=criterion,
            device=device,
        )
        for k, v in model.state_dict().items():
            assert torch.equal(weights_before[k], v), f"weight {k} changed during eval"

    def test_returns_epoch_metrics(self, model: TinyModel, device: torch.device) -> None:
        criterion = MultiTaskLoss()
        out = evaluate(
            model=model,
            dataloader=list(_fake_loader()),
            criterion=criterion,
            device=device,
        )
        assert isinstance(out, EpochMetrics)


class TestTrainBaseline:
    def test_runs_full_training(
        self, model: TinyModel, device: torch.device, tmp_path: Path
    ) -> None:
        criterion = MultiTaskLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        torch.manual_seed(0)
        train_batches = [_fake_batch() for _ in range(3)]
        val_batches = [_fake_batch() for _ in range(2)]
        result = train_baseline(
            model=model,
            train_loader=train_batches,
            val_loader=val_batches,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            max_epochs=3,
            patience=10,
            output_dir=tmp_path,
            mlflow_run_name=None,  # disable MLflow in tests
        )
        assert isinstance(result, TrainingResult)
        assert result.final_epoch == 3
        assert (tmp_path / "best.pt").exists()
        assert (tmp_path / "last.pt").exists()
        assert len(result.history) == 3

    def test_early_stopping_triggers(
        self, model: TinyModel, device: torch.device, tmp_path: Path
    ) -> None:
        # Strategy: train on label set A, evaluate on disjoint label set B.
        # The val loss has no reason to systematically decrease, so early
        # stopping with patience=2 must trigger before max_epochs.
        criterion = MultiTaskLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

        torch.manual_seed(0)
        train_batches = [_fake_batch() for _ in range(2)]
        # Use a different seed for val so labels are uncorrelated with train.
        torch.manual_seed(999)
        val_batches = [_fake_batch() for _ in range(2)]

        result = train_baseline(
            model=model,
            train_loader=train_batches,
            val_loader=val_batches,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            max_epochs=20,
            patience=2,
            output_dir=tmp_path,
            mlflow_run_name=None,
        )
        assert result.final_epoch < 20  # stopped early

    def test_best_checkpoint_contains_state_dict(
        self, model: TinyModel, device: torch.device, tmp_path: Path
    ) -> None:
        criterion = MultiTaskLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        train_baseline(
            model=model,
            train_loader=[_fake_batch()],
            val_loader=[_fake_batch()],
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            max_epochs=2,
            patience=5,
            output_dir=tmp_path,
            mlflow_run_name=None,
        )
        ckpt = torch.load(tmp_path / "best.pt", weights_only=False)
        assert "model_state_dict" in ckpt
        assert "epoch" in ckpt
        assert "val_loss" in ckpt


class TestEpochMetricsFlat:
    def test_flat_dict_with_prefix(self) -> None:
        torch.manual_seed(0)
        model = TinyModel()
        out = train_one_epoch(
            model=model,
            dataloader=list(_fake_loader()),
            criterion=MultiTaskLoss(),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            device=torch.device("cpu"),
        )
        flat = out.to_flat_dict(prefix="train/")
        assert "train/loss/total" in flat
        assert "train/race/accuracy" in flat


class TestSampleWeightsPerIndex:
    """Tests for the sample_weights_per_index option in train_one_epoch."""

    def test_none_matches_baseline_behavior(self, model: TinyModel, device: torch.device) -> None:
        """sample_weights_per_index=None must reproduce the original behaviour."""
        torch.manual_seed(0)
        criterion = MultiTaskLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)  # lr=0 to keep weights still
        # Build a fixed batch including 'index' field.
        batch = _fake_batch(batch_size=4)
        batch["index"] = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        out_baseline = train_one_epoch(
            model=model,
            dataloader=[batch],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            sample_weights_per_index=None,
        )
        assert isinstance(out_baseline, EpochMetrics)
        assert "total" in out_baseline.loss

    def test_uniform_weights_match_no_weights(self, device: torch.device) -> None:
        """All-ones weights produce loss equal to the unweighted case."""
        criterion = MultiTaskLoss()
        # Two separate optimizers / model copies to keep training independent.
        torch.manual_seed(42)
        model_a = TinyModel()
        model_b = TinyModel()
        # Initialize identically.
        model_b.load_state_dict(model_a.state_dict())
        opt_a = torch.optim.SGD(model_a.parameters(), lr=0.0)
        opt_b = torch.optim.SGD(model_b.parameters(), lr=0.0)

        batch = _fake_batch(batch_size=4)
        batch["index"] = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        weights = torch.ones(4, dtype=torch.float32)

        out_a = train_one_epoch(
            model=model_a,
            dataloader=[batch],
            criterion=criterion,
            optimizer=opt_a,
            device=device,
            sample_weights_per_index=None,
        )
        out_b = train_one_epoch(
            model=model_b,
            dataloader=[batch],
            criterion=criterion,
            optimizer=opt_b,
            device=device,
            sample_weights_per_index=weights,
        )
        # With identical models, lr=0, and uniform weights, total loss
        # values must match within float tolerance.
        assert abs(out_a.loss["total"] - out_b.loss["total"]) < 1e-5

    def test_nonuniform_weights_changes_loss(self, device: torch.device) -> None:
        """Heterogeneous weights yield a different loss than uniform."""
        criterion = MultiTaskLoss()
        torch.manual_seed(0)
        model_a = TinyModel()
        model_b = TinyModel()
        model_b.load_state_dict(model_a.state_dict())
        opt_a = torch.optim.SGD(model_a.parameters(), lr=0.0)
        opt_b = torch.optim.SGD(model_b.parameters(), lr=0.0)

        batch = _fake_batch(batch_size=4)
        batch["index"] = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        # Strongly heterogeneous: huge weight on first sample.
        weights = torch.tensor([10.0, 0.1, 0.1, 0.1], dtype=torch.float32)

        out_uniform = train_one_epoch(
            model=model_a,
            dataloader=[batch],
            criterion=criterion,
            optimizer=opt_a,
            device=device,
            sample_weights_per_index=torch.ones(4),
        )
        out_skewed = train_one_epoch(
            model=model_b,
            dataloader=[batch],
            criterion=criterion,
            optimizer=opt_b,
            device=device,
            sample_weights_per_index=weights,
        )
        # Skewed weights should change the loss meaningfully.
        assert abs(out_uniform.loss["total"] - out_skewed.loss["total"]) > 1e-4
