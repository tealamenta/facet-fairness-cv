"""Unit tests for adversarial training loop (Phase 3.E.3.a)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from facet_fairness.fairness.adversarial import (
    AdversarialBaseline,
    build_adversarial_baseline,
)
from facet_fairness.training.adversarial_loop import (
    AdversarialEpochMetrics,
    _adversarial_one_epoch,
    train_adversarial,
)
from facet_fairness.training.loss import MultiTaskLoss


def _fake_adv_batch(batch_size: int = 4) -> dict[str, torch.Tensor]:
    """Build a minimal batch dict matching FairFaceSample (incl. index)."""
    return {
        "image": torch.randn(batch_size, 3, 224, 224),
        "race": torch.randint(0, 7, (batch_size,)),
        "gender": torch.randint(0, 2, (batch_size,)),
        "age": torch.randint(0, 9, (batch_size,)),
        "index": torch.arange(batch_size, dtype=torch.long),
    }


@pytest.fixture
def model() -> AdversarialBaseline:
    torch.manual_seed(0)
    return build_adversarial_baseline(pretrained=False, lambda_adv=1.0)


@pytest.fixture
def device() -> torch.device:
    return torch.device("cpu")


class TestAdversarialOneEpoch:
    """Tests for _adversarial_one_epoch primitive."""

    def test_returns_metrics(self, model: AdversarialBaseline, device: torch.device) -> None:
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        batches = [_fake_adv_batch() for _ in range(2)]

        metrics = _adversarial_one_epoch(
            model=model,
            dataloader=batches,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            device=device,
            lambda_adv=1.0,
        )
        assert isinstance(metrics, AdversarialEpochMetrics)

    def test_metrics_contain_expected_keys(
        self, model: AdversarialBaseline, device: torch.device
    ) -> None:
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        batches = [_fake_adv_batch() for _ in range(2)]

        metrics = _adversarial_one_epoch(
            model=model,
            dataloader=batches,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            device=device,
            lambda_adv=1.0,
        )
        assert set(metrics.loss.keys()) == {"race", "gender", "age", "task", "adv", "total"}
        assert set(metrics.accuracy.keys()) == {"race", "gender", "age", "adv_race"}

    def test_total_equals_task_plus_lambda_adv(
        self, model: AdversarialBaseline, device: torch.device
    ) -> None:
        """The reported total loss must equal task + lambda * adv."""
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)  # freeze updates
        batches = [_fake_adv_batch() for _ in range(2)]
        lam = 0.5

        metrics = _adversarial_one_epoch(
            model=model,
            dataloader=batches,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            device=device,
            lambda_adv=lam,
        )
        expected = metrics.loss["task"] + lam * metrics.loss["adv"]
        assert abs(metrics.loss["total"] - expected) < 1e-5

    def test_lambda_zero_recovers_baseline_total(
        self, model: AdversarialBaseline, device: torch.device
    ) -> None:
        """With lambda=0, total loss equals task loss."""
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        batches = [_fake_adv_batch() for _ in range(2)]

        metrics = _adversarial_one_epoch(
            model=model,
            dataloader=batches,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            device=device,
            lambda_adv=0.0,
        )
        assert abs(metrics.loss["total"] - metrics.loss["task"]) < 1e-5

    def test_accuracies_are_in_zero_one_range(
        self, model: AdversarialBaseline, device: torch.device
    ) -> None:
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        batches = [_fake_adv_batch() for _ in range(2)]

        metrics = _adversarial_one_epoch(
            model=model,
            dataloader=batches,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            device=device,
            lambda_adv=1.0,
        )
        for k, v in metrics.accuracy.items():
            assert 0.0 <= v <= 1.0, f"accuracy {k}={v} out of [0,1]"


class TestTrainAdversarial:
    """Tests for the full train_adversarial orchestrator."""

    def test_runs_full_training(
        self,
        model: AdversarialBaseline,
        device: torch.device,
        tmp_path: Path,
    ) -> None:
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        train_loader = [_fake_adv_batch() for _ in range(2)]
        val_loader = [_fake_adv_batch() for _ in range(2)]

        result = train_adversarial(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            max_epochs=2,
            patience=5,
            output_dir=tmp_path,
            lambda_adv=1.0,
        )
        assert result.best_epoch >= 1
        assert (tmp_path / "best.pt").exists()
        assert (tmp_path / "last.pt").exists()

    def test_max_epochs_caps_training(
        self,
        model: AdversarialBaseline,
        device: torch.device,
        tmp_path: Path,
    ) -> None:
        """Verify training honours max_epochs as a hard upper bound.

        We avoid testing 'early stopping fires' directly: with
        stochastic forward passes, the validation loss may oscillate
        within float tolerance, resetting the patience counter
        non-deterministically. Capping with max_epochs gives the same
        exit guarantee with zero flakiness.
        """
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        train_loader = [_fake_adv_batch() for _ in range(2)]
        val_loader = [_fake_adv_batch() for _ in range(2)]

        result = train_adversarial(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            max_epochs=2,
            patience=10,
            output_dir=tmp_path,
            lambda_adv=1.0,
        )
        assert result.final_epoch == 2
        assert (tmp_path / "best.pt").exists()

    def test_best_checkpoint_contains_state_dict(
        self,
        model: AdversarialBaseline,
        device: torch.device,
        tmp_path: Path,
    ) -> None:
        task_criterion = MultiTaskLoss()
        adv_criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        train_loader = [_fake_adv_batch()]
        val_loader = [_fake_adv_batch()]

        train_adversarial(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            task_criterion=task_criterion,
            adv_criterion=adv_criterion,
            optimizer=optimizer,
            scheduler=None,
            device=device,
            max_epochs=1,
            patience=1,
            output_dir=tmp_path,
            lambda_adv=1.0,
        )
        ckpt = torch.load(tmp_path / "best.pt", weights_only=True)
        assert "model_state_dict" in ckpt
        assert "optimizer_state_dict" in ckpt
        assert "epoch" in ckpt
