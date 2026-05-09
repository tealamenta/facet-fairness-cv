"""Unit tests for the equalized-odds post-processing calibrator."""

from __future__ import annotations

import numpy as np
import pytest

from facet_fairness.fairness.equalized_odds import (
    CalibratorReport,
    EqualizedOddsCalibrator,
)


def _synthetic_dataset(
    n_per_group: int = 200, n_groups: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic biased dataset.

    Group 0: positive class is well-separated from the score (easy).
    Group 1: positive class is harder to detect.
    Returns (scores, labels, sensitive).
    """
    rng = np.random.default_rng(seed)
    scores_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    sensitive_list: list[np.ndarray] = []

    for g in range(n_groups):
        # Positive samples: scores ~ N(0.7 - 0.2*g, 0.1)
        # Negative samples: scores ~ N(0.3 + 0.1*g, 0.1)
        labels_g = rng.integers(0, 2, size=n_per_group)
        scores_g = np.where(
            labels_g == 1,
            rng.normal(0.7 - 0.2 * g, 0.1, size=n_per_group),
            rng.normal(0.3 + 0.1 * g, 0.1, size=n_per_group),
        )
        # Convert continuous scores to binary predictions for the calibrator.
        # fairlearn ThresholdOptimizer expects either probability scores or
        # binary predictions; we pass binary predictions here.
        binary_g = (scores_g > 0.5).astype(np.int64)
        scores_list.append(binary_g)
        labels_list.append(labels_g)
        sensitive_list.append(np.full(n_per_group, g, dtype=np.int64))

    scores = np.concatenate(scores_list)
    labels = np.concatenate(labels_list)
    sensitive = np.concatenate(sensitive_list)
    return scores, labels, sensitive


class TestEqualizedOddsCalibrator:
    def test_fit_and_predict_returns_binary(self) -> None:
        scores, labels, sensitive = _synthetic_dataset()
        calibrator = EqualizedOddsCalibrator()
        calibrator.fit(scores=scores, labels=labels, sensitive=sensitive)
        preds = calibrator.predict(scores=scores, sensitive=sensitive)
        assert preds.shape == scores.shape
        assert set(np.unique(preds)).issubset({0, 1})

    def test_predict_dtype_int64(self) -> None:
        scores, labels, sensitive = _synthetic_dataset()
        calibrator = EqualizedOddsCalibrator()
        calibrator.fit(scores=scores, labels=labels, sensitive=sensitive)
        preds = calibrator.predict(scores=scores, sensitive=sensitive)
        assert preds.dtype == np.int64

    def test_predict_before_fit_raises(self) -> None:
        calibrator = EqualizedOddsCalibrator()
        with pytest.raises(RuntimeError, match="must be fitted"):
            calibrator.predict(
                scores=np.array([0, 1]),
                sensitive=np.array([0, 1]),
            )

    def test_report_before_fit_raises(self) -> None:
        calibrator = EqualizedOddsCalibrator()
        with pytest.raises(RuntimeError, match="must be fitted"):
            calibrator.report()

    def test_fit_shape_mismatch_raises(self) -> None:
        calibrator = EqualizedOddsCalibrator()
        with pytest.raises(ValueError, match="identical shapes"):
            calibrator.fit(
                scores=np.array([0, 1, 0]),
                labels=np.array([0, 1]),
                sensitive=np.array([0, 1, 0]),
            )

    def test_fit_empty_raises(self) -> None:
        calibrator = EqualizedOddsCalibrator()
        with pytest.raises(ValueError, match="empty"):
            calibrator.fit(
                scores=np.array([], dtype=int),
                labels=np.array([], dtype=int),
                sensitive=np.array([], dtype=int),
            )

    def test_predict_shape_mismatch_raises(self) -> None:
        scores, labels, sensitive = _synthetic_dataset()
        calibrator = EqualizedOddsCalibrator()
        calibrator.fit(scores=scores, labels=labels, sensitive=sensitive)
        with pytest.raises(ValueError, match="identical shapes"):
            calibrator.predict(
                scores=np.array([0, 1]),
                sensitive=np.array([0, 1, 0]),
            )


class TestCalibratorReport:
    def test_report_after_fit(self) -> None:
        scores, labels, sensitive = _synthetic_dataset(n_per_group=150, n_groups=3)
        calibrator = EqualizedOddsCalibrator()
        calibrator.fit(scores=scores, labels=labels, sensitive=sensitive)
        report = calibrator.report()
        assert isinstance(report, CalibratorReport)
        assert report.n_train_samples == 450
        assert report.n_groups == 3
        assert report.constraint == "equalized_odds"
        assert report.objective == "accuracy_score"

    def test_to_dict_serialization(self) -> None:
        scores, labels, sensitive = _synthetic_dataset()
        calibrator = EqualizedOddsCalibrator()
        calibrator.fit(scores=scores, labels=labels, sensitive=sensitive)
        d = calibrator.report().to_dict()
        assert set(d.keys()) == {
            "n_train_samples",
            "n_groups",
            "constraint",
            "objective",
        }


class TestCustomConstraint:
    def test_demographic_parity_constraint(self) -> None:
        # Calibrator with demographic_parity should also fit and predict.
        scores, labels, sensitive = _synthetic_dataset()
        calibrator = EqualizedOddsCalibrator(constraint="demographic_parity")
        calibrator.fit(scores=scores, labels=labels, sensitive=sensitive)
        preds = calibrator.predict(scores=scores, sensitive=sensitive)
        assert preds.shape == scores.shape
        assert calibrator.report().constraint == "demographic_parity"
