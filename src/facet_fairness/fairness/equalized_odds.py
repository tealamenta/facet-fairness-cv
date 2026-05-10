"""Post-processing fairness via equalized odds threshold optimization.

This module implements the post-processing fairness method of Hardt,
Price, and Srebro (NeurIPS 2016): given a trained binary classifier
and a sensitive attribute, learn per-group decision thresholds (or a
randomized policy) that equalize TPR and FPR across groups.

Unlike pre-processing (reweighting) and in-processing (adversarial)
methods, equalized-odds calibration runs entirely on the trained
model's outputs. This makes it the cheapest of the three: the baseline
is trained once and the post-processor is fitted on the validation set
in seconds.

We delegate the optimization to fairlearn.postprocessing.ThresholdOptimizer
which implements the linear-programming relaxation of the original
algorithm. Our wrapper exposes:

- :class:`EqualizedOddsCalibrator`: thin facade with fit + predict
  methods accepting numpy arrays and returning calibrated predictions.
- :class:`CalibratorReport`: pre/post fairness gap comparison for
  diagnostics.

References:
    Hardt, M., Price, E., and Srebro, N. (2016). Equality of opportunity
        in supervised learning. NeurIPS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import BaseEstimator, ClassifierMixin

# Threshold above which a continuous score is mapped to class 1
# in the score-passing estimator. 0.5 is the standard binary cutoff.
_BINARY_THRESHOLD: float = 0.5


class _ScoreEstimator(BaseEstimator, ClassifierMixin):  # type: ignore[misc]
    """Pseudo sklearn estimator returning precomputed continuous scores.

    fairlearn's ThresholdOptimizer requires a fitted sklearn-compatible
    estimator with ``predict_proba``. We bypass any real classification
    by storing the precomputed scores on the instance and returning
    them on demand. The class inherits from BaseEstimator + ClassifierMixin
    so that sklearn's ``check_is_fitted`` accepts the instance.
    """

    def __init__(self) -> None:
        """Default constructor, required by sklearn's get_params."""
        self.scores_: np.ndarray[Any, Any] | None = None
        self.classes_: np.ndarray[Any, Any] | None = None

    def fit(
        self,
        x_input: np.ndarray[Any, Any],  # noqa: ARG002 -- sklearn API requirement
        y_input: np.ndarray[Any, Any],  # noqa: ARG002 -- sklearn API requirement
    ) -> _ScoreEstimator:
        """sklearn-compatible fit: just declares the estimator as fitted."""
        # The actual scores were set via set_scores() before fit; we
        # only need to make the estimator pass check_is_fitted by
        # touching a trailing-underscore attribute.
        self.classes_ = np.array([0, 1])
        return self

    def set_scores(self, scores: np.ndarray[Any, Any]) -> None:
        """Store precomputed scores used by predict / predict_proba."""
        self.scores_ = np.asarray(scores, dtype=np.float64)

    def predict(self, x_input: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return hard 0/1 predictions by thresholding scores at 0.5."""
        scores = np.asarray(x_input, dtype=np.float64).reshape(-1)
        return (scores >= _BINARY_THRESHOLD).astype(np.int64)

    def predict_proba(self, x_input: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return ``(N, 2)`` array of [P(class=0), P(class=1)] probabilities."""
        scores = np.asarray(x_input, dtype=np.float64).reshape(-1)
        return np.column_stack([1.0 - scores, scores])


@dataclass(frozen=True, slots=True)
class CalibratorReport:
    """Diagnostic snapshot of a fitted calibrator.

    Attributes:
        n_train_samples: Validation samples used to fit the calibrator.
        n_groups: Number of distinct sensitive-attribute groups.
        constraint: Name of the fairness constraint that was enforced
            (default ``"equalized_odds"``).
        objective: Name of the metric the calibrator maximizes
            (default ``"accuracy_score"``).
    """

    n_train_samples: int
    n_groups: int
    constraint: str
    objective: str

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict."""
        return {
            "n_train_samples": int(self.n_train_samples),
            "n_groups": int(self.n_groups),
            "constraint": str(self.constraint),
            "objective": str(self.objective),
        }


class EqualizedOddsCalibrator:
    """Post-hoc equalized-odds calibrator wrapping fairlearn.

    Usage:
        calibrator = EqualizedOddsCalibrator()
        calibrator.fit(
            scores=val_scores,
            labels=val_labels,
            sensitive=val_sensitive,
        )
        calibrated = calibrator.predict(
            scores=test_scores,
            sensitive=test_sensitive,
        )

    Args:
        constraint: Fairness constraint enforced by fairlearn.
            Defaults to ``"equalized_odds"`` (matches TPR and FPR).
            Other valid options: ``"demographic_parity"``,
            ``"true_positive_rate_parity"``,
            ``"false_positive_rate_parity"``.
        objective: Performance metric maximized subject to the
            constraint. Defaults to ``"accuracy_score"``.
        prefit: Whether the underlying classifier is already trained.
            We always pass scores directly, so we use a DummyClassifier
            placeholder and set prefit=True at fit time.
    """

    def __init__(
        self,
        *,
        constraint: str = "equalized_odds",
        objective: str = "accuracy_score",
    ) -> None:
        """Build an unfitted calibrator with the desired constraint."""
        self.constraint: str = constraint
        self.objective: str = objective
        self._optimizer: ThresholdOptimizer | None = None
        self._n_train_samples: int = 0
        self._n_groups: int = 0

    def fit(
        self,
        *,
        scores: np.ndarray[Any, Any],
        labels: np.ndarray[Any, Any],
        sensitive: np.ndarray[Any, Any],
    ) -> None:
        """Fit per-group thresholds on validation scores.

        Args:
            scores: ``(N,)`` array of continuous scores or hard labels
                produced by the underlying classifier on the validation
                set.
            labels: ``(N,)`` ground-truth binary labels.
            sensitive: ``(N,)`` integer sensitive-attribute labels.

        Raises:
            ValueError: If shapes mismatch or arrays are empty.
        """
        if scores.shape != labels.shape or scores.shape != sensitive.shape:
            msg = (
                "scores, labels, and sensitive must have identical shapes; "
                f"got {scores.shape}, {labels.shape}, {sensitive.shape}."
            )
            raise ValueError(msg)
        if scores.size == 0:
            msg = "scores is empty."
            raise ValueError(msg)

        # fairlearn's ThresholdOptimizer needs an estimator with
        # predict_proba. We wrap our continuous scores in a minimal
        # estimator that simply returns them as P(class=1) probabilities.
        # This lets fairlearn learn meaningful per-group decision
        # thresholds rather than collapsing to majority-class outputs.
        estimator = _ScoreEstimator()
        estimator.set_scores(scores)
        # sklearn's check_is_fitted requires .fit() to have been called.
        # We pass the scores as X (1-column matrix) and the labels as y;
        # the estimator ignores both and just sets classes_ = [0, 1].
        estimator.fit(scores.reshape(-1, 1), labels)
        self._optimizer = ThresholdOptimizer(
            estimator=estimator,
            constraints=self.constraint,
            objective=self.objective,
            prefit=True,
            predict_method="predict_proba",
        )
        # We pass the scores themselves as the X feature matrix; the
        # _ScoreEstimator interprets X as direct score values.
        self._optimizer.fit(scores.reshape(-1, 1), labels, sensitive_features=sensitive)
        self._n_train_samples = int(scores.size)
        self._n_groups = int(np.unique(sensitive).size)

    def predict(
        self,
        *,
        scores: np.ndarray[Any, Any],
        sensitive: np.ndarray[Any, Any],
    ) -> np.ndarray[Any, Any]:
        """Return calibrated binary predictions for new samples.

        Args:
            scores: ``(N,)`` continuous or binary classifier outputs.
            sensitive: ``(N,)`` sensitive-attribute labels.

        Returns:
            ``(N,)`` integer array of calibrated predictions in {0, 1}.

        Raises:
            RuntimeError: If :meth:`fit` has not been called.
            ValueError: If shapes mismatch.
        """
        if self._optimizer is None:
            msg = "Calibrator must be fitted before predict()."
            raise RuntimeError(msg)
        if scores.shape != sensitive.shape:
            msg = (
                f"scores and sensitive must have identical shapes; "
                f"got {scores.shape} vs {sensitive.shape}."
            )
            raise ValueError(msg)

        preds = self._optimizer.predict(scores.reshape(-1, 1), sensitive_features=sensitive)
        return np.asarray(preds, dtype=np.int64)

    def report(self) -> CalibratorReport:
        """Return a :class:`CalibratorReport` after fit() has been called.

        Raises:
            RuntimeError: If :meth:`fit` has not been called.
        """
        if self._optimizer is None:
            msg = "Calibrator must be fitted before report()."
            raise RuntimeError(msg)
        return CalibratorReport(
            n_train_samples=self._n_train_samples,
            n_groups=self._n_groups,
            constraint=self.constraint,
            objective=self.objective,
        )
