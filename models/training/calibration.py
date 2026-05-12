"""
Platt scaling for a pre-fitted XGBoost classifier.

sklearn >= 1.6 removed cv='prefit' from CalibratedClassifierCV, so we
implement sigmoid calibration directly using a LogisticRegression on the
base model's raw probability scores.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


class PlattCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Sigmoid-calibrated wrapper around a pre-fitted XGBoost model."""

    def __init__(self, base_model: XGBClassifier) -> None:
        self.base_model = base_model
        self.classes_ = np.array([0, 1])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PlattCalibratedClassifier":
        scores = self.base_model.predict_proba(X)[:, 1].reshape(-1, 1)
        self.calibrator_ = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        self.calibrator_.fit(scores, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.base_model.predict_proba(X)[:, 1].reshape(-1, 1)
        probs_1 = self.calibrator_.predict_proba(scores)[:, 1]
        return np.column_stack([1 - probs_1, probs_1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def fit(
    xgb_model: XGBClassifier,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
) -> PlattCalibratedClassifier:
    """
    Wrap a pre-fitted XGBoost model with Platt scaling.

    X_cal / y_cal should be held-out data the XGBoost model has NOT been
    trained on (typically the test split).

    Returns a PlattCalibratedClassifier whose predict_proba returns
    shape (n, 2) — column 1 is the fraud probability.
    """
    model = PlattCalibratedClassifier(xgb_model)
    model.fit(X_cal, y_cal)
    return model
