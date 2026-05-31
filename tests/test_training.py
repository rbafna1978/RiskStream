"""
Tests for the Phase 3 training components.

Most tests are self-contained and do not require MLflow or Postgres.
The load_model smoke test skips automatically when MLflow is unreachable.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from sklearn.model_selection import train_test_split

from features.feature_definitions import FEATURE_NAMES


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_parquet(tmp_path: Path, n: int = 200, null_feat: str | None = None) -> str:
    """Create a minimal valid training Parquet for tests."""
    rng = np.random.default_rng(0)
    data: dict[str, list] = {}
    data["transaction_id"] = [f"t{i}" for i in range(n)]
    # Fraud: ~1% rate
    fraud_labels = (rng.random(n) < 0.01).tolist()
    data["is_fraud"] = fraud_labels

    for feat in FEATURE_NAMES:
        col: list = rng.random(n).tolist()
        if null_feat == feat:
            # Inject a None at position 0 and 1
            col[0] = None
            col[1] = None
        data[feat] = col

    table = pa.table(data)
    path = str(tmp_path / "training_features.parquet")
    pq.write_table(table, path)
    return path


# ── Feature selector tests ────────────────────────────────────────────────────

def test_feature_selector_loads_correct_shape(tmp_path):
    path = _make_parquet(tmp_path, n=500)
    from models.training.feature_selector import load_features
    X, y, names = load_features(path)
    n_feats = len(FEATURE_NAMES)
    assert X.shape == (500, n_feats), f"Expected (500, {n_feats}), got {X.shape}"
    assert y.shape == (500,)
    assert names == FEATURE_NAMES


def test_feature_selector_null_handling(tmp_path):
    """Nulls must be filled with the column median; no NaN in returned X."""
    path = _make_parquet(tmp_path, n=300, null_feat=FEATURE_NAMES[0])
    from models.training.feature_selector import load_features
    X, y, names = load_features(path)
    assert not np.any(np.isnan(X)), "NaN values remain after null filling"


def test_feature_selector_null_handling_preserves_row_count(tmp_path):
    path = _make_parquet(tmp_path, n=300, null_feat=FEATURE_NAMES[2])
    from models.training.feature_selector import load_features
    X, y, _ = load_features(path)
    assert len(X) == 300, "Rows must not be dropped when filling nulls"


def test_feature_selector_raises_on_missing_column(tmp_path):
    """Missing a required feature must raise ValueError immediately."""
    rng = np.random.default_rng(1)
    n = 100
    # Build a table that's missing the last feature
    data: dict = {
        "transaction_id": [f"t{i}" for i in range(n)],
        "is_fraud": (rng.random(n) < 0.01).tolist(),
    }
    for feat in FEATURE_NAMES[:-1]:   # deliberately omit last feature
        data[feat] = rng.random(n).tolist()

    table = pa.table(data)
    path = str(tmp_path / "bad.parquet")
    pq.write_table(table, path)

    from models.training.feature_selector import load_features
    with pytest.raises(ValueError, match="Missing required features"):
        load_features(path)


def test_feature_selector_feature_order_is_stable(tmp_path):
    """The returned feature_names must always be FEATURE_NAMES in order."""
    path = _make_parquet(tmp_path, n=100)
    from models.training.feature_selector import load_features
    _, _, names = load_features(path)
    assert names == FEATURE_NAMES


# ── Train/test split stratification ──────────────────────────────────────────

def test_stratified_split_preserves_fraud_rate():
    rng = np.random.default_rng(2)
    n = 5000
    fraud_rate = 0.05  # higher rate so stratification is meaningful with n=5000
    y = (rng.random(n) < fraud_rate).astype(int)
    X = rng.random((n, 13))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    original_rate = y.mean()
    train_rate    = y_train.mean()
    test_rate     = y_test.mean()

    # Both splits should be within 20% relative error of the original rate
    assert abs(train_rate - original_rate) / (original_rate + 1e-9) < 0.20, (
        f"Train fraud rate {train_rate:.4%} too far from {original_rate:.4%}"
    )
    assert abs(test_rate - original_rate) / (original_rate + 1e-9) < 0.20, (
        f"Test fraud rate {test_rate:.4%} too far from {original_rate:.4%}"
    )


def test_split_sizes():
    rng = np.random.default_rng(3)
    n = 1000
    y = (rng.random(n) < 0.02).astype(int)
    X = rng.random((n, 13))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    assert len(X_train) == 800
    assert len(X_test)  == 200


# ── Calibration sanity check ──────────────────────────────────────────────────

def test_calibration_sanity_passes():
    from models.training.train import _verify_calibration_sanity
    y     = np.array([0, 0, 0, 0, 1, 1])
    probs = np.array([0.05, 0.10, 0.08, 0.12, 0.85, 0.90])
    _verify_calibration_sanity(probs, y)  # must not raise


def test_calibration_sanity_fails():
    from models.training.train import _verify_calibration_sanity
    y     = np.array([0, 0, 0, 0, 1, 1])
    probs = np.array([0.85, 0.90, 0.88, 0.91, 0.05, 0.10])  # inverted
    with pytest.raises(ValueError, match="Calibration sanity check FAILED"):
        _verify_calibration_sanity(probs, y)


def test_calibration_fit_returns_predict_proba():
    """calibration.fit should return a model with predict_proba → shape (n, 2)."""
    from sklearn.datasets import make_classification
    from xgboost import XGBClassifier
    from models.training import calibration as cal_module

    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    X_train, X_cal, y_train, y_cal = train_test_split(X, y, test_size=0.4, random_state=0)

    xgb = XGBClassifier(n_estimators=10, random_state=0, eval_metric="logloss")
    xgb.fit(X_train, y_train)

    calibrated = cal_module.fit(xgb, X_cal, y_cal)
    proba = calibrated.predict_proba(X_cal)
    assert proba.shape == (len(X_cal), 2), f"Expected (n, 2), got {proba.shape}"
    assert np.allclose(proba.sum(axis=1), 1.0), "Probabilities must sum to 1"


# ── Loader feature names ──────────────────────────────────────────────────────

def test_loader_feature_names_count():
    from models.serving.loader import get_feature_names
    names = get_feature_names()
    expected = len(FEATURE_NAMES) + 1  # registry features + anomaly_score
    assert len(names) == expected, f"Expected {expected}, got {len(names)}"


def test_loader_feature_names_anomaly_score_last():
    from models.serving.loader import get_feature_names
    names = get_feature_names()
    assert names[-1] == "anomaly_score"


def test_loader_feature_names_prefix_is_feature_names():
    from models.serving.loader import get_feature_names
    names = get_feature_names()
    assert names[:len(FEATURE_NAMES)] == FEATURE_NAMES


# ── load_model smoke test (requires MLflow running) ───────────────────────────

def test_load_model_smoke():
    import mlflow
    from config.settings import settings
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    try:
        client = mlflow.MlflowClient()
        versions = client.search_model_versions("name='riskstream-fraud-detector'")
    except Exception:
        pytest.skip("MLflow not reachable or model not registered — skipping smoke test")

    if not versions:
        pytest.skip("Model 'riskstream-fraud-detector' not yet registered in MLflow")

    from models.serving.loader import load_model, get_feature_names
    model = load_model()
    assert model is not None
    assert hasattr(model, "predict_proba")

    n_feats = len(get_feature_names())
    rng = np.random.default_rng(99)
    X_sample = rng.random((3, n_feats))
    proba = model.predict_proba(X_sample)
    assert proba.shape == (3, 2)
