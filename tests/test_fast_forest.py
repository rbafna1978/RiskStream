"""The flattened forest must score exactly like scikit-learn, or serving skews from training."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.ensemble import IsolationForest


@pytest.mark.parametrize("max_features", [1.0, 0.5])
def test_matches_sklearn_decision_function(max_features: float) -> None:
    from models.serving.fast_forest import FlatIsolationForest

    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(3000, 22))
    X[:, 3] = X[:, 3] > 1  # binary feature: many ties at split thresholds
    forest = IsolationForest(contamination=0.002, max_features=max_features, random_state=1).fit(X)
    flat = FlatIsolationForest(forest)

    probe = np.vstack([X[:500], X[:100] * 50, np.zeros((1, 22))])
    np.testing.assert_allclose(
        flat.decision_function(probe), forest.decision_function(probe), rtol=0, atol=1e-12
    )
    # Serving sends one row at a time
    np.testing.assert_allclose(
        flat.decision_function(probe[:1]), forest.decision_function(probe[:1]), rtol=0, atol=1e-12
    )


def test_loader_serves_the_flat_forest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Startup and /admin/reload both go through this loader."""
    from types import SimpleNamespace

    from models.serving import loader
    from models.serving.fast_forest import FlatIsolationForest

    fitted = IsolationForest(n_estimators=5, random_state=0).fit(np.random.default_rng(0).random((300, 22)))
    client = SimpleNamespace(
        search_model_versions=lambda _: [SimpleNamespace(version="1", run_id="r")]
    )
    monkeypatch.setattr(loader.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(loader.mlflow.sklearn, "load_model", lambda _: fitted)
    monkeypatch.setattr(loader, "_cached_iso_forest", None)
    assert isinstance(loader.load_isolation_forest(), FlatIsolationForest)


def test_loaded_model_predicts_on_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting a thread pool to score one row costs more than scoring it."""
    from xgboost import XGBClassifier

    from models.serving import loader
    from models.training.calibration import PlattCalibratedClassifier

    rng = np.random.default_rng(0)
    X, y = rng.random((400, 4)), rng.integers(0, 2, 400)
    model = PlattCalibratedClassifier(XGBClassifier(n_estimators=5, n_jobs=-1).fit(X, y)).fit(X, y)
    before = model.predict_proba(X)
    monkeypatch.setattr(loader.mlflow.sklearn, "load_model", lambda _: model)

    served = loader.load_model_version("m", "1")
    assert served.base_model.n_jobs == 1
    np.testing.assert_array_equal(served.predict_proba(X), before)
