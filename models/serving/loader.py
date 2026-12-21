"""
MLflow model loader for Phase 4 serving.

Loads the registered calibrated model and isolation forest by name from MLflow.
Primary model is cached in memory — never reloads on repeated calls.
"""

from __future__ import annotations

import logging
from typing import Any

import mlflow
import mlflow.sklearn

from config.settings import settings
from features.feature_definitions import FEATURE_NAMES
from models.serving.fast_forest import FlatIsolationForest

logger = logging.getLogger(__name__)

_cached_model: Any | None = None
_cached_iso_forest: Any | None = None


def _load_for_serving(model_uri: str) -> Any:
    """Load a calibrated model set up for single-row requests.

    Training leaves n_jobs=-1, which starts a thread pool to score one row.
    """
    model = mlflow.sklearn.load_model(model_uri)
    model.base_model.set_params(n_jobs=1)
    return model


def load_model(
    model_name: str = "riskstream-fraud-detector",
    stage: str = "latest",
) -> Any:
    """
    Load the registered calibrated model from MLflow.

    Uses the in-memory cache after the first call — never hits MLflow twice.

    Args:
        model_name: registered model name in MLflow registry
        stage:      "latest" resolves to the highest version number;
                    otherwise treated as a stage name or version number
    """
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    if stage == "latest":
        client = mlflow.MlflowClient()
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            raise ValueError(
                f"No versions found for model '{model_name}' in MLflow registry. "
                "Run python -m models.training.train first."
            )
        latest = sorted(versions, key=lambda v: int(v.version))[-1]
        model_uri = f"models:/{model_name}/{latest.version}"
        logger.info("Loading model %s version %s", model_name, latest.version)
    else:
        model_uri = f"models:/{model_name}/{stage}"
        logger.info("Loading model %s stage/version %s", model_name, stage)

    _cached_model = _load_for_serving(model_uri)
    logger.info("Model loaded and cached.")
    return _cached_model


def load_model_version(model_name: str, version: str) -> Any:
    """Load a specific model version from MLflow without using the global cache.

    Used for shadow deployment where a second version must be loaded alongside the primary.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    model_uri = f"models:/{model_name}/{version}"
    logger.info("Loading model %s version %s (shadow)", model_name, version)
    return _load_for_serving(model_uri)


def load_isolation_forest(
    model_name: str = "riskstream-fraud-detector",
) -> Any:
    """Load the isolation forest saved alongside the primary model's MLflow run.

    Resolves the latest model version, looks up its run_id, and loads the
    isolation_forest artifact from that run. Cached after first call.
    """
    global _cached_iso_forest
    if _cached_iso_forest is not None:
        return _cached_iso_forest

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise ValueError(
            f"No versions found for model '{model_name}'. "
            "Run python -m models.training.train first."
        )
    latest = sorted(versions, key=lambda v: int(v.version))[-1]
    run_id = latest.run_id
    iso_uri = f"runs:/{run_id}/isolation_forest"
    logger.info("Loading isolation forest from run %s", run_id)
    _cached_iso_forest = FlatIsolationForest(mlflow.sklearn.load_model(iso_uri))
    logger.info("Isolation forest loaded and cached.")
    return _cached_iso_forest


def reload_primary_model(
    model_name: str = "riskstream-fraud-detector",
) -> tuple[Any, Any, str]:
    """
    Force-reload both the primary model and isolation forest from MLflow.

    Clears the module-level caches so the next load_model() / load_isolation_forest()
    fetches the latest registered version. Used by POST /admin/reload.

    Returns:
        (calibrated_model, iso_forest, version_string)
    """
    global _cached_model, _cached_iso_forest
    _cached_model = None
    _cached_iso_forest = None

    model = load_model(model_name)
    iso = load_isolation_forest(model_name)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    version = (
        str(sorted(versions, key=lambda v: int(v.version))[-1].version)
        if versions
        else "unknown"
    )
    return model, iso, version


def get_feature_names() -> list[str]:
    """Return the exact feature list in the exact order the model expects.

    Serving contract: all FEATURE_NAMES (registry order) + anomaly_score appended last.
    """
    return FEATURE_NAMES + ["anomaly_score"]
