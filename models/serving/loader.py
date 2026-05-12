"""
MLflow model loader for Phase 4 serving.

Loads the registered calibrated model by name from the MLflow registry.
Caches the model in memory — never reloads on repeated calls.
"""

from __future__ import annotations

import logging
from typing import Any

import mlflow
import mlflow.sklearn

from config.settings import settings
from features.feature_definitions import FEATURE_NAMES

logger = logging.getLogger(__name__)

_cached_model: Any | None = None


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

    _cached_model = mlflow.sklearn.load_model(model_uri)
    logger.info("Model loaded and cached.")
    return _cached_model


def get_feature_names() -> list[str]:
    """
    Return the exact feature list in the exact order the model expects.

    This is the serving contract: 13 original features (in FEATURE_NAMES order)
    followed by the engineered anomaly_score feature.
    """
    return FEATURE_NAMES + ["anomaly_score"]
