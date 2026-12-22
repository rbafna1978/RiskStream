"""
Main training entrypoint for the RiskStream fraud detector.

Training sequence:
  1. Load + validate features (feature_selector)
  2. Split by time: 64% train, 16% validation, 20% test
  3. Isolation Forest anomaly score as engineered feature
  4. XGBoost with scale_pos_weight + early stopping on validation
  5. Platt calibration and decision threshold on validation
  6. Calibration sanity check
  7. Evaluation on the test set, which nothing above has read
  8. MLflow logging + model registry

Run:
    python -m models.training.train
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier

from config.settings import settings
from models.training import calibration as cal_module
from models.training.calibration import PlattCalibratedClassifier
from models.training.evaluator import best_f1_threshold, evaluate
from models.training.feature_selector import load_features

logger = logging.getLogger(__name__)


# ── Public helper (also used in tests) ───────────────────────────────────────

def _verify_calibration_sanity(fraud_probs: np.ndarray, y: np.ndarray) -> None:
    """Raise ValueError if calibrated model isn't ordering fraud above legitimate."""
    mean_fraud = float(fraud_probs[y == 1].mean())
    mean_legit = float(fraud_probs[y == 0].mean())
    logger.info(
        "Calibration sanity — mean_fraud_prob=%.4f  mean_legit_prob=%.4f",
        mean_fraud, mean_legit,
    )
    if mean_fraud <= mean_legit:
        raise ValueError(
            f"Calibration sanity check FAILED: mean fraud prob ({mean_fraud:.4f}) "
            f"<= mean legit prob ({mean_legit:.4f})"
        )


def build_xgb_params(scale_pos_weight: float, seed: int) -> dict:
    """Hyperparameters, shared with scripts/evaluate_model.py so it measures this model."""
    return {
        "n_estimators":       500,
        "max_depth":          6,
        "learning_rate":      0.05,
        "subsample":          0.8,
        "colsample_bytree":   0.8,
        "scale_pos_weight":   scale_pos_weight,
        "eval_metric":        "aucpr",
        # Behavioral features (amount_vs_7d_avg, z-scores) introduce a long
        # validation-AUCPR plateau in early boosting rounds before the metric
        # climbs to its true optimum (~round 230). Patience of 30 stops in that
        # plateau at a crude 2–12-tree model; 120 lets training cross it.
        "early_stopping_rounds": 120,
        "random_state":       seed,
        "n_jobs":             -1,
        "tree_method":        "hist",
    }


Split = tuple[np.ndarray, np.ndarray]


def split_by_time(X: np.ndarray, y: np.ndarray) -> tuple[Split, Split, Split]:
    """
    Oldest 64% train, next 16% validation, newest 20% test. Rows must be in time order.

    A random split would leak: merchant_fraud_rate_historical in a late training row
    is built from the labels of earlier rows, some of which would be in the test set.
    """
    val_start, test_start = int(len(y) * 0.64), int(len(y) * 0.80)
    return (
        (X[:val_start], y[:val_start]),
        (X[val_start:test_start], y[val_start:test_start]),
        (X[test_start:], y[test_start:]),
    )


@dataclass
class FittedModels:
    iso_forest: IsolationForest
    xgb: XGBClassifier
    calibrated: PlattCalibratedClassifier
    threshold: float
    scale_pos_weight: float

    def with_anomaly(self, X: np.ndarray) -> np.ndarray:
        """Append the anomaly score. Higher = more anomalous (negated decision_function)."""
        return np.column_stack([X, -self.iso_forest.decision_function(X)])


def fit_models(X: np.ndarray, y: np.ndarray, seed: int) -> FittedModels:
    """
    Fit on the train split. Early stopping, calibration and the decision threshold
    use the validation split. The test split is never read here.
    """
    (X_train, y_train), (X_val, y_val), _ = split_by_time(X, y)
    logger.info(
        "Split — train: %d rows (%d fraud)  validation: %d rows (%d fraud)",
        len(y_train), y_train.sum(), len(y_val), y_val.sum(),
    )

    iso_forest = IsolationForest(contamination=0.002, random_state=seed, n_jobs=-1)
    iso_forest.fit(X_train)

    n_pos = int((y_train == 1).sum())
    scale_pos_weight = (len(y_train) - n_pos) / n_pos
    xgb = XGBClassifier(**build_xgb_params(scale_pos_weight, seed))
    fitted = FittedModels(iso_forest, xgb, PlattCalibratedClassifier(xgb), 0.5, scale_pos_weight)

    X_val_full = fitted.with_anomaly(X_val)
    xgb.fit(fitted.with_anomaly(X_train), y_train, eval_set=[(X_val_full, y_val)], verbose=False)
    logger.info("XGBoost best iteration: %d", xgb.best_iteration)

    fitted.calibrated = cal_module.fit(xgb, X_val_full, y_val)
    val_probs = fitted.calibrated.predict_proba(X_val_full)[:, 1]
    _verify_calibration_sanity(val_probs, y_val)
    fitted.threshold = best_f1_threshold(y_val, val_probs)
    return fitted


# ── Training pipeline ─────────────────────────────────────────────────────────

def run_training(parquet_path: str | None = None) -> tuple[str, str]:
    """
    Execute the full training pipeline.

    Returns:
        (run_id, model_version)
    """
    seed = settings.random_seed

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    # ── Step 1: Load features ─────────────────────────────────────────────────
    X, y, feature_names = load_features(parquet_path)
    logger.info("Feature names (serving contract): %s", feature_names)

    # ── Steps 2-6: Split by time, fit on train, tune on validation ────────────
    fitted = fit_models(X, y, seed)
    iso_forest, xgb_model, calibrated_model = fitted.iso_forest, fitted.xgb, fitted.calibrated
    feature_names_full = feature_names + ["anomaly_score"]

    # ── Step 7: Evaluation, the only use of the test set ──────────────────────
    logger.info("Running evaluation suite…")
    X_test, y_test = split_by_time(X, y)[2]
    result = evaluate(
        calibrated_model, xgb_model, fitted.with_anomaly(X_test), y_test,
        feature_names_full, fitted.threshold,
    )

    if result.metrics["pr_auc"] < 0.70:
        logger.warning(
            "PR-AUC=%.4f is below the 0.70 acceptance threshold — check features.",
            result.metrics["pr_auc"],
        )

    # ── Step 8: MLflow logging + model registration ───────────────────────────
    tags = {
        "phase":        "training",
        "dataset_size": "500000",
        "model_type":   "xgboost_calibrated",
    }

    with mlflow.start_run(tags=tags) as run:
        run_id = run.info.run_id

        # Hyperparameters
        loggable_params = {k: v for k, v in build_xgb_params(fitted.scale_pos_weight, seed).items()
                           if not isinstance(v, float) or not (v != v)}  # exclude NaN
        loggable_params["scale_pos_weight"] = round(fitted.scale_pos_weight, 4)
        loggable_params["best_iteration"]   = xgb_model.best_iteration
        loggable_params["iso_contamination"] = 0.002
        mlflow.log_params(loggable_params)

        # Metrics
        mlflow.log_metrics(result.metrics)

        # Artifacts
        mlflow.log_artifact(result.feature_importance_json_path, "artifacts")
        mlflow.log_artifact(result.confusion_matrix_png_path,    "plots")

        # Register calibrated model
        model_info = mlflow.sklearn.log_model(
            calibrated_model,
            artifact_path="model",
            registered_model_name="riskstream-fraud-detector",
        )

        # Log isolation forest so the serving layer can compute anomaly_score at inference time
        mlflow.sklearn.log_model(iso_forest, artifact_path="isolation_forest")

    # Retrieve version number
    client = mlflow.MlflowClient()
    versions = client.search_model_versions("name='riskstream-fraud-detector'")
    model_version = str(
        sorted(versions, key=lambda v: int(v.version))[-1].version
    )

    print(f"\n{'='*60}")
    print(f"Run ID:        {run_id}")
    print(f"Model version: {model_version}")
    print(f"PR-AUC:        {result.metrics['pr_auc']:.4f}")
    print(f"ROC-AUC:       {result.metrics['roc_auc']:.4f}")
    print(f"F1:            {result.metrics['best_f1']:.4f} "
          f"(threshold={result.metrics['best_threshold']:.2f})")
    print(f"{'='*60}\n")

    return run_id, model_version


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    run_training()
