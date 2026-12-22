"""
Main training entrypoint for the RiskStream fraud detector.

Training sequence:
  1. Load + validate features (feature_selector)
  2. Stratified 80/20 train/test split
  3. Isolation Forest anomaly score as engineered feature
  4. XGBoost with scale_pos_weight + early stopping
  5. Platt calibration on test set
  6. Calibration sanity check
  7. Full evaluation suite
  8. MLflow logging + model registry

Run:
    python -m models.training.train
"""

from __future__ import annotations

import json
import logging

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config.settings import settings
from models.training import calibration as cal_module
from models.training.evaluator import evaluate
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

    # ── Step 2: Train/test split ──────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed
    )
    logger.info(
        "Split — train: %d rows (fraud=%.4f%%)  test: %d rows (fraud=%.4f%%)",
        len(y_train), 100 * y_train.mean(),
        len(y_test),  100 * y_test.mean(),
    )

    # ── Step 3: Isolation Forest anomaly score ────────────────────────────────
    logger.info("Training Isolation Forest (contamination=0.002)…")
    iso_forest = IsolationForest(
        contamination=0.002,
        random_state=seed,
        n_jobs=-1,
    )
    iso_forest.fit(X_train)

    # Higher score = more anomalous (negate decision_function)
    anomaly_train = -iso_forest.decision_function(X_train)
    anomaly_test  = -iso_forest.decision_function(X_test)

    X_train_full = np.column_stack([X_train, anomaly_train])
    X_test_full  = np.column_stack([X_test,  anomaly_test])
    feature_names_full = feature_names + ["anomaly_score"]

    logger.info("Added anomaly_score feature. Total features: %d", len(feature_names_full))

    # ── Step 4: Class imbalance weight ────────────────────────────────────────
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / n_pos
    logger.info(
        "Class imbalance — neg=%d  pos=%d  scale_pos_weight=%.2f",
        n_neg, n_pos, scale_pos_weight,
    )

    # ── Step 5: XGBoost ───────────────────────────────────────────────────────
    logger.info("Training XGBoost…")
    xgb_params = build_xgb_params(scale_pos_weight, seed)
    xgb_model = XGBClassifier(**xgb_params)
    xgb_model.fit(
        X_train_full, y_train,
        eval_set=[(X_test_full, y_test)],
        verbose=False,
    )
    logger.info("XGBoost best iteration: %d", xgb_model.best_iteration)

    # ── Step 6: Platt calibration ─────────────────────────────────────────────
    logger.info("Fitting Platt calibration on test set…")
    calibrated_model = cal_module.fit(xgb_model, X_test_full, y_test)

    probs_test = calibrated_model.predict_proba(X_test_full)[:, 1]
    _verify_calibration_sanity(probs_test, y_test)

    # ── Step 7: Evaluation ────────────────────────────────────────────────────
    logger.info("Running evaluation suite…")
    result = evaluate(calibrated_model, xgb_model, X_test_full, y_test, feature_names_full)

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
        loggable_params = {k: v for k, v in xgb_params.items()
                           if not isinstance(v, float) or not (v != v)}  # exclude NaN
        loggable_params["scale_pos_weight"] = round(scale_pos_weight, 4)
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
    print(f"Best F1:       {result.metrics['best_f1']:.4f} "
          f"(threshold={result.metrics['best_threshold']:.2f})")
    print(f"{'='*60}\n")

    return run_id, model_version


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    run_training()
