"""
Reproduce every model metric quoted in the README from the committed Parquet.

    python -m scripts.evaluate_model

"shipped" is exactly what run_training() fits: train on the oldest 64%, tune on the
next 16%, score the newest 20% once. The other two rows are comparisons only.
"random split" shuffles rows first, so test labels can reach training rows through
the merchant rate. Results are written to models/training/evaluation.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score

from config.settings import settings
from models.training.feature_selector import load_features
from models.training.train import fit_models, split_by_time

OUTPUT = Path(__file__).parent.parent / "models" / "training" / "evaluation.json"


def pr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    return float(auc(recall, precision))


def measure(X: np.ndarray, y: np.ndarray, resamples: int = 300) -> dict[str, float | int]:
    fitted = fit_models(X, y, settings.random_seed)
    (_, y_train), (X_val, y_val), (X_test, y_test) = split_by_time(X, y)
    val = fitted.calibrated.predict_proba(fitted.with_anomaly(X_val))[:, 1]
    test = fitted.calibrated.predict_proba(fitted.with_anomaly(X_test))[:, 1]
    flagged = test >= fitted.threshold

    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(y_test), len(y_test)) for _ in range(resamples)]
    low, high = np.percentile([pr_auc(y_test[i], test[i]) for i in draws], [2.5, 97.5])
    return {
        "test_pr_auc": pr_auc(y_test, test),
        "test_pr_auc_ci95_low": float(low),
        "test_pr_auc_ci95_high": float(high),
        "test_roc_auc": float(roc_auc_score(y_test, test)),
        "validation_pr_auc": pr_auc(y_val, val),
        "threshold": fitted.threshold,
        "test_precision": float(precision_score(y_test, flagged)),
        "test_recall": float(recall_score(y_test, flagged)),
        "test_f1": float(f1_score(y_test, flagged)),
        "trees": fitted.xgb.best_iteration + 1,
        "train_rows": len(y_train), "train_fraud": int(y_train.sum()),
        "validation_rows": len(y_val), "validation_fraud": int(y_val.sum()),
        "test_rows": len(y_test), "test_fraud": int(y_test.sum()),
    }


def main() -> None:
    X, y, names = load_features()
    keep = [i for i, n in enumerate(names) if n != "merchant_fraud_rate_historical"]
    order = np.random.default_rng(settings.random_seed).permutation(len(y))
    results = {
        "shipped": measure(X, y),
        "without_merchant_rate": measure(X[:, keep], y),
        "random_split_comparison": measure(X[order], y[order]),
    }
    for name, r in results.items():
        print(
            f"{name:24s} test PR-AUC {r['test_pr_auc']:.4f} "
            f"(95% bootstrap {r['test_pr_auc_ci95_low']:.4f} to {r['test_pr_auc_ci95_high']:.4f})  "
            f"ROC-AUC {r['test_roc_auc']:.4f}  threshold {r['threshold']:.2f}  trees {r['trees']}  "
            f"test rows {r['test_rows']}, fraud {r['test_fraud']}"
        )
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
