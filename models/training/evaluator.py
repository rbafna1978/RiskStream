"""
Evaluation suite for the calibrated fraud detection model.

Returns metrics and artifacts; the caller (train.py) is responsible for
logging everything to MLflow inside an active run.
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    metrics: dict[str, float] = field(default_factory=dict)
    feature_importance_json_path: str = ""
    confusion_matrix_png_path: str = ""


def best_f1_threshold(y: np.ndarray, probs: np.ndarray) -> float:
    """Threshold with the highest F1, in steps of 0.01."""
    grid = np.arange(0.01, 0.99, 0.01)
    scores = [f1_score(y, probs >= t, zero_division=0) for t in grid]
    return float(round(grid[int(np.argmax(scores))], 2))


def evaluate(
    calibrated_model: Any,
    xgb_model: XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    best_threshold: float,
) -> EvaluationResult:
    """
    Compute the full evaluation suite and persist artifacts to temp files.

    best_threshold must come from validation data, so the "best" metrics are not
    tuned on the rows they are measured on.
    """
    probs = calibrated_model.predict_proba(X_test)[:, 1]

    # ── PR-AUC (primary metric) ───────────────────────────────────────────────
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, probs)
    pr_auc = float(auc(recall_curve, precision_curve))

    # ── ROC-AUC ──────────────────────────────────────────────────────────────
    roc_auc = float(roc_auc_score(y_test, probs))

    # ── Metrics at threshold 0.5 ──────────────────────────────────────────────
    preds_05 = (probs >= 0.5).astype(int)
    f1_05        = float(f1_score(y_test, preds_05, zero_division=0))
    precision_05 = float(precision_score(y_test, preds_05, zero_division=0))
    recall_05    = float(recall_score(y_test, preds_05, zero_division=0))

    # ── Metrics at the threshold chosen on validation ─────────────────────────
    preds_best = (probs >= best_threshold).astype(int)
    precision_best = float(precision_score(y_test, preds_best, zero_division=0))
    best_f1        = float(f1_score(y_test, preds_best, zero_division=0))
    recall_best    = float(recall_score(y_test, preds_best, zero_division=0))

    logger.info(
        "PR-AUC=%.4f  ROC-AUC=%.4f  F1@0.5=%.4f  best_F1=%.4f (threshold=%.2f)",
        pr_auc, roc_auc, f1_05, best_f1, best_threshold,
    )

    metrics: dict[str, float] = {
        "pr_auc":            pr_auc,
        "roc_auc":           roc_auc,
        "f1_at_0.5":         f1_05,
        "precision_at_0.5":  precision_05,
        "recall_at_0.5":     recall_05,
        "best_f1":           best_f1,
        "best_threshold":    best_threshold,
        "precision_at_best": precision_best,
        "recall_at_best":    recall_best,
    }

    # ── Feature importance (top 10) ───────────────────────────────────────────
    importances = xgb_model.feature_importances_
    importance_dict: dict[str, float] = {
        name: float(imp) for name, imp in zip(feature_names, importances)
    }
    top10 = dict(
        sorted(importance_dict.items(), key=lambda kv: kv[1], reverse=True)[:10]
    )
    logger.info("Top 10 features: %s", top10)

    fi_path = _save_json({"all": importance_dict, "top10": top10})

    # ── Confusion matrices ────────────────────────────────────────────────────
    cm_05   = confusion_matrix(y_test, preds_05)
    cm_best = confusion_matrix(y_test, preds_best)
    cm_path = _save_confusion_matrix_png(cm_05, cm_best, best_threshold)

    return EvaluationResult(
        metrics=metrics,
        feature_importance_json_path=fi_path,
        confusion_matrix_png_path=cm_path,
    )


def _save_json(data: dict) -> str:
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", prefix="feature_importance_", delete=False
    )
    json.dump(data, tmp, indent=2)
    tmp.close()
    return tmp.name


def _save_confusion_matrix_png(
    cm_05: np.ndarray,
    cm_best: np.ndarray,
    best_threshold: float,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, cm, title in zip(
        axes,
        [cm_05, cm_best],
        ["Threshold = 0.50", f"Threshold = {best_threshold:.2f} (best F1)"],
    ):
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        fig.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Legit", "Fraud"])
        ax.set_yticklabels(["Legit", "Fraud"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.suptitle("Confusion Matrices — RiskStream Fraud Detector")
    fig.tight_layout()

    tmp = tempfile.NamedTemporaryFile(
        suffix=".png", prefix="confusion_matrix_", delete=False
    )
    fig.savefig(tmp.name, dpi=120, bbox_inches="tight")
    plt.close(fig)
    tmp.close()
    return tmp.name
