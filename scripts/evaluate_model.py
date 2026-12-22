"""
Reproduce every model metric quoted in the README from the committed Parquet.

    python -m scripts.evaluate_model

"shipped" repeats run_training(): the test split also drives early stopping, so it
is slightly optimistic. "held-out" stops on a separate validation split and scores
the test split once. "no merchant rate" also drops merchant_fraud_rate_historical,
which is computed over all rows, test labels included.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from config.settings import settings
from models.training.feature_selector import load_features
from models.training.train import build_xgb_params

Split = tuple[np.ndarray, np.ndarray]


def pr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    return float(auc(recall, precision))


def fit_and_score(train: Split, stop: Split, test: Split) -> tuple[XGBClassifier, np.ndarray]:
    seed = settings.random_seed
    forest = IsolationForest(contamination=0.002, random_state=seed, n_jobs=-1).fit(train[0])

    def with_anomaly(X: np.ndarray) -> np.ndarray:
        return np.column_stack([X, -forest.decision_function(X)])

    weight = int((train[1] == 0).sum()) / int((train[1] == 1).sum())
    model = XGBClassifier(**build_xgb_params(weight, seed))
    model.fit(with_anomaly(train[0]), train[1], eval_set=[(with_anomaly(stop[0]), stop[1])], verbose=False)
    return model, model.predict_proba(with_anomaly(test[0]))[:, 1]


def report(name: str, y: np.ndarray, model: XGBClassifier, scores: np.ndarray, resamples: int = 300) -> None:
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(resamples)]
    low, high = np.percentile([pr_auc(y[i], scores[i]) for i in draws], [2.5, 97.5])
    print(
        f"{name:28s} PR-AUC {pr_auc(y, scores):.4f}  (95% bootstrap {low:.4f} to {high:.4f})  "
        f"ROC-AUC {roc_auc_score(y, scores):.4f}  trees {model.best_iteration + 1}  "
        f"test rows {len(y)}, fraud {int(y.sum())}"
    )


def main() -> None:
    X, y, names = load_features()
    seed = settings.random_seed
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed)

    report("shipped", y_te, *fit_and_score((X_tr, y_tr), (X_te, y_te), (X_te, y_te)))
    report("held-out", y_te, *fit_and_score((X_fit, y_fit), (X_val, y_val), (X_te, y_te)))

    keep = [i for i, n in enumerate(names) if n != "merchant_fraud_rate_historical"]
    report(
        "held-out, no merchant rate", y_te,
        *fit_and_score((X_fit[:, keep], y_fit), (X_val[:, keep], y_val), (X_te[:, keep], y_te)),
    )


if __name__ == "__main__":
    main()
