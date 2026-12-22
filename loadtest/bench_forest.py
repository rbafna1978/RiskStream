"""Compare the flat isolation forest with scikit-learn's. Run: python -m loadtest.bench_forest"""

from __future__ import annotations

import time
from statistics import median
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest

from config.settings import settings
from models.serving.fast_forest import FlatIsolationForest
from models.training.feature_selector import load_features


def median_ms(model: Any, X: np.ndarray, calls: int = 500) -> float:
    times = []
    for i in range(calls):
        start = time.perf_counter()
        model.decision_function(X[i : i + 1])
        times.append(time.perf_counter() - start)
    return median(times) * 1000


def main() -> None:
    X, _, _ = load_features()
    forest = IsolationForest(contamination=0.002, random_state=settings.random_seed, n_jobs=-1).fit(X)
    flat = FlatIsolationForest(forest)
    sample = X[::25]
    gap = np.abs(flat.decision_function(sample) - forest.decision_function(sample)).max()
    print(f"max score difference over {len(sample)} rows: {gap:.1e}")
    print(f"one row: scikit-learn {median_ms(forest, sample):.3f} ms, flat {median_ms(flat, sample):.3f} ms")


if __name__ == "__main__":
    main()
