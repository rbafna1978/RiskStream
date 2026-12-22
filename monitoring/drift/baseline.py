"""
Training distribution baseline builder.

Reads data/features/training_features.parquet, computes per-feature statistics
and a representative sample of values, and serialises to data/monitoring/baseline.json.

Run once before the drift detector can operate:
    python -m monitoring.drift.baseline
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from features.feature_definitions import FEATURE_NAMES

logger = logging.getLogger(__name__)

_SAMPLE_SIZE: int = 10_000
_BINARY_FEATURES: frozenset[str] = frozenset({"is_weekend"})


def build_baseline(
    parquet_path: str,
    iso_forest: Any | None = None,
) -> dict:
    """
    Build per-feature distribution baseline from the training features parquet.

    For each feature stores: sampled values (≤10k), quantile bucket edges, mean,
    std, min, max, and is_binary flag.

    If iso_forest is provided, anomaly_score is added as the 14th feature.

    Returns:
        dict mapping feature_name → {values, edges, mean, std, min, max, is_binary}
    """
    logger.info("Loading training features from %s", parquet_path)
    table = pq.read_table(parquet_path)
    # Newest 20% of rows. Merchant fraud rates start at 0 and take weeks to settle,
    # so a baseline over all rows would report that settling as drift.
    table = table.slice(int(len(table) * 0.8))
    n = len(table)
    logger.info("Using the newest %d rows.", n)

    feature_names: list[str] = list(FEATURE_NAMES)

    # Compute anomaly_score column if iso_forest provided
    anomaly_scores: np.ndarray | None = None
    if iso_forest is not None:
        logger.info("Computing anomaly_score for baseline using isolation forest…")
        X = np.column_stack([
            np.array(table.column(name).to_pylist(), dtype=float)
            for name in feature_names
        ])
        anomaly_scores = -iso_forest.decision_function(X).astype(float)
        feature_names = feature_names + ["anomaly_score"]

    # Deterministic sample indices
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(n, size=min(_SAMPLE_SIZE, n), replace=False))

    baseline: dict = {}

    for name in feature_names:
        if name == "anomaly_score" and anomaly_scores is not None:
            values_full = anomaly_scores
        else:
            values_full = np.array(table.column(name).to_pylist(), dtype=float)

        sampled = values_full[sample_idx]
        is_binary = name in _BINARY_FEATURES

        if is_binary:
            edges: list[float] = [-0.5, 0.5, 1.5]
        else:
            quantile_pts = np.linspace(0, 100, 11)
            edges = np.percentile(values_full, quantile_pts).tolist()

        baseline[name] = {
            "values": sampled.tolist(),
            "edges": edges,
            "mean": float(values_full.mean()),
            "std": float(values_full.std()),
            "min": float(values_full.min()),
            "max": float(values_full.max()),
            "is_binary": is_binary,
        }

    logger.info(
        "Baseline built for %d features (%d sampled from %d rows).",
        len(feature_names), len(sample_idx), n,
    )
    return baseline


def save_baseline(
    baseline: dict,
    path: str = "data/monitoring/baseline.json",
) -> None:
    """Serialise baseline dict to JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(baseline, fh)
    logger.info("Baseline saved to %s (%d features).", path, len(baseline))


def load_baseline(path: str = "data/monitoring/baseline.json") -> dict:
    """Load baseline dict from JSON."""
    with open(path) as fh:
        return json.load(fh)


if __name__ == "__main__":
    import logging as _logging
    from config.settings import settings

    _logging.basicConfig(
        level=_logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    parquet_path = os.path.join(settings.features_output_dir, "training_features.parquet")

    iso_forest: Any | None = None
    try:
        from models.serving.loader import load_isolation_forest
        iso_forest = load_isolation_forest()
        logger.info("Isolation forest loaded — anomaly_score will be included in baseline.")
    except Exception as exc:
        logger.warning(
            "Could not load isolation forest (%s) — anomaly_score excluded from baseline.", exc
        )

    baseline = build_baseline(parquet_path, iso_forest=iso_forest)
    save_baseline(baseline, settings.baseline_path)

    print(f"\nBaseline saved to {settings.baseline_path}")
    print(f"Features: {list(baseline.keys())}")
    for name, info in baseline.items():
        print(f"  {name:<40}  mean={info['mean']:.4f}  std={info['std']:.4f}")
