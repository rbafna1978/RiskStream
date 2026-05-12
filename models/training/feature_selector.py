"""
Feature selector: loads and validates the training Parquet file.

The feature_names list returned here is the serving contract — the exact
column order the model is trained on. It must never change between runs.
"""

from __future__ import annotations

import logging

import numpy as np
import pyarrow.parquet as pq

from config.settings import settings
from features.feature_definitions import FEATURE_NAMES

logger = logging.getLogger(__name__)

LABEL_COLUMN = "is_fraud"


def load_features(
    parquet_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load and validate the training Parquet file.

    Returns:
        X             — float64 feature matrix, shape (n_samples, 13)
        y             — int32 label array, shape (n_samples,)
        feature_names — ordered list of feature names (serving contract)
    """
    path = parquet_path or f"{settings.features_output_dir}/training_features.parquet"
    logger.info("Loading features from %s", path)

    table = pq.read_table(path)
    present = set(table.schema.names)

    missing = [f for f in FEATURE_NAMES if f not in present]
    if missing:
        raise ValueError(f"Missing required features in Parquet: {missing}")
    if LABEL_COLUMN not in present:
        raise ValueError(f"Label column '{LABEL_COLUMN}' not found in Parquet")

    # Build X in FEATURE_NAMES order (serving contract)
    cols: list[np.ndarray] = []
    for feat in FEATURE_NAMES:
        null_count = table[feat].null_count
        raw = table[feat].to_pylist()
        arr = np.array(raw, dtype=np.float64)

        if null_count > 0:
            median = float(np.nanmedian(arr))
            logger.warning(
                "Feature '%s' has %d null(s) — filling with median %.6f",
                feat, null_count, median,
            )
            arr = np.where(np.isnan(arr), median, arr)

        cols.append(arr)

    X = np.column_stack(cols)
    y = np.array(table[LABEL_COLUMN].to_pylist(), dtype=np.int32)

    logger.info(
        "Loaded %d rows × %d features. Fraud rate: %.4f%%",
        X.shape[0], X.shape[1], 100.0 * y.mean(),
    )
    return X, y, list(FEATURE_NAMES)
