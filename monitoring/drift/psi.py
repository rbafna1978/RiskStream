"""
PSI (Population Stability Index) computation engine.

PSI = Σ (actual% − expected%) × ln(actual% / expected%)

Thresholds:
  PSI < 0.1  — no drift      (GREEN)
  PSI < 0.2  — moderate      (YELLOW) — log warning
  PSI ≥ 0.2  — significant   (RED)    — trigger retraining
"""

from __future__ import annotations

import numpy as np

PSI_NO_DRIFT: float = 0.1
PSI_MODERATE_DRIFT: float = 0.2

_EPSILON: float = 1e-6

# Features that take only values 0/1 and must use fixed 2-bucket scheme
BINARY_FEATURES: frozenset[str] = frozenset({"is_weekend"})


def classify_drift(psi: float) -> str:
    """Return 'GREEN', 'YELLOW', or 'RED' based on PSI value."""
    if psi < PSI_NO_DRIFT:
        return "GREEN"
    elif psi < PSI_MODERATE_DRIFT:
        return "YELLOW"
    return "RED"


def compute_psi(
    baseline: np.ndarray,
    current: np.ndarray,
    buckets: int = 10,
    is_binary: bool = False,
) -> tuple[float, list[dict]]:
    """
    Compute PSI between baseline and current distributions.

    Args:
        baseline:  1D array of training-time feature values (used to build bucket edges)
        current:   1D array of recent feature values to compare against baseline
        buckets:   number of quantile buckets for continuous features
        is_binary: if True, use 2 fixed buckets (-0.5, 0.5, 1.5) for boolean features

    Returns:
        (psi_score, bucket_breakdown)
        bucket_breakdown is a list of dicts with keys:
          bucket, expected_pct, actual_pct, psi
    """
    baseline = np.asarray(baseline, dtype=float)
    current = np.asarray(current, dtype=float)

    if is_binary:
        edges = np.array([-0.5, 0.5, 1.5])
    else:
        # Quantile-based edges derived from the baseline distribution
        quantile_pts = np.linspace(0, 100, buckets + 1)
        edges = np.percentile(baseline, quantile_pts)
        edges = np.unique(edges)
        # Degenerate case: constant-value feature
        if len(edges) < 2:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5])

    expected_counts, _ = np.histogram(baseline, bins=edges)
    actual_counts, _ = np.histogram(current, bins=edges)

    # Proportions + epsilon to prevent log(0)
    expected_pcts = expected_counts / len(baseline) + _EPSILON
    actual_pcts = actual_counts / len(current) + _EPSILON

    bucket_psi = (actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts)
    psi_score = float(np.sum(bucket_psi))

    breakdown = [
        {
            "bucket": i,
            "expected_pct": float(expected_pcts[i]),
            "actual_pct": float(actual_pcts[i]),
            "psi": float(bucket_psi[i]),
        }
        for i in range(len(expected_counts))
    ]

    return psi_score, breakdown
