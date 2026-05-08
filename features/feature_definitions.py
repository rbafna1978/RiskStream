"""
Shared feature registry — single source of truth for both offline and online pipelines.

Both pipelines must import constants and specs from here. Any divergence between
this file and pipeline implementations creates training/serving skew.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FeatureSource = Literal["transaction", "card_rolling", "merchant_historical", "merchant_rolling"]

WINDOW_1H_SECS: int = 3_600
WINDOW_24H_SECS: int = 86_400

# Default used when a card has no prior transactions
DEFAULT_TIME_SINCE_LAST_TX: float = 86_400.0

# Default merchant fraud rate when merchant is not in the lookup table
DEFAULT_MERCHANT_FRAUD_RATE: float = 0.0


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    description: str
    dtype: str  # "float64", "int64", "bool"
    source: FeatureSource


FEATURE_REGISTRY: list[FeatureSpec] = [
    # ── Transaction-level (no state needed, computed directly from the raw row) ──
    FeatureSpec("amount_log",            "log1p of transaction amount",                      "float64", "transaction"),
    FeatureSpec("hour_of_day",           "hour 0-23 extracted from transaction timestamp",   "int64",   "transaction"),
    FeatureSpec("day_of_week",           "day-of-week 0 (Mon) – 6 (Sun)",                   "int64",   "transaction"),
    FeatureSpec("is_weekend",            "True if day_of_week >= 5",                         "bool",    "transaction"),
    FeatureSpec("amount_to_limit_ratio", "amount / card credit_limit",                       "float64", "transaction"),
    # ── Card rolling aggregates (shared between offline and online) ──
    FeatureSpec("tx_count_1h",           "card tx count in the last 1 h (excl. current)",   "int64",   "card_rolling"),
    FeatureSpec("tx_count_24h",          "card tx count in the last 24 h (excl. current)",  "int64",   "card_rolling"),
    FeatureSpec("tx_amount_sum_1h",      "sum of card tx amounts in last 1 h",               "float64", "card_rolling"),
    FeatureSpec("tx_amount_avg_24h",     "mean of card tx amounts in last 24 h",             "float64", "card_rolling"),
    FeatureSpec("tx_amount_std_24h",     "population std of card tx amounts in last 24 h; 0.0 if ≤1 tx", "float64", "card_rolling"),
    FeatureSpec("time_since_last_tx",    "seconds since last tx for this card",              "float64", "card_rolling"),
    # ── Merchant features ──
    FeatureSpec("merchant_fraud_rate_historical", "historical fraud rate (offline only)",   "float64", "merchant_historical"),
    FeatureSpec("merchant_tx_count_24h", "merchant tx count in the last 24 h",              "int64",   "merchant_rolling"),
]

FEATURE_NAMES: list[str] = [f.name for f in FEATURE_REGISTRY]

# Features that must match between offline and online pipelines (for parity tests)
SHARED_CARD_ROLLING_FEATURES: list[str] = [
    "tx_count_1h",
    "tx_count_24h",
    "tx_amount_sum_1h",
    "tx_amount_avg_24h",
    "tx_amount_std_24h",
    "time_since_last_tx",
]
SHARED_MERCHANT_ROLLING_FEATURES: list[str] = ["merchant_tx_count_24h"]


# ─── Shared computation helpers ──────────────────────────────────────────────


def compute_std(amounts: list[float]) -> float:
    """Population std; returns 0.0 for 0 or 1 elements."""
    n = len(amounts)
    if n <= 1:
        return 0.0
    mean = sum(amounts) / n
    variance = sum((a - mean) ** 2 for a in amounts) / n
    return variance ** 0.5


def compute_card_rolling_features(
    history_timestamps: list[float],  # epoch seconds, sorted ascending, strictly before current tx
    history_amounts: list[float],
    current_ts: float,
) -> dict[str, float | int]:
    """
    Compute all card rolling features from an in-memory sorted history.

    history_timestamps and history_amounts contain entries STRICTLY BEFORE current_ts.
    Both lists are sorted by timestamp ascending.
    """
    import bisect

    # Window lower bounds (inclusive)
    lo_1h = bisect.bisect_left(history_timestamps, current_ts - WINDOW_1H_SECS)
    lo_24h = bisect.bisect_left(history_timestamps, current_ts - WINDOW_24H_SECS)
    n = len(history_timestamps)

    counts_1h = n - lo_1h
    counts_24h = n - lo_24h
    amounts_1h = history_amounts[lo_1h:]
    amounts_24h = history_amounts[lo_24h:]

    if n > 0:
        time_since = current_ts - history_timestamps[-1]
    else:
        time_since = DEFAULT_TIME_SINCE_LAST_TX

    return {
        "tx_count_1h":          counts_1h,
        "tx_count_24h":         counts_24h,
        "tx_amount_sum_1h":     sum(amounts_1h),
        "tx_amount_avg_24h":    sum(amounts_24h) / counts_24h if counts_24h else 0.0,
        "tx_amount_std_24h":    compute_std(amounts_24h),
        "time_since_last_tx":   time_since,
    }
