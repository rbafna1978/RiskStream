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
WINDOW_7D_SECS: int = 7 * 86_400  # 604_800

# Cap applied to amount_7d_z_score so extreme/degenerate stds can't produce ±inf
AMOUNT_7D_Z_SCORE_CAP: float = 10.0

# Default used when a card has no prior transactions
DEFAULT_TIME_SINCE_LAST_TX: float = 86_400.0

# How long after a transaction we assume its fraud label is known. The data has no
# label time, and fraud is usually confirmed by a cardholder dispute days later.
LABEL_DELAY_SECS: float = 7 * 86_400.0

# Rate for a merchant with no labelled transactions yet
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
    FeatureSpec("tx_amount_std_24h",     "population std of card tx amounts in last 24 h; 0.0 if <=1 tx", "float64", "card_rolling"),
    FeatureSpec("time_since_last_tx",    "seconds since last tx for this card",              "float64", "card_rolling"),
    # ── 7-day behavioral baseline (per-card personalization) ──
    FeatureSpec("tx_count_7d",           "card tx count in the last 7 d (excl. current)",   "int64",   "card_rolling"),
    FeatureSpec("tx_amount_avg_7d",      "mean of card tx amounts in last 7 d; 0.0 if none", "float64", "card_rolling"),
    FeatureSpec("tx_amount_std_7d",      "population std of card tx amounts in last 7 d; 0.0 if <=1 tx", "float64", "card_rolling"),
    # ── Merchant features ──
    FeatureSpec("merchant_fraud_rate_historical", "share of merchant txs known to be fraud at tx time", "float64", "merchant_historical"),
    FeatureSpec("merchant_tx_count_24h", "merchant tx count in the last 24 h",              "int64",   "merchant_rolling"),
    # ── Behavioral deviation features ──
    FeatureSpec("amount_vs_avg_ratio",   "amount / 24h avg; 1.0 when no prior history",     "float64", "card_rolling"),
    FeatureSpec("amount_z_score",        "(amount - 24h avg) / (24h std + 1); 0.0 if <2 tx","float64", "card_rolling"),
    FeatureSpec("amount_vs_7d_avg",      "amount / 7d avg; 1.0 when no 7d history (key personalization signal)", "float64", "card_rolling"),
    FeatureSpec("amount_7d_z_score",     "(amount - 7d mean) / 7d std, capped ±10; 0.0 if 7d std==0", "float64", "card_rolling"),
    FeatureSpec("tx_velocity_ratio",     "tx_count_1h / (tx_count_24h + 1); burst detector","float64", "card_rolling"),
    FeatureSpec("is_round_amount",       "1.0 if amount is a multiple of 100",               "float64", "transaction"),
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
    "tx_count_7d",
    "tx_amount_avg_7d",
    "tx_amount_std_7d",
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
    lo_7d = bisect.bisect_left(history_timestamps, current_ts - WINDOW_7D_SECS)
    n = len(history_timestamps)

    counts_1h = n - lo_1h
    counts_24h = n - lo_24h
    counts_7d = n - lo_7d
    amounts_1h = history_amounts[lo_1h:]
    amounts_24h = history_amounts[lo_24h:]
    amounts_7d = history_amounts[lo_7d:]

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
        "tx_count_7d":          counts_7d,
        "tx_amount_avg_7d":     sum(amounts_7d) / counts_7d if counts_7d else 0.0,
        "tx_amount_std_7d":     compute_std(amounts_7d),
    }


def compute_behavioral_deviation_features(
    amount: float,
    avg_24h: float,
    std_24h: float,
    count_24h: int,
    count_1h: int = 0,
) -> dict[str, float]:
    """
    Compute features capturing deviation from a card's recent spending baseline.

    amount_vs_avg_ratio: how many times larger this tx is vs the recent average.
        Returns 1.0 when there is no prior history (neutral).
    amount_z_score: standard-deviations above the recent mean.
        Returns 0.0 when fewer than 2 prior transactions exist (no meaningful std).
    """
    if count_24h > 0:
        ratio = amount / (avg_24h + 1e-6)
    else:
        ratio = 1.0

    if count_24h >= 2:
        z_score = (amount - avg_24h) / (std_24h + 1.0)
    else:
        z_score = 0.0

    tx_velocity_ratio = count_24h / (count_24h + 1) if count_24h > 0 else 0.0
    # Override with 1h burst ratio when we have 1h data
    if count_1h > 0 and count_24h > 0:
        tx_velocity_ratio = count_1h / (count_24h + 1)

    return {
        "amount_vs_avg_ratio": ratio,
        "amount_z_score":      z_score,
        "tx_velocity_ratio":   tx_velocity_ratio,
    }


def compute_7d_deviation_features(
    amount: float,
    avg_7d: float,
    std_7d: float,
    count_7d: int,
) -> dict[str, float]:
    """
    Personalization features comparing the current amount to the card's own
    7-day spending baseline.

    amount_vs_7d_avg: ratio of current amount to the 7-day average.
        Returns 1.0 when the card has no 7-day history (neutral). A $500 tx on a
        card whose 7-day average is $4 yields a ratio of ~125 — a strong signal.
    amount_7d_z_score: standard-deviations above the 7-day mean, capped at ±10.
        Returns 0.0 when the 7-day std is 0 (single tx or identical amounts).
    """
    if count_7d > 0:
        ratio = amount / (avg_7d + 1e-6)
    else:
        ratio = 1.0

    if std_7d > 0.0:
        z = (amount - avg_7d) / std_7d
        z = max(-AMOUNT_7D_Z_SCORE_CAP, min(AMOUNT_7D_Z_SCORE_CAP, z))
    else:
        z = 0.0

    return {
        "amount_vs_7d_avg":  ratio,
        "amount_7d_z_score": z,
    }
