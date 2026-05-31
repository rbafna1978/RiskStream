"""
Offline feature pipeline.

Produces a point-in-time correct training dataset from Postgres.
All rolling aggregates for a given transaction use only data from
transactions with strictly earlier timestamps — no future leakage.

Output: data/features/training_features.parquet
"""

from __future__ import annotations

import logging
import math
import os
from bisect import bisect_left
from datetime import timezone

import pyarrow as pa
import pyarrow.parquet as pq
from sqlalchemy import text

from config.settings import settings
from db.session import get_engine
from features.feature_definitions import (
    DEFAULT_MERCHANT_FRAUD_RATE,
    DEFAULT_TIME_SINCE_LAST_TX,
    FEATURE_NAMES,
    WINDOW_1H_SECS,
    WINDOW_24H_SECS,
    compute_7d_deviation_features,
    compute_behavioral_deviation_features,
    compute_card_rolling_features,
    compute_std,
)

logger = logging.getLogger(__name__)

_LOAD_QUERY = text("""
    SELECT
        t.transaction_id::text,
        t.card_id,
        t.merchant_id,
        t.amount::double precision,
        EXTRACT(EPOCH FROM t.timestamp)::double precision AS ts_epoch,
        t.is_fraud,
        c.credit_limit::double precision
    FROM transactions t
    JOIN cards c ON t.card_id = c.card_id
    ORDER BY t.timestamp ASC, t.transaction_id ASC
""")

_MERCHANT_STATS_QUERY = text("""
    SELECT merchant_id, fraud_rate::double precision
    FROM merchant_features
""")


def _load_merchant_fraud_rates(database_url: str | None) -> dict[str, float]:
    engine = get_engine(database_url)
    with engine.connect() as conn:
        rows = conn.execute(_MERCHANT_STATS_QUERY).fetchall()
    return {row[0]: float(row[1]) for row in rows}


def run_offline_pipeline(
    database_url: str | None = None,
    output_dir: str | None = None,
) -> str:
    """
    Build training_features.parquet from Postgres transactions.

    Returns the path to the written Parquet file.
    """
    out_dir = output_dir or settings.features_output_dir
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "training_features.parquet")

    engine = get_engine(database_url)

    logger.info("Loading transactions from Postgres…")
    with engine.connect() as conn:
        rows = conn.execute(_LOAD_QUERY).fetchall()

    n = len(rows)
    logger.info("Loaded %d transactions. Computing features…", n)

    merchant_fraud_rates = _load_merchant_fraud_rates(database_url)
    logger.info("Loaded fraud rates for %d merchants.", len(merchant_fraud_rates))

    # ── Output accumulators ──────────────────────────────────────────────────
    out_txn_ids:          list[str]   = [""] * n
    out_is_fraud:         list[bool]  = [False] * n
    out_amount_log:       list[float] = [0.0] * n
    out_hour_of_day:      list[int]   = [0] * n
    out_day_of_week:      list[int]   = [0] * n
    out_is_weekend:       list[bool]  = [False] * n
    out_amount_to_limit:  list[float] = [0.0] * n
    out_tx_count_1h:      list[int]   = [0] * n
    out_tx_count_24h:     list[int]   = [0] * n
    out_amount_sum_1h:    list[float] = [0.0] * n
    out_amount_avg_24h:   list[float] = [0.0] * n
    out_amount_std_24h:   list[float] = [0.0] * n
    out_time_since_last:  list[float] = [0.0] * n
    out_merch_fraud_rate: list[float] = [0.0] * n
    out_merch_count_24h:  list[int]   = [0] * n
    out_vs_avg_ratio:     list[float] = [1.0] * n
    out_z_score:          list[float] = [0.0] * n
    out_velocity_ratio:   list[float] = [0.0] * n
    out_is_round_amount:  list[float] = [0.0] * n
    out_tx_count_7d:      list[int]   = [0] * n
    out_amount_avg_7d:    list[float] = [0.0] * n
    out_amount_std_7d:    list[float] = [0.0] * n
    out_vs_7d_avg:        list[float] = [1.0] * n
    out_7d_z_score:       list[float] = [0.0] * n

    # ── Per-entity history (timestamps + amounts, sorted ascending) ──────────
    # card_id → (timestamps_list, amounts_list)
    card_ts:  dict[str, list[float]] = {}
    card_amt: dict[str, list[float]] = {}
    # merchant_id → timestamps_list  (only count needed for merchants)
    merch_ts: dict[str, list[float]] = {}

    LOG_EVERY = 50_000

    for i, row in enumerate(rows):
        txn_id, card_id, merch_id, amount, ts_epoch, is_fraud, credit_limit = (
            row[0], row[1], row[2], row[3], row[4], row[5], row[6]
        )

        # ── Retrieve per-entity history (empty on first encounter) ───────────
        c_ts  = card_ts.get(card_id)
        c_amt = card_amt.get(card_id)

        if c_ts is None:
            c_ts = []
            c_amt = []
            card_ts[card_id] = c_ts
            card_amt[card_id] = c_amt

        m_ts = merch_ts.get(merch_id)
        if m_ts is None:
            m_ts = []
            merch_ts[merch_id] = m_ts

        # ── Transaction-level features ───────────────────────────────────────
        import datetime as _dt
        # Reconstruct datetime for calendar features
        ts_dt = _dt.datetime.fromtimestamp(ts_epoch, tz=timezone.utc)

        out_txn_ids[i]         = txn_id
        out_is_fraud[i]        = bool(is_fraud)
        out_amount_log[i]      = math.log1p(amount)
        out_hour_of_day[i]     = ts_dt.hour
        out_day_of_week[i]     = ts_dt.weekday()
        out_is_weekend[i]      = ts_dt.weekday() >= 5
        out_amount_to_limit[i] = amount / credit_limit if credit_limit > 0 else 0.0

        # ── Card rolling features (uses history strictly before this tx) ──────
        rolling = compute_card_rolling_features(c_ts, c_amt, ts_epoch)
        out_tx_count_1h[i]     = rolling["tx_count_1h"]
        out_tx_count_24h[i]    = rolling["tx_count_24h"]
        out_amount_sum_1h[i]   = rolling["tx_amount_sum_1h"]
        out_amount_avg_24h[i]  = rolling["tx_amount_avg_24h"]
        out_amount_std_24h[i]  = rolling["tx_amount_std_24h"]
        out_time_since_last[i] = rolling["time_since_last_tx"]

        # ── Behavioral deviation features ────────────────────────────────────
        deviation = compute_behavioral_deviation_features(
            amount=amount,
            avg_24h=rolling["tx_amount_avg_24h"],
            std_24h=rolling["tx_amount_std_24h"],
            count_24h=rolling["tx_count_24h"],
            count_1h=rolling["tx_count_1h"],
        )
        out_vs_avg_ratio[i]    = deviation["amount_vs_avg_ratio"]
        out_z_score[i]         = deviation["amount_z_score"]
        out_velocity_ratio[i]  = deviation["tx_velocity_ratio"]
        out_is_round_amount[i] = 1.0 if (amount % 100 == 0 and amount >= 100) else 0.0

        # ── 7-day behavioral baseline + personalization features ─────────────
        out_tx_count_7d[i]   = rolling["tx_count_7d"]
        out_amount_avg_7d[i] = rolling["tx_amount_avg_7d"]
        out_amount_std_7d[i] = rolling["tx_amount_std_7d"]
        deviation_7d = compute_7d_deviation_features(
            amount=amount,
            avg_7d=rolling["tx_amount_avg_7d"],
            std_7d=rolling["tx_amount_std_7d"],
            count_7d=rolling["tx_count_7d"],
        )
        out_vs_7d_avg[i]  = deviation_7d["amount_vs_7d_avg"]
        out_7d_z_score[i] = deviation_7d["amount_7d_z_score"]

        # ── Merchant features ────────────────────────────────────────────────
        out_merch_fraud_rate[i] = merchant_fraud_rates.get(merch_id, DEFAULT_MERCHANT_FRAUD_RATE)

        lo_24h = bisect_left(m_ts, ts_epoch - WINDOW_24H_SECS)
        out_merch_count_24h[i] = len(m_ts) - lo_24h

        # ── Append to history AFTER computing features ───────────────────────
        c_ts.append(ts_epoch)
        c_amt.append(amount)
        m_ts.append(ts_epoch)

        if (i + 1) % LOG_EVERY == 0:
            logger.info("  Processed %d / %d rows (%.0f%%)", i + 1, n, 100 * (i + 1) / n)

    logger.info("Writing Parquet to %s…", out_path)

    table = pa.table({
        "transaction_id":                out_txn_ids,
        "is_fraud":                      out_is_fraud,
        "amount_log":                    out_amount_log,
        "hour_of_day":                   out_hour_of_day,
        "day_of_week":                   out_day_of_week,
        "is_weekend":                    out_is_weekend,
        "amount_to_limit_ratio":         out_amount_to_limit,
        "tx_count_1h":                   out_tx_count_1h,
        "tx_count_24h":                  out_tx_count_24h,
        "tx_amount_sum_1h":              out_amount_sum_1h,
        "tx_amount_avg_24h":             out_amount_avg_24h,
        "tx_amount_std_24h":             out_amount_std_24h,
        "time_since_last_tx":            out_time_since_last,
        "tx_count_7d":                   out_tx_count_7d,
        "tx_amount_avg_7d":              out_amount_avg_7d,
        "tx_amount_std_7d":              out_amount_std_7d,
        "merchant_fraud_rate_historical": out_merch_fraud_rate,
        "merchant_tx_count_24h":         out_merch_count_24h,
        "amount_vs_avg_ratio":           out_vs_avg_ratio,
        "amount_z_score":                out_z_score,
        "amount_vs_7d_avg":              out_vs_7d_avg,
        "amount_7d_z_score":             out_7d_z_score,
        "tx_velocity_ratio":             out_velocity_ratio,
        "is_round_amount":               out_is_round_amount,
    })

    pq.write_table(table, out_path, compression="snappy")
    logger.info("Done. Wrote %d rows, %d columns.", n, len(table.schema))
    return out_path


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    run_offline_pipeline()
