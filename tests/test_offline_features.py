"""
Tests for the offline feature pipeline.

Requires PostgreSQL. Loads its own transactions into the test database, so it
does not depend on init having run or on which test module ran before it.
Tests skip automatically when Postgres is unreachable.
"""

from __future__ import annotations

import math
import os
import random
import tempfile
from datetime import date, datetime, timedelta, timezone

import pyarrow.parquet as pq
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

TEST_DB_URL = os.environ["TEST_DATABASE_URL"]  # set by conftest, never the app database

N_TRANSACTIONS = 50_000

PARQUET_COLUMNS = {
    "transaction_id", "is_fraud",
    "amount_log", "hour_of_day", "day_of_week", "is_weekend",
    "amount_to_limit_ratio",
    "tx_count_1h", "tx_count_24h", "tx_amount_sum_1h",
    "tx_amount_avg_24h", "tx_amount_std_24h", "time_since_last_tx",
    "tx_count_7d", "tx_amount_avg_7d", "tx_amount_std_7d",
    "merchant_fraud_rate_historical", "merchant_tx_count_24h",
    "amount_vs_avg_ratio", "amount_z_score",
    "amount_vs_7d_avg", "amount_7d_z_score",
    "tx_velocity_ratio", "is_round_amount",
}


@pytest.fixture(scope="module")
def db_engine():
    try:
        engine = create_engine(TEST_DB_URL, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        yield engine
        engine.dispose()
    except OperationalError:
        pytest.skip("PostgreSQL not reachable — skipping offline feature tests")


@pytest.fixture(scope="module")
def loaded_transactions(db_engine):
    """50k transactions over 9 days: same per-card density as 500k over 90 days."""
    from ingestion.loader import run_ingestion

    truncate = text("TRUNCATE TABLE transactions, cards, merchant_features CASCADE")
    with db_engine.begin() as conn:
        conn.execute(truncate)
    run_ingestion(
        n_transactions=N_TRANSACTIONS,
        start_date=date(2024, 1, 1),
        end_date=date(2024, 1, 9),
        database_url=TEST_DB_URL,
        seed=42,
    )
    yield
    with db_engine.begin() as conn:
        conn.execute(truncate)


@pytest.fixture(scope="module")
def ensure_merchant_stats(loaded_transactions):
    """Ensure merchant_features is populated before pipeline runs."""
    from features.offline.compute_merchant_stats import compute_merchant_stats
    compute_merchant_stats(TEST_DB_URL)


@pytest.fixture(scope="module")
def parquet_path(db_engine, ensure_merchant_stats, tmp_path_factory):
    from features.offline.pipeline import run_offline_pipeline
    out_dir = str(tmp_path_factory.mktemp("features"))
    path = run_offline_pipeline(database_url=TEST_DB_URL, output_dir=out_dir)
    return path


# ── Parquet structure ─────────────────────────────────────────────────────────


def test_parquet_row_count(parquet_path):
    tbl = pq.read_table(parquet_path)
    assert len(tbl) == N_TRANSACTIONS


def test_parquet_has_all_columns(parquet_path):
    tbl = pq.read_table(parquet_path)
    actual = set(tbl.schema.names)
    missing = PARQUET_COLUMNS - actual
    assert not missing, f"Missing columns: {missing}"


def test_no_null_values(parquet_path):
    tbl = pq.read_table(parquet_path)
    for col in tbl.schema.names:
        null_count = tbl[col].null_count
        assert null_count == 0, f"Column '{col}' has {null_count} nulls"


def test_amount_log_is_positive(parquet_path):
    tbl = pq.read_table(parquet_path, columns=["amount_log"])
    vals = tbl["amount_log"].to_pylist()
    assert all(v >= 0 for v in vals), "amount_log should be >= 0 (log1p of positive amount)"


def test_hour_of_day_range(parquet_path):
    tbl = pq.read_table(parquet_path, columns=["hour_of_day"])
    vals = tbl["hour_of_day"].to_pylist()
    assert all(0 <= v <= 23 for v in vals)


def test_day_of_week_range(parquet_path):
    tbl = pq.read_table(parquet_path, columns=["day_of_week"])
    vals = tbl["day_of_week"].to_pylist()
    assert all(0 <= v <= 6 for v in vals)


def test_is_weekend_consistent_with_day_of_week(parquet_path):
    tbl = pq.read_table(parquet_path, columns=["day_of_week", "is_weekend"])
    for dow, is_wknd in zip(tbl["day_of_week"].to_pylist(), tbl["is_weekend"].to_pylist()):
        expected = dow >= 5
        assert is_wknd == expected, f"dow={dow} but is_weekend={is_wknd}"


def test_amount_to_limit_ratio_positive(parquet_path):
    tbl = pq.read_table(parquet_path, columns=["amount_to_limit_ratio"])
    vals = tbl["amount_to_limit_ratio"].to_pylist()
    assert all(v >= 0 for v in vals)


def test_rolling_counts_non_negative(parquet_path):
    tbl = pq.read_table(parquet_path, columns=["tx_count_1h", "tx_count_24h"])
    for col in ["tx_count_1h", "tx_count_24h"]:
        assert all(v >= 0 for v in tbl[col].to_pylist())


def test_1h_count_le_24h_count(parquet_path):
    tbl = pq.read_table(parquet_path, columns=["tx_count_1h", "tx_count_24h"])
    for c1h, c24h in zip(tbl["tx_count_1h"].to_pylist(), tbl["tx_count_24h"].to_pylist()):
        assert c1h <= c24h, f"1h count ({c1h}) > 24h count ({c24h})"


def test_std_zero_for_single_tx(parquet_path):
    """Rows where tx_count_24h == 1 must have std == 0.0."""
    tbl = pq.read_table(parquet_path, columns=["tx_count_24h", "tx_amount_std_24h"])
    for cnt, std in zip(tbl["tx_count_24h"].to_pylist(), tbl["tx_amount_std_24h"].to_pylist()):
        if cnt <= 1:
            assert std == 0.0, f"std should be 0.0 for {cnt} txns in window, got {std}"


# ── Point-in-time correctness spot-check ─────────────────────────────────────


def test_point_in_time_correctness(parquet_path, db_engine):
    """
    For 1,000 random sampled transactions, verify that their rolling aggregate
    features reflect ONLY transactions with strictly earlier timestamps.
    """
    import pyarrow.parquet as pq

    tbl = pq.read_table(parquet_path)
    n = len(tbl)
    rng = random.Random(2024)
    sample_indices = rng.sample(range(n), min(1000, n))

    # Load raw transactions for verification
    with db_engine.connect() as conn:
        raw = conn.execute(text("""
            SELECT t.transaction_id::text, t.card_id, t.amount::double precision,
                   EXTRACT(EPOCH FROM t.timestamp)::double precision AS ts_epoch
            FROM transactions t
            ORDER BY t.timestamp ASC, t.transaction_id ASC
        """)).fetchall()

    # Build per-card sorted history for independent verification
    # Process first MAX_IDX rows so we can spot-check any index
    max_idx = max(sample_indices) + 1
    card_ts:  dict[str, list[float]] = {}
    card_amt: dict[str, list[float]] = {}
    # history snapshots at each index position (only for sampled indices)
    snapshots: dict[int, tuple[list[float], list[float], float]] = {}

    sampled_set = set(sample_indices)
    for i in range(max_idx):
        row = raw[i]
        cid   = row[1]
        amt   = row[2]
        ts    = row[3]
        if i in sampled_set:
            snapshots[i] = (
                list(card_ts.get(cid, [])),
                list(card_amt.get(cid, [])),
                ts,
            )
        if cid not in card_ts:
            card_ts[cid] = []
            card_amt[cid] = []
        card_ts[cid].append(ts)
        card_amt[cid].append(amt)

    from features.feature_definitions import compute_card_rolling_features, WINDOW_1H_SECS, WINDOW_24H_SECS
    import bisect

    txn_ids = tbl["transaction_id"].to_pylist()
    cnt_1h   = tbl["tx_count_1h"].to_pylist()
    cnt_24h  = tbl["tx_count_24h"].to_pylist()
    sum_1h   = tbl["tx_amount_sum_1h"].to_pylist()

    for i in sample_indices:
        hist_ts, hist_amt, ts = snapshots[i]
        expected = compute_card_rolling_features(hist_ts, hist_amt, ts)

        assert expected["tx_count_1h"]  == cnt_1h[i],  (
            f"Row {i}: tx_count_1h expected {expected['tx_count_1h']}, got {cnt_1h[i]}"
        )
        assert expected["tx_count_24h"] == cnt_24h[i], (
            f"Row {i}: tx_count_24h expected {expected['tx_count_24h']}, got {cnt_24h[i]}"
        )
        assert abs(expected["tx_amount_sum_1h"] - sum_1h[i]) < 1e-4, (
            f"Row {i}: tx_amount_sum_1h expected {expected['tx_amount_sum_1h']}, got {sum_1h[i]}"
        )


# ── Merchant stats ────────────────────────────────────────────────────────────


def test_compute_merchant_stats_populates_table(db_engine, ensure_merchant_stats):
    with db_engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM merchant_features")).scalar()
    assert count > 0, "merchant_features table is empty after compute_merchant_stats"


def test_merchant_fraud_rates_in_valid_range(db_engine, ensure_merchant_stats):
    with db_engine.connect() as conn:
        rows = conn.execute(
            text("SELECT fraud_rate FROM merchant_features")
        ).fetchall()
    for (rate,) in rows:
        assert 0.0 <= float(rate) <= 1.0, f"Invalid fraud_rate: {rate}"


# ── Feature parity: offline vs online ────────────────────────────────────────


def test_feature_parity_offline_vs_online():
    """
    Feed a controlled sequence of transactions through both pipelines.
    Rolling features must match within 1e-6 tolerance.
    """
    import redis as redis_lib
    from features.online.pipeline import OnlinePipeline
    from features.feature_definitions import compute_card_rolling_features, compute_std

    # Check Redis reachability
    try:
        r = redis_lib.from_url(os.environ["REDIS_URL"])
        r.ping()
    except Exception:
        pytest.skip("Redis not reachable — skipping parity test")

    pipeline = OnlinePipeline()
    CARD_ID    = "PARITY_CARD_001"
    MERCH_ID   = "PARITY_MER_001"

    # Clean up any stale state
    pipeline.flush_card(CARD_ID)
    pipeline.flush_merchant(MERCH_ID)

    # Build a controlled sequence: 20 transactions over 48 hours
    base_ts = datetime(2024, 3, 1, 12, 0, 0, tzinfo=timezone.utc)
    rng = random.Random(7)
    transactions = []
    t = base_ts
    for i in range(20):
        t = t + timedelta(minutes=rng.randint(10, 200))
        transactions.append({
            "transaction_id": f"parity-txn-{i:04d}",
            "card_id":        CARD_ID,
            "merchant_id":    MERCH_ID,
            "amount":         round(rng.uniform(5.0, 500.0), 2),
            "timestamp":      t,
        })

    # Run both pipelines side-by-side
    offline_card_hist_ts:  list[float] = []
    offline_card_hist_amt: list[float] = []
    offline_merch_hist_ts: list[float] = []

    TOLERANCE = 1e-6

    for txn in transactions:
        ts_epoch = txn["timestamp"].timestamp()
        amount   = float(txn["amount"])

        # Offline features (computed from in-memory history BEFORE appending)
        offline_card = compute_card_rolling_features(
            offline_card_hist_ts, offline_card_hist_amt, ts_epoch
        )
        import bisect
        lo = bisect.bisect_left(offline_merch_hist_ts, ts_epoch - 86400)
        offline_merch_count = len(offline_merch_hist_ts) - lo

        # Online features (read from Redis BEFORE updating)
        online_card   = pipeline.get_card_features(CARD_ID, txn["timestamp"])
        online_merch  = pipeline.get_merchant_features(MERCH_ID, txn["timestamp"])

        # Compare card rolling features
        for feat in ["tx_count_1h", "tx_count_24h"]:
            assert offline_card[feat] == online_card[feat], (
                f"Parity fail on {feat}: offline={offline_card[feat]}, online={online_card[feat]}"
            )
        for feat in ["tx_count_7d"]:
            assert offline_card[feat] == online_card[feat], (
                f"Parity fail on {feat}: offline={offline_card[feat]}, online={online_card[feat]}"
            )
        for feat in ["tx_amount_sum_1h", "tx_amount_avg_24h", "tx_amount_std_24h", "time_since_last_tx",
                     "tx_amount_avg_7d", "tx_amount_std_7d"]:
            assert abs(offline_card[feat] - online_card[feat]) < TOLERANCE, (
                f"Parity fail on {feat}: offline={offline_card[feat]:.8f}, online={online_card[feat]:.8f}"
            )

        # Compare merchant count
        assert offline_merch_count == online_merch["merchant_tx_count_24h"], (
            f"Parity fail on merchant_tx_count_24h: offline={offline_merch_count}, "
            f"online={online_merch['merchant_tx_count_24h']}"
        )

        # Now update both histories
        offline_card_hist_ts.append(ts_epoch)
        offline_card_hist_amt.append(amount)
        offline_merch_hist_ts.append(ts_epoch)

        pipeline.update_card_aggregates(txn)
        pipeline.update_merchant_aggregates(txn)

    # Cleanup
    pipeline.flush_card(CARD_ID)
    pipeline.flush_merchant(MERCH_ID)
