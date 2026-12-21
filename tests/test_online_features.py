"""
Tests for the online Redis feature pipeline.

Requires a running Redis instance. Tests skip automatically when unreachable.
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from config.settings import settings

REDIS_URL = settings.redis_url

TEST_CARD_ID   = "TEST_CARD_ONLINE_001"
TEST_MERCH_ID  = "TEST_MERCH_ONLINE_001"


@pytest.fixture(scope="module")
def pipeline():
    import redis as redis_lib
    try:
        r = redis_lib.from_url(REDIS_URL)
        r.ping()
    except Exception:
        pytest.skip("Redis not reachable — skipping online feature tests")

    from features.online.pipeline import OnlinePipeline
    p = OnlinePipeline(REDIS_URL)
    # Clean any stale state from prior runs
    p.flush_card(TEST_CARD_ID)
    p.flush_merchant(TEST_MERCH_ID)
    yield p
    p.flush_card(TEST_CARD_ID)
    p.flush_merchant(TEST_MERCH_ID)


def _make_txn(
    card_id: str = TEST_CARD_ID,
    merch_id: str = TEST_MERCH_ID,
    amount: float = 100.0,
    ts: datetime | None = None,
) -> dict:
    return {
        "transaction_id": str(uuid.uuid4()),
        "card_id":        card_id,
        "merchant_id":    merch_id,
        "amount":         amount,
        "timestamp":      ts or datetime.now(tz=timezone.utc),
    }


# ── Initial state (no history) ────────────────────────────────────────────────


def test_empty_card_returns_zero_counts(pipeline):
    now = datetime.now(tz=timezone.utc)
    feats = pipeline.get_card_features(TEST_CARD_ID, now)
    assert feats["tx_count_1h"]  == 0
    assert feats["tx_count_24h"] == 0
    assert feats["tx_amount_sum_1h"]  == 0.0
    assert feats["tx_amount_avg_24h"] == 0.0
    assert feats["tx_amount_std_24h"] == 0.0


def test_empty_card_returns_default_time_since(pipeline):
    from features.feature_definitions import DEFAULT_TIME_SINCE_LAST_TX
    now = datetime.now(tz=timezone.utc)
    feats = pipeline.get_card_features(TEST_CARD_ID, now)
    assert feats["time_since_last_tx"] == DEFAULT_TIME_SINCE_LAST_TX


def test_empty_merchant_returns_zero_count(pipeline):
    now = datetime.now(tz=timezone.utc)
    feats = pipeline.get_merchant_features(TEST_MERCH_ID, now)
    assert feats["merchant_tx_count_24h"] == 0


# ── Single transaction ────────────────────────────────────────────────────────


def test_single_tx_increments_counts(pipeline):
    base = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
    txn = _make_txn(amount=50.0, ts=base)
    pipeline.update_card_aggregates(txn)

    query_ts = base + timedelta(seconds=1)
    feats = pipeline.get_card_features(TEST_CARD_ID, query_ts)

    assert feats["tx_count_1h"]     == 1
    assert feats["tx_count_24h"]    == 1
    assert abs(feats["tx_amount_sum_1h"]  - 50.0) < 1e-6
    assert abs(feats["tx_amount_avg_24h"] - 50.0) < 1e-6
    assert feats["tx_amount_std_24h"] == 0.0   # only 1 tx → std is 0


def test_time_since_last_tx_after_one_update(pipeline):
    # After the single tx from the previous test (base = 2024-06-01 10:00:00)
    base      = datetime(2024, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
    query_ts  = base + timedelta(seconds=300)
    feats     = pipeline.get_card_features(TEST_CARD_ID, query_ts)
    assert abs(feats["time_since_last_tx"] - 300.0) < 1.0   # within 1 second tolerance


# ── Multiple transactions ─────────────────────────────────────────────────────


def test_multiple_txns_correct_window_counts(pipeline):
    """
    Add 3 transactions: one >24h ago, one 12h ago, one 30m ago.
    Only the latter two should appear in 24h window; only last in 1h window.
    """
    pipeline.flush_card(TEST_CARD_ID)

    now = datetime(2024, 6, 2, 12, 0, 0, tzinfo=timezone.utc)
    txn_old     = _make_txn(amount=10.0, ts=now - timedelta(hours=25))
    txn_12h     = _make_txn(amount=20.0, ts=now - timedelta(hours=12))
    txn_30m     = _make_txn(amount=30.0, ts=now - timedelta(minutes=30))

    pipeline.update_card_aggregates(txn_old)
    pipeline.update_card_aggregates(txn_12h)
    pipeline.update_card_aggregates(txn_30m)

    feats = pipeline.get_card_features(TEST_CARD_ID, now)

    assert feats["tx_count_24h"]   == 2,   f"Expected 2 in 24h, got {feats['tx_count_24h']}"
    assert feats["tx_count_1h"]    == 1,   f"Expected 1 in 1h, got {feats['tx_count_1h']}"
    assert abs(feats["tx_amount_sum_1h"]  - 30.0) < 1e-6
    assert abs(feats["tx_amount_avg_24h"] - 25.0) < 1e-6   # (20+30)/2


def test_std_correct_for_multiple_txns(pipeline):
    """std(20, 30) population = 5.0"""
    now = datetime(2024, 6, 2, 12, 0, 0, tzinfo=timezone.utc)
    feats = pipeline.get_card_features(TEST_CARD_ID, now)
    assert abs(feats["tx_amount_std_24h"] - 5.0) < 1e-6


# ── Merchant features ─────────────────────────────────────────────────────────


def test_merchant_count_increments(pipeline):
    pipeline.flush_merchant(TEST_MERCH_ID)

    now = datetime(2024, 6, 3, 9, 0, 0, tzinfo=timezone.utc)
    for i in range(5):
        txn = _make_txn(ts=now - timedelta(hours=i))
        pipeline.update_merchant_aggregates(txn)

    feats = pipeline.get_merchant_features(TEST_MERCH_ID, now)
    assert feats["merchant_tx_count_24h"] == 5


def test_merchant_count_excludes_old_txns(pipeline):
    pipeline.flush_merchant(TEST_MERCH_ID)

    now = datetime(2024, 6, 3, 9, 0, 0, tzinfo=timezone.utc)
    # 2 outside 24h window, 3 inside
    for hours_ago in [26, 25, 1, 2, 3]:
        txn = _make_txn(ts=now - timedelta(hours=hours_ago))
        pipeline.update_merchant_aggregates(txn)

    feats = pipeline.get_merchant_features(TEST_MERCH_ID, now)
    assert feats["merchant_tx_count_24h"] == 3


# ── TTL ───────────────────────────────────────────────────────────────────────


def test_card_key_has_ttl(pipeline):
    import redis as redis_lib
    r = redis_lib.from_url(REDIS_URL, decode_responses=True)

    pipeline.flush_card(TEST_CARD_ID)
    txn = _make_txn(amount=10.0, ts=datetime.now(tz=timezone.utc))
    pipeline.update_card_aggregates(txn)

    key = f"riskstream:card:{TEST_CARD_ID}:tx_history"
    ttl = r.ttl(key)
    assert ttl > 0, f"Expected positive TTL, got {ttl}"
    assert ttl <= 8 * 24 * 3600, f"TTL {ttl} exceeds 8-day maximum"


# ── Latency benchmark ─────────────────────────────────────────────────────────


def test_get_card_features_under_5ms(pipeline):
    """
    get_card_features must complete in under 5ms (median over 100 calls).
    """
    pipeline.flush_card(TEST_CARD_ID)

    # Seed with 50 transactions in the last 24h
    base = datetime(2024, 6, 4, 12, 0, 0, tzinfo=timezone.utc)
    for i in range(50):
        txn = _make_txn(amount=float(10 + i), ts=base - timedelta(minutes=i * 20))
        pipeline.update_card_aggregates(txn)

    query_ts = base + timedelta(seconds=1)
    timings: list[float] = []
    for _ in range(100):
        t0 = time.perf_counter()
        pipeline.get_card_features(TEST_CARD_ID, query_ts)
        timings.append(time.perf_counter() - t0)

    timings.sort()
    median_ms = timings[len(timings) // 2] * 1000
    assert median_ms < 5.0, f"get_card_features median latency {median_ms:.2f}ms exceeds 5ms target"


# ── Uses pipelined commands (structural check) ────────────────────────────────


def test_get_card_features_uses_pipeline():
    """
    Verify that get_card_features executes via a Redis pipeline object.
    We monkey-patch the redis client to confirm pipeline() is called.
    """
    import redis as redis_lib
    try:
        r = redis_lib.from_url(REDIS_URL)
        r.ping()
    except Exception:
        pytest.skip("Redis not reachable")

    from features.online.pipeline import OnlinePipeline
    p = OnlinePipeline(REDIS_URL)

    pipeline_called = []
    original_pipeline = p._redis.pipeline

    def mock_pipeline(*args, **kwargs):
        pipeline_called.append(True)
        return original_pipeline(*args, **kwargs)

    p._redis.pipeline = mock_pipeline  # type: ignore[method-assign]
    p.get_card_features(TEST_CARD_ID, datetime.now(tz=timezone.utc))

    assert pipeline_called, "get_card_features did not call redis.pipeline()"
