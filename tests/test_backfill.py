"""Redis must hold recent card history after init, or every card looks brand new."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import fakeredis
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from config.settings import settings
from features.online.pipeline import OnlinePipeline

NOW = datetime(2026, 1, 31, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def three_transactions():
    engine = create_engine(settings.database_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE transactions, cards CASCADE"))
            conn.execute(text("INSERT INTO cards VALUES ('BF_CARD', 'visa', 5000, 'USA')"))
            for n, age in enumerate([timedelta(days=9), timedelta(hours=5), timedelta(0)]):
                conn.execute(
                    text(
                        "INSERT INTO transactions (transaction_id, card_id, merchant_id, "
                        "merchant_category, amount, timestamp, is_fraud) VALUES "
                        "(:id, 'BF_CARD', 'BF_MER', 'grocery_pos', :amt, :ts, false)"
                    ),
                    {"id": f"00000000-0000-0000-0000-00000000000{n}", "amt": 10 * (n + 1), "ts": NOW - age},
                )
    except OperationalError:
        pytest.skip("PostgreSQL not reachable")
    yield
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE transactions, cards CASCADE"))
    engine.dispose()


def test_backfill_loads_last_7_days_only(three_transactions):
    from features.online.backfill import backfill_redis

    pipeline = OnlinePipeline()
    pipeline._redis = fakeredis.FakeRedis(decode_responses=True)

    assert backfill_redis(pipeline=pipeline) == 2  # the 9-day-old row is outside the window
    backfill_redis(pipeline=pipeline)  # idempotent

    query_ts = NOW + timedelta(seconds=1)
    feats = pipeline.get_card_features("BF_CARD", query_ts)
    assert feats["tx_count_7d"] == 2
    assert feats["tx_amount_avg_7d"] == 25.0
    assert pipeline.get_merchant_features("BF_MER", query_ts) == {"merchant_tx_count_24h": 2}
