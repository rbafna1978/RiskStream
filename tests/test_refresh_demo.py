from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from config.settings import settings
from features.online.pipeline import OnlinePipeline


def test_refresh_moves_history_up_to_now_in_whole_weeks():
    from scripts.refresh_demo import refresh

    old = datetime.now(timezone.utc) - timedelta(days=100)
    engine = create_engine(settings.database_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE transactions, cards CASCADE"))
            conn.execute(text("INSERT INTO cards VALUES ('RF_CARD', 'visa', 5000, 'USA')"))
            for n in range(20):  # one a day
                conn.execute(
                    text(
                        "INSERT INTO transactions (transaction_id, card_id, merchant_id, merchant_category,"
                        " amount, timestamp, is_fraud) VALUES (:id, 'RF_CARD', 'RF_MER', 'x', 10, :ts, false)"
                    ),
                    {"id": f"00000000-0000-0000-0000-0000000001{n:02d}", "ts": old - timedelta(days=n)},
                )
    except OperationalError:
        pytest.skip("PostgreSQL not reachable")
    pipeline = OnlinePipeline()
    pipeline.flush_card("RF_CARD")

    assert refresh() == 15  # 100 days -> 105 days, so the newest row is 5 days ahead
    assert refresh() == 0  # already current
    with engine.connect() as conn:
        newest = conn.execute(text("SELECT MAX(timestamp) FROM transactions")).scalar()
    assert newest - old == timedelta(weeks=15)

    feats = pipeline.get_card_features("RF_CARD", datetime.now(timezone.utc))
    assert feats["tx_count_7d"] == 7

    pipeline.flush_card("RF_CARD")
    pipeline.flush_merchant("RF_MER")
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE transactions, cards CASCADE"))
    engine.dispose()
