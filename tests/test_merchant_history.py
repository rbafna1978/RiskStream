"""The merchant fraud rate may only use labels that were known when the transaction happened."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from config.settings import settings
from features.feature_definitions import LABEL_DELAY_SECS
from features.merchant_history import MerchantFraudHistory, load_merchant_history

DAY = 86_400.0
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
FLIP_FROM = START + timedelta(days=20, hours=1)


def test_rate_counts_only_labels_that_have_arrived() -> None:
    history = MerchantFraudHistory()
    history.add("M", 0.0, True)
    history.add("M", 1 * DAY, False)
    history.add("M", 2 * DAY, True)

    assert history.rate("M", LABEL_DELAY_SECS) == 0.0  # the first label arrives now, not before
    assert history.rate("M", LABEL_DELAY_SECS + 1) == 1.0
    assert history.rate("M", LABEL_DELAY_SECS + 1 * DAY + 1) == 0.5
    assert history.rate("M", LABEL_DELAY_SECS + 2 * DAY + 1) == pytest.approx(2 / 3)
    assert history.rate("NEVER_SEEN", 100 * DAY) == 0.0


@pytest.fixture()
def forty_days():
    """One merchant, four transactions a day for 40 days, every fifth one fraud."""
    engine = create_engine(settings.database_url)
    rows = [
        {"id": f"00000000-0000-0000-0000-0000000003{n:02x}", "ts": START + timedelta(hours=6 * n), "f": n % 5 == 0}
        for n in range(160)
    ]
    try:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE transactions, cards CASCADE"))
            conn.execute(text("INSERT INTO cards VALUES ('MH_CARD', 'visa', 5000, 'USA')"))
            conn.execute(
                text(
                    "INSERT INTO transactions (transaction_id, card_id, merchant_id, merchant_category,"
                    " amount, timestamp, is_fraud) VALUES (:id, 'MH_CARD', 'MH_MER', 'x', 10, :ts, :f)"
                ),
                rows,
            )
    except OperationalError:
        pytest.skip("PostgreSQL not reachable")
    yield engine
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE transactions, cards CASCADE"))
    engine.dispose()


def _offline_rates(out: Path) -> list[float]:
    from features.offline.pipeline import run_offline_pipeline

    table = pq.read_table(run_offline_pipeline(output_dir=str(out)))
    return table["merchant_fraud_rate_historical"].to_pylist()


def test_changing_future_labels_never_changes_earlier_features(forty_days, tmp_path) -> None:
    """Flip every label from day 20 on. No feature may move until those labels arrive."""
    before = _offline_rates(tmp_path / "a")
    with forty_days.begin() as conn:
        conn.execute(text("UPDATE transactions SET is_fraud = NOT is_fraud WHERE timestamp >= :t"), {"t": FLIP_FROM})
    after = _offline_rates(tmp_path / "b")

    times = [START + timedelta(hours=6 * n) for n in range(160)]
    known_from = FLIP_FROM + timedelta(seconds=LABEL_DELAY_SECS)
    early = [i for i, t in enumerate(times) if t <= known_from]
    late = [i for i, t in enumerate(times) if t > known_from + timedelta(days=1)]
    assert [before[i] for i in early] == [after[i] for i in early]
    assert all(before[i] != after[i] for i in late)  # the labels do count once they arrive
    assert before[-1] > 0


def test_online_history_matches_offline_for_every_transaction(forty_days, tmp_path) -> None:
    """Serving holds all labels in memory at once, including ones from the future."""
    offline = _offline_rates(tmp_path)
    online = load_merchant_history()
    assert [online.rate("MH_MER", (START + timedelta(hours=6 * n)).timestamp()) for n in range(160)] == offline
