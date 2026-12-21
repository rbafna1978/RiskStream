"""
Seed Redis with the last 7 days of transactions from Postgres.

Without this a fresh deployment starts with an empty online store, so every card
is scored as if it had no history. Idempotent: members are keyed by transaction_id.
"""

from __future__ import annotations

import logging

from sqlalchemy import text

from db.session import get_engine
from features.feature_definitions import WINDOW_7D_SECS
from features.online.pipeline import OnlinePipeline, _card_key, _merchant_key, _to_epoch

logger = logging.getLogger(__name__)

_RECENT = text("""
    SELECT transaction_id::text, card_id, merchant_id, amount::double precision, timestamp
    FROM transactions
    WHERE timestamp >= (SELECT MAX(timestamp) FROM transactions)
                       - make_interval(secs => :window)
""")
_BATCH = 5_000


def backfill_redis(pipeline: OnlinePipeline | None = None) -> int:
    """Load the most recent 7-day window into Redis. Returns transactions loaded."""
    online = pipeline or OnlinePipeline()
    with get_engine().connect() as conn:
        rows = conn.execute(_RECENT, {"window": WINDOW_7D_SECS}).fetchall()

    for start in range(0, len(rows), _BATCH):
        with online._redis.pipeline(transaction=False) as pipe:
            for txn_id, card_id, merchant_id, amount, ts in rows[start : start + _BATCH]:
                epoch = _to_epoch(ts)
                pipe.zadd(_card_key(card_id), {f"{amount:.6f}:{txn_id}": epoch})
                pipe.expire(_card_key(card_id), online._ttl)
                pipe.zadd(_merchant_key(merchant_id), {txn_id: epoch})
                pipe.expire(_merchant_key(merchant_id), online._ttl)
            pipe.execute()
        logger.info("Redis backfill: %d / %d", min(start + _BATCH, len(rows)), len(rows))
    return len(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    backfill_redis()
