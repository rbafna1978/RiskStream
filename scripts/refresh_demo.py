"""
Keep the public demo's card history current.

The synthetic data ends on a fixed date, so a week later every card would look
inactive. This moves all transactions forward by whole weeks, which leaves every
feature unchanged (hour, weekday and all gaps are preserved), until the data runs
up to 7 days past now, then reloads Redis. Run weekly.

    python -m scripts.refresh_demo
"""

from __future__ import annotations

import logging

from sqlalchemy import text

from db.session import get_engine
from features.online.backfill import backfill_redis

logger = logging.getLogger(__name__)

_WEEKS_BEHIND = text(
    "SELECT GREATEST(0, CEIL(EXTRACT(EPOCH FROM now() - MAX(timestamp)) / 604800))::int FROM transactions"
)
_SHIFT = text("UPDATE transactions SET timestamp = timestamp + make_interval(weeks => :weeks)")


def refresh() -> int:
    """Return the number of weeks the data was moved."""
    with get_engine().begin() as conn:
        weeks = int(conn.execute(_WEEKS_BEHIND).scalar() or 0)
        if weeks:
            conn.execute(_SHIFT, {"weeks": weeks})
    logger.info("Moved transactions forward %d week(s).", weeks)
    # Data may end up to a week ahead, so load two weeks to cover the 7 days before now.
    backfill_redis(days=14)
    return weeks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    refresh()
