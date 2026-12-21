"""
Batched writer for prediction_log.

One insert and commit per request competed with scoring for the GIL and queued
without limit when Postgres was slow. Requests now append to a bounded buffer and
one background task writes it out in batches.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import Any

from sqlalchemy import text

from db.session import get_engine

logger = logging.getLogger(__name__)

_INSERT = text("""
    INSERT INTO prediction_log
        (transaction_id, card_id, merchant_id, amount, fraud_score,
         is_fraud, risk_level, model_version, latency_ms)
    VALUES
        (:txn_id, :card_id, :merchant_id, :amount, :fraud_score,
         :is_fraud, :risk_level, :model_version, :latency_ms)
    ON CONFLICT DO NOTHING
""")


def _write(rows: list[dict[str, Any]]) -> None:
    with get_engine().begin() as conn:
        conn.execute(_INSERT, rows)


class PredictionLog:
    """Rows are lost, and counted, if the buffer fills or a batch fails to write."""

    def __init__(self, max_pending: int = 10_000, interval: float = 0.5) -> None:
        self.pending: deque[dict[str, Any]] = deque()
        self.dropped = 0
        self._max_pending = max_pending
        self._interval = interval

    def add(self, row: dict[str, Any]) -> None:
        if len(self.pending) >= self._max_pending:
            self.dropped += 1
            return
        self.pending.append(row)

    def flush(self) -> None:
        rows = [self.pending.popleft() for _ in range(len(self.pending))]
        if not rows:
            return
        try:
            _write(rows)
        except Exception:
            self.dropped += len(rows)
            logger.exception("Failed to write %d prediction_log rows", len(rows))

    async def run(self) -> None:
        """Flush until cancelled, then flush what is left."""
        try:
            while True:
                await asyncio.sleep(self._interval)
                await asyncio.to_thread(self.flush)
        finally:
            self.flush()
