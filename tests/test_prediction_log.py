"""Predictions are logged in batches off the request path, with bounded memory."""

from __future__ import annotations

import asyncio
import uuid
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from api.prediction_log import PredictionLog
from config.settings import settings


def _row(card: str = "LOG_CARD") -> dict:
    return {
        "txn_id": str(uuid.uuid4()), "card_id": card, "merchant_id": "M", "amount": 12.5,
        "fraud_score": 0.25, "is_fraud": False, "risk_level": "LOW",
        "model_version": "1", "latency_ms": 1.5,
    }


def test_flush_writes_every_row_to_postgres() -> None:
    engine = create_engine(settings.database_url)
    try:
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE prediction_log"))
    except OperationalError:
        pytest.skip("PostgreSQL not reachable")
    log = PredictionLog()
    for _ in range(3):
        log.add(_row())
    log.flush()
    log.flush()  # nothing left: must not write twice
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*), MIN(fraud_score)::float FROM prediction_log")).one() == (3, 0.25)
    engine.dispose()


def test_buffer_is_bounded_when_postgres_is_down() -> None:
    log = PredictionLog(max_pending=2)
    for _ in range(5):
        log.add(_row())
    assert len(log.pending) == 2
    assert log.dropped == 3


def test_run_survives_a_failed_write_and_flushes_on_stop() -> None:
    batches: list[int] = []

    def write(rows: list[dict]) -> None:
        if rows[0]["card_id"] != "LOG_CARD":
            return  # the session-wide app from the scenario tests is flushing its own log
        batches.append(len(rows))
        if len(batches) == 1:
            raise RuntimeError("db down")

    async def scenario() -> None:
        log = PredictionLog(interval=0.01)
        task = asyncio.create_task(log.run())
        log.add(_row())
        while not batches:
            await asyncio.sleep(0.005)
        log.add(_row())
        log.add(_row())
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    with patch("api.prediction_log._write", side_effect=write):
        asyncio.run(asyncio.wait_for(scenario(), 5))
    assert sum(batches) == 3
