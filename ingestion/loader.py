"""
Ingestion loader: generates synthetic data and bulk-inserts into PostgreSQL.

Idempotent via ON CONFLICT DO NOTHING on transaction_id and card_id.
Uses SQLAlchemy Core bulk inserts (not ORM) for performance.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from config.settings import settings
from data.generator.simulator import TransactionSimulator
from db.session import get_engine

logger = logging.getLogger(__name__)


def _insert_cards(engine: Engine, card_rows: list[dict[str, Any]], batch_size: int) -> None:
    sql = text("""
        INSERT INTO cards (card_id, card_type, credit_limit, country)
        VALUES (:card_id, :card_type, :credit_limit, :country)
        ON CONFLICT (card_id) DO NOTHING
    """)
    with engine.begin() as conn:
        for start in range(0, len(card_rows), batch_size):
            batch = card_rows[start : start + batch_size]
            conn.execute(sql, batch)
            logger.info("Cards: inserted batch %d/%d", start + len(batch), len(card_rows))


def _insert_transactions(
    engine: Engine,
    txn_rows: list[dict[str, Any]],
    batch_size: int,
) -> None:
    sql = text("""
        INSERT INTO transactions
            (transaction_id, card_id, merchant_id, merchant_category,
             amount, currency, timestamp, is_fraud)
        VALUES
            (:transaction_id, :card_id, :merchant_id, :merchant_category,
             :amount, :currency, :timestamp, :is_fraud)
        ON CONFLICT (transaction_id) DO NOTHING
    """)
    total = len(txn_rows)
    with engine.begin() as conn:
        for start in range(0, total, batch_size):
            batch = txn_rows[start : start + batch_size]
            conn.execute(sql, batch)
            logger.info(
                "Transactions: %d / %d  (%.1f%%)",
                start + len(batch),
                total,
                100 * (start + len(batch)) / total,
            )


def run_ingestion(
    n_transactions: int | None = None,
    batch_size: int | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    database_url: str | None = None,
    seed: int | None = None,
) -> None:
    n = n_transactions or settings.default_transaction_count
    bs = batch_size or settings.default_batch_size
    sd = start_date or date.fromisoformat(settings.date_range_start)
    ed = end_date or date.fromisoformat(settings.date_range_end)
    rng_seed = seed if seed is not None else settings.random_seed

    logger.info("Starting ingestion: %d transactions, seed=%d, %s → %s", n, rng_seed, sd, ed)

    simulator = TransactionSimulator(seed=rng_seed)
    output = simulator.generate(n_transactions=n, start_date=sd, end_date=ed)

    card_rows: list[dict[str, Any]] = [
        {
            "card_id": c.card_id,
            "card_type": c.card_type,
            "credit_limit": c.credit_limit,
            "country": c.country,
        }
        for c in output.cards
    ]

    txn_rows: list[dict[str, Any]] = [
        {
            "transaction_id": str(t.transaction_id),
            "card_id": t.card_id,
            "merchant_id": t.merchant_id,
            "merchant_category": t.merchant_category,
            "amount": float(t.amount),
            "currency": t.currency,
            "timestamp": t.timestamp,
            "is_fraud": t.is_fraud,
        }
        for t in output.transactions
    ]

    engine = get_engine(database_url)
    _insert_cards(engine, card_rows, batch_size=bs)
    _insert_transactions(engine, txn_rows, batch_size=bs)
    logger.info("Ingestion complete.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    run_ingestion()
