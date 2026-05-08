"""
Compute per-merchant fraud statistics from the transactions table and upsert
into the merchant_features table. Run once before offline pipeline training.
"""

from __future__ import annotations

import logging

from sqlalchemy import text

from config.settings import settings
from db.session import get_engine

logger = logging.getLogger(__name__)

_COMPUTE_QUERY = text("""
    SELECT
        merchant_id,
        SUM(is_fraud::int)::double precision / COUNT(*) AS fraud_rate,
        COUNT(*)::int AS tx_count
    FROM transactions
    GROUP BY merchant_id
""")

_UPSERT_QUERY = text("""
    INSERT INTO merchant_features (merchant_id, fraud_rate, tx_count, computed_at)
    VALUES (:merchant_id, :fraud_rate, :tx_count, now())
    ON CONFLICT (merchant_id) DO UPDATE
        SET fraud_rate   = EXCLUDED.fraud_rate,
            tx_count     = EXCLUDED.tx_count,
            computed_at  = EXCLUDED.computed_at
""")


def compute_merchant_stats(database_url: str | None = None) -> int:
    """
    Compute per-merchant fraud rates and upsert into merchant_features.
    Returns the number of merchants written.
    """
    engine = get_engine(database_url)

    logger.info("Computing merchant fraud statistics…")
    with engine.connect() as conn:
        rows = conn.execute(_COMPUTE_QUERY).fetchall()

    logger.info("Computed stats for %d merchants.", len(rows))

    records = [
        {"merchant_id": row[0], "fraud_rate": float(row[1]), "tx_count": int(row[2])}
        for row in rows
    ]

    if not records:
        logger.warning("No transactions found — merchant_features not updated.")
        return 0

    with engine.begin() as conn:
        conn.execute(_UPSERT_QUERY, records)

    logger.info("Upserted %d merchant rows into merchant_features.", len(records))
    return len(records)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    compute_merchant_stats()
