"""
Drift simulation utility — artificially shifts transaction amounts in Postgres
to trigger PSI-based drift detection.

Updates the most recent 5,000 transactions by multiplying their amount by
drift_factor, shifting the amount_log and amount_to_limit_ratio distributions.

Usage:
    python monitoring/drift/simulate_drift.py --drift-factor 3.0

WARNING: modifies Postgres data directly. For testing only.
"""

from __future__ import annotations

import argparse
import logging

from sqlalchemy import text

from db.session import get_engine

logger = logging.getLogger(__name__)

_STATS_QUERY = text("""
    SELECT
        COUNT(*)              AS n,
        AVG(amount)           AS mean,
        STDDEV(amount)        AS std,
        MIN(amount)           AS min,
        MAX(amount)           AS max
    FROM (
        SELECT amount
        FROM transactions
        ORDER BY timestamp DESC
        LIMIT :count
    ) recent
""")

_UPDATE_QUERY = text("""
    UPDATE transactions
    SET amount = amount * :drift_factor
    WHERE transaction_id IN (
        SELECT transaction_id
        FROM transactions
        ORDER BY timestamp DESC
        LIMIT :count
    )
""")


def _fetch_stats(engine, count: int = 5_000) -> dict:
    with engine.connect() as conn:
        row = conn.execute(_STATS_QUERY, {"count": count}).fetchone()
    return {
        "n": int(row[0]),
        "mean": float(row[1]) if row[1] is not None else 0.0,
        "std": float(row[2]) if row[2] is not None else 0.0,
        "min": float(row[3]) if row[3] is not None else 0.0,
        "max": float(row[4]) if row[4] is not None else 0.0,
    }


def simulate_drift(drift_factor: float = 2.0, count: int = 5_000) -> None:
    engine = get_engine()

    print(f"\n{'='*60}")
    print(f"Drift Simulation  (drift_factor={drift_factor}, count={count})")
    print(f"{'='*60}")

    before = _fetch_stats(engine, count)
    print(f"\nBEFORE (most recent {before['n']} transactions):")
    print(f"  amount  mean={before['mean']:.2f}  std={before['std']:.2f}"
          f"  min={before['min']:.2f}  max={before['max']:.2f}")

    with engine.begin() as conn:
        conn.execute(_UPDATE_QUERY, {"drift_factor": drift_factor, "count": count})

    after = _fetch_stats(engine, count)
    print(f"\nAFTER (drift_factor={drift_factor}x applied to {count} rows):")
    print(f"  amount  mean={after['mean']:.2f}  std={after['std']:.2f}"
          f"  min={after['min']:.2f}  max={after['max']:.2f}")

    print(f"\nExpected PSI impact:")
    print(f"  amount_log           — shifted by log1p(amount*{drift_factor}) vs log1p(amount)")
    print(f"  amount_to_limit_ratio — multiplied by ~{drift_factor}x")
    print(f"  Both should exceed PSI ≥ 0.2 with drift_factor ≥ 3.0")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    parser = argparse.ArgumentParser(description="Simulate feature drift in Postgres")
    parser.add_argument(
        "--drift-factor",
        type=float,
        default=2.0,
        help="Multiply recent transaction amounts by this factor (default: 2.0)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5_000,
        help="Number of most-recent transactions to modify (default: 5000). "
             "Use ~100000 when testing against the full 90-day synthetic dataset.",
    )
    args = parser.parse_args()

    simulate_drift(drift_factor=args.drift_factor, count=args.count)
