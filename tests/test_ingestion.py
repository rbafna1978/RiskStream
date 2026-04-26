"""
Integration tests for the ingestion loader.

Requires a running PostgreSQL instance (set TEST_DATABASE_URL env var,
or defaults to the standard docker-compose URL).
Tests are skipped automatically when Postgres is unreachable.
"""

from __future__ import annotations

import os
from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from ingestion.loader import run_ingestion

TEST_DB_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql://riskstream:riskstream@localhost:5432/riskstream",
)

_SMALL_N = 1_000
_DATE_START = date(2024, 1, 1)
_DATE_END = date(2024, 1, 31)


@pytest.fixture(scope="module")
def db_engine():
    try:
        engine = create_engine(TEST_DB_URL, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        yield engine
        engine.dispose()
    except OperationalError:
        pytest.skip("PostgreSQL not reachable — skipping integration tests")


@pytest.fixture(scope="module", autouse=False)
def clean_db(db_engine):
    """Truncate test data before each test module run."""
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE transactions, cards RESTART IDENTITY CASCADE"))
    yield
    with db_engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE transactions, cards RESTART IDENTITY CASCADE"))


# ---------------------------------------------------------------------------
# Basic insertion
# ---------------------------------------------------------------------------


def test_batch_insertion_loads_correct_count(db_engine, clean_db):
    run_ingestion(
        n_transactions=_SMALL_N,
        batch_size=200,
        start_date=_DATE_START,
        end_date=_DATE_END,
        database_url=TEST_DB_URL,
        seed=1,
    )
    with db_engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar()
    assert count == _SMALL_N, f"Expected {_SMALL_N} rows, got {count}"


def test_cards_are_populated(db_engine):
    with db_engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM cards")).scalar()
    assert count > 0, "No cards were inserted"


def test_fraud_rate_within_bounds(db_engine):
    with db_engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar()
        fraud = conn.execute(text("SELECT COUNT(*) FROM transactions WHERE is_fraud = TRUE")).scalar()
    rate = fraud / total
    assert 0.001 <= rate <= 0.003, f"Fraud rate {rate:.4%} outside expected bounds"


def test_all_amounts_positive(db_engine):
    with db_engine.connect() as conn:
        non_positive = conn.execute(
            text("SELECT COUNT(*) FROM transactions WHERE amount <= 0")
        ).scalar()
    assert non_positive == 0, f"{non_positive} transactions have non-positive amounts"


def test_transactions_span_date_range(db_engine):
    with db_engine.connect() as conn:
        row = conn.execute(
            text("SELECT MIN(timestamp)::date, MAX(timestamp)::date FROM transactions")
        ).fetchone()
    assert row is not None
    min_date, max_date = row
    assert min_date >= _DATE_START, f"Min date {min_date} before start {_DATE_START}"
    assert max_date <= _DATE_END, f"Max date {max_date} after end {_DATE_END}"


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_second_run_does_not_duplicate_rows(db_engine):
    with db_engine.connect() as conn:
        count_before = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar()

    # Run the exact same ingestion again (same seed → same transaction_ids)
    run_ingestion(
        n_transactions=_SMALL_N,
        batch_size=200,
        start_date=_DATE_START,
        end_date=_DATE_END,
        database_url=TEST_DB_URL,
        seed=1,
    )

    with db_engine.connect() as conn:
        count_after = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar()

    assert count_after == count_before, (
        f"Row count changed from {count_before} to {count_after} — idempotency broken"
    )


def test_no_duplicate_transaction_ids(db_engine):
    with db_engine.connect() as conn:
        dupes = conn.execute(
            text("""
                SELECT COUNT(*) FROM (
                    SELECT transaction_id, COUNT(*) AS cnt
                    FROM transactions
                    GROUP BY transaction_id
                    HAVING COUNT(*) > 1
                ) dups
            """)
        ).scalar()
    assert dupes == 0, f"Found {dupes} duplicate transaction_id values"


# ---------------------------------------------------------------------------
# Schema constraints
# ---------------------------------------------------------------------------


def test_currency_defaults_to_usd(db_engine):
    with db_engine.connect() as conn:
        non_usd = conn.execute(
            text("SELECT COUNT(*) FROM transactions WHERE currency != 'USD'")
        ).scalar()
    assert non_usd == 0, f"{non_usd} transactions have non-USD currency"


def test_all_transactions_have_valid_card_fk(db_engine):
    """Every transaction.card_id must reference an existing card."""
    with db_engine.connect() as conn:
        orphans = conn.execute(
            text("""
                SELECT COUNT(*) FROM transactions t
                LEFT JOIN cards c ON t.card_id = c.card_id
                WHERE c.card_id IS NULL
            """)
        ).scalar()
    assert orphans == 0, f"{orphans} transactions reference non-existent cards"


def test_merchant_category_is_not_null(db_engine):
    with db_engine.connect() as conn:
        nulls = conn.execute(
            text("SELECT COUNT(*) FROM transactions WHERE merchant_category IS NULL")
        ).scalar()
    assert nulls == 0


def test_card_schema_constraints(db_engine):
    """All cards must have valid card_type, positive credit_limit, and 3-char country."""
    with db_engine.connect() as conn:
        invalid = conn.execute(
            text("""
                SELECT COUNT(*) FROM cards
                WHERE card_type IS NULL
                   OR credit_limit <= 0
                   OR LENGTH(country) != 3
            """)
        ).scalar()
    assert invalid == 0, f"{invalid} cards have invalid schema values"
