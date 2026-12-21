"""
RiskStream one-command initialisation script.

Runs inside the init container on every `docker compose up -d`.
All steps are idempotent: safe to run repeatedly without regenerating
data or retraining models that already exist.

Exit 0 on success, exit 1 on any unrecoverable error.
"""

from __future__ import annotations

import logging
import os
import sys
import time

# Ensure project root is on sys.path when run as a script (local dev)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

_MIGRATION_FILES = [
    "db/migrations/002_merchant_features.sql",
    "db/migrations/003_shadow_predictions.sql",
    "db/migrations/004_monitoring.sql",
    "db/migrations/005_prediction_log.sql",
]

_TARGET_TX_COUNT = 500_000


def _wait_for_postgres(engine, retries: int = 30, delay: float = 2.0) -> None:
    from sqlalchemy import text

    for attempt in range(1, retries + 1):
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("PostgreSQL is ready.")
            return
        except Exception as exc:
            logger.info("Waiting for PostgreSQL (attempt %d/%d): %s", attempt, retries, exc)
            time.sleep(delay)
    raise RuntimeError("PostgreSQL did not become ready in time.")


def _apply_migrations(engine) -> None:
    logger.info("Applying database migrations…")
    for path in _MIGRATION_FILES:
        with open(path) as fh:
            sql = fh.read()
        try:
            with engine.connect() as conn:
                conn.exec_driver_sql(sql)
                conn.commit()
            logger.info("  ✓ %s", path)
        except Exception as exc:
            # IF NOT EXISTS guards in every migration make errors unexpected
            logger.error("  ✗ %s — %s", path, exc)
            raise


def _transaction_count(engine) -> int:
    from sqlalchemy import text

    with engine.connect() as conn:
        return int(conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar() or 0)


def _ingest_transactions() -> None:
    logger.info("Generating and ingesting %d synthetic transactions…", _TARGET_TX_COUNT)
    from ingestion.loader import run_ingestion
    run_ingestion()
    logger.info("Ingestion complete.")


def _compute_merchant_stats() -> None:
    logger.info("Computing merchant fraud rate statistics…")
    from features.offline.compute_merchant_stats import compute_merchant_stats
    n = compute_merchant_stats()
    logger.info("Merchant stats computed for %d merchants.", n)


def _backfill_redis() -> None:
    logger.info("Backfilling Redis with the last 7 days of transactions…")
    from features.online.backfill import backfill_redis
    logger.info("Redis backfill complete: %d transactions.", backfill_redis())


def _run_offline_pipeline() -> None:
    logger.info("Running offline feature pipeline (→ training_features.parquet)…")
    from features.offline.pipeline import run_offline_pipeline
    path = run_offline_pipeline()
    logger.info("Offline pipeline complete: %s", path)


def _model_registered(model_name: str) -> bool:
    import mlflow
    from config.settings import settings

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    return len(versions) > 0


def _train_model() -> None:
    logger.info("Training model (this may take a few minutes)…")
    from models.training.train import run_training
    run_id, version = run_training()
    logger.info("Model training complete — version %s (run_id=%s).", version, run_id)


def _build_baseline() -> None:
    logger.info("Building monitoring baseline…")
    import os
    from config.settings import settings
    from monitoring.drift.baseline import build_baseline, save_baseline

    parquet_path = os.path.join(settings.features_output_dir, "training_features.parquet")
    iso_forest = None
    try:
        from models.serving.loader import load_isolation_forest
        iso_forest = load_isolation_forest()
    except Exception as exc:
        logger.warning("Could not load isolation forest for baseline: %s", exc)

    baseline = build_baseline(parquet_path, iso_forest=iso_forest)
    save_baseline(baseline, settings.baseline_path)
    logger.info("Baseline saved to %s.", settings.baseline_path)


def main() -> None:
    from config.settings import settings
    from db.session import get_engine

    engine = get_engine()

    logger.info("=" * 60)
    logger.info("RiskStream Initialisation")
    logger.info("=" * 60)

    # ── Step 1: Wait for Postgres ─────────────────────────────────
    _wait_for_postgres(engine)

    # ── Step 2: Apply migrations ──────────────────────────────────
    _apply_migrations(engine)

    # ── Step 3: Ingest transactions (skip if already populated) ───
    tx_count = _transaction_count(engine)
    if tx_count >= _TARGET_TX_COUNT:
        logger.info(
            "Transactions table already has %d rows — skipping ingestion.", tx_count
        )
    else:
        logger.info("Found %d transactions, need %d.", tx_count, _TARGET_TX_COUNT)
        _ingest_transactions()

    # ── Step 4: Merchant stats (always — fast upsert) ────────────
    _compute_merchant_stats()

    # ── Step 4b: Online store (always — idempotent) ──────────────
    _backfill_redis()

    # ── Step 5: Offline feature pipeline (always — fast) ─────────
    _run_offline_pipeline()

    # ── Step 6: Train model (skip if already registered) ─────────
    if _model_registered(settings.model_name):
        logger.info(
            "Model '%s' already registered in MLflow — skipping training.",
            settings.model_name,
        )
    else:
        _train_model()

    # ── Step 7: Build monitoring baseline ────────────────────────
    _build_baseline()

    logger.info("=" * 60)
    logger.info("✅ RiskStream initialization complete")
    logger.info("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.exception("Initialization failed: %s", exc)
        sys.exit(1)
