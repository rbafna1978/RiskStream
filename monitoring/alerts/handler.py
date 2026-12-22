"""
Alert handler — triggered when drift detection finds PSI ≥ threshold.

Logs a structured alert, kicks off retraining, updates retraining_log,
and calls POST /admin/reload on the API after successful retraining.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import text

from config.settings import settings
from db.session import get_engine

logger = logging.getLogger(__name__)

_INSERT_RETRAINING_LOG = text("""
    INSERT INTO retraining_log (trigger_run_id, status)
    VALUES (:trigger_run_id, 'IN_PROGRESS')
    RETURNING id
""")

_UPDATE_RETRAINING_LOG_OK = text("""
    UPDATE retraining_log
    SET status            = 'COMPLETED',
        new_model_version = :new_version,
        new_pr_auc        = :new_pr_auc,
        previous_pr_auc   = :previous_pr_auc,
        completed_at      = :completed_at
    WHERE id = :log_id
""")

_UPDATE_RETRAINING_LOG_FAIL = text("""
    UPDATE retraining_log
    SET status       = 'FAILED',
        completed_at = :completed_at
    WHERE id = :log_id
""")

_LAST_PR_AUC_QUERY = text("""
    SELECT new_pr_auc
    FROM retraining_log
    WHERE status = 'COMPLETED' AND new_pr_auc IS NOT NULL
    ORDER BY completed_at DESC
    LIMIT 1
""")


def _get_previous_pr_auc() -> float | None:
    try:
        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(_LAST_PR_AUC_QUERY).fetchone()
        return float(row[0]) if row else None
    except Exception:
        return None


def _get_run_pr_auc(run_id: str) -> float | None:
    try:
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        run = mlflow.get_run(run_id)
        return float(run.data.metrics.get("pr_auc", 0.0))
    except Exception:
        return None


def _call_reload_endpoint() -> None:
    try:
        import httpx
        resp = httpx.post(
            f"{settings.api_base_url}/admin/reload",
            headers={"X-Admin-Token": settings.admin_token},
            timeout=10.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            logger.info("Hot-swap successful — new primary model version: %s", data.get("new_version"))
        else:
            logger.warning("Reload endpoint returned status %d", resp.status_code)
    except Exception as exc:
        logger.warning("Could not reach reload endpoint: %s", exc)


def trigger_retraining(drift_summary: dict) -> None:
    """
    Respond to a drift alert by retraining the model.

    Steps:
      1. Log structured alert
      2. Insert retraining_log row (IN_PROGRESS)
      3. Call run_training() synchronously
      4. On success: update log with new version + PR-AUC, call /admin/reload
      5. On failure: update log with FAILED — never re-raises

    Args:
        drift_summary: dict with run_id, drifted_features, max_psi, max_psi_feature
    """
    trigger_run_id = drift_summary["run_id"]
    drifted = drift_summary.get("drifted_features", [])

    logger.warning(
        "[DRIFT ALERT] run_id=%s  drifted_features=%s  max_psi=%.4f (%s) — triggering retraining",
        trigger_run_id,
        drifted,
        drift_summary.get("max_psi", 0.0),
        drift_summary.get("max_psi_feature", ""),
    )

    # Capture previous PR-AUC before retraining
    previous_pr_auc = _get_previous_pr_auc()

    # Insert retraining log entry
    log_id: int | None = None
    engine = get_engine()
    try:
        with engine.begin() as conn:
            result = conn.execute(_INSERT_RETRAINING_LOG, {"trigger_run_id": trigger_run_id})
            log_id = result.scalar()
    except Exception as exc:
        logger.error("Could not insert retraining_log row: %s", exc)

    # Execute retraining
    try:
        from models.training.train import run_training
        logger.info("Starting retraining…")
        mlflow_run_id, model_version = run_training()
        new_pr_auc = _get_run_pr_auc(mlflow_run_id)

        logger.info(
            "Retraining complete — model_version=%s  pr_auc=%.4f",
            model_version, new_pr_auc or 0.0,
        )

        if log_id is not None:
            with engine.begin() as conn:
                conn.execute(
                    _UPDATE_RETRAINING_LOG_OK,
                    {
                        "log_id": log_id,
                        "new_version": model_version,
                        "new_pr_auc": new_pr_auc,
                        "previous_pr_auc": previous_pr_auc,
                        "completed_at": datetime.now(tz=timezone.utc),
                    },
                )

        _call_reload_endpoint()

    except Exception as exc:
        logger.error("Retraining FAILED: %s", exc, exc_info=True)
        if log_id is not None:
            try:
                with engine.begin() as conn:
                    conn.execute(
                        _UPDATE_RETRAINING_LOG_FAIL,
                        {
                            "log_id": log_id,
                            "completed_at": datetime.now(tz=timezone.utc),
                        },
                    )
            except Exception as db_exc:
                logger.error("Could not update retraining_log on failure: %s", db_exc)
