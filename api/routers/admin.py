from __future__ import annotations

import asyncio
import logging
import secrets
import uuid

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import text

from api.schemas.response import ShadowStatusResponse
from config.settings import settings
from models.serving.loader import load_model_version

logger = logging.getLogger(__name__)


async def require_admin_token(x_admin_token: str = Header(default="")) -> None:
    """These routes retrain and swap models. Open only when no token is configured."""
    expected = settings.admin_token
    if expected and not secrets.compare_digest(x_admin_token.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong X-Admin-Token")


router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin_token)])


@router.post("/shadow/enable")
async def enable_shadow(request: Request, version: str) -> dict:
    state = request.app.state
    try:
        model = load_model_version(settings.model_name, version)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Model version {version} not found: {exc}") from exc

    state.shadow_model = model
    state.shadow_version = version
    state.shadow_enabled = True
    logger.info("Shadow deployment enabled: version %s", version)
    return {"status": "enabled", "shadow_version": version}


@router.post("/shadow/disable")
async def disable_shadow(request: Request) -> dict:
    state = request.app.state
    state.shadow_model = None
    state.shadow_version = None
    state.shadow_enabled = False
    logger.info("Shadow deployment disabled")
    return {"status": "disabled"}


@router.get("/shadow/status", response_model=ShadowStatusResponse)
async def shadow_status(request: Request) -> ShadowStatusResponse:
    state = request.app.state
    agreement_rate: float | None = None

    if state.shadow_enabled:
        try:
            from db.session import get_engine
            engine = get_engine()
            with engine.connect() as conn:
                row = conn.execute(
                    text("""
                        SELECT
                            COUNT(*)                                     AS total,
                            SUM(CASE WHEN agreed THEN 1 ELSE 0 END)     AS agreed_count
                        FROM (
                            SELECT agreed
                            FROM shadow_predictions
                            ORDER BY scored_at DESC
                            LIMIT 100
                        ) recent
                    """)
                ).fetchone()
            if row and row[0] > 0:
                agreement_rate = float(row[1]) / float(row[0])
        except Exception:
            logger.exception("Failed to compute shadow agreement rate")

    return ShadowStatusResponse(
        enabled=state.shadow_enabled,
        primary_version=getattr(state, "primary_version", None),
        shadow_version=getattr(state, "shadow_version", None),
        agreement_rate=agreement_rate,
    )


@router.post("/reload")
async def reload_model(request: Request) -> dict:
    """Hot-swap the primary model to the latest registered MLflow version."""
    from models.serving.loader import reload_primary_model

    state = request.app.state
    try:
        new_model, new_iso, new_version = await asyncio.to_thread(
            reload_primary_model, settings.model_name
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc

    state.primary_model = new_model
    state.iso_forest = new_iso
    state.primary_version = new_version
    logger.info("Hot-swapped primary model to version %s", new_version)
    return {"status": "reloaded", "new_version": new_version}


@router.post("/drift/run")
async def trigger_drift_run() -> dict:
    """Trigger drift detection immediately (does not wait for nightly schedule)."""
    from monitoring.drift.detector import run_drift_detection

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, run_drift_detection)
    return result


@router.post("/retrain")
async def trigger_manual_retrain() -> dict:
    """Directly trigger a full model retraining run (bypasses drift check)."""
    from monitoring.alerts.handler import trigger_retraining

    trigger_run_id = str(uuid.uuid4())
    drift_summary = {
        "run_id": trigger_run_id,
        "drifted_features": ["manual_trigger"],
        "max_psi": 0.0,
        "max_psi_feature": "manual_trigger",
    }
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, trigger_retraining, drift_summary)
    return {"status": "retraining_triggered", "trigger_run_id": trigger_run_id}
