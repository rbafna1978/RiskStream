from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import text

from api.schemas.response import ShadowStatusResponse
from config.settings import settings
from models.serving.loader import load_model_version

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin", tags=["admin"])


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
