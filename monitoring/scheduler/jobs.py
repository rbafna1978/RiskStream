"""
APScheduler job definitions for RiskStream monitoring.

The nightly drift detection job runs at 02:00 local time.
The scheduler is started inside the FastAPI lifespan in api/main.py.
"""

from __future__ import annotations

import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler

logger = logging.getLogger(__name__)


async def drift_detection_job() -> None:
    """Async APScheduler wrapper around the sync run_drift_detection."""
    import asyncio
    from monitoring.drift.detector import run_drift_detection

    logger.info("Nightly drift detection job started.")
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(None, run_drift_detection)
        logger.info(
            "Nightly drift detection complete — run_id=%s  retraining_triggered=%s",
            result.get("run_id"), result.get("retraining_triggered"),
        )
    except Exception as exc:
        logger.error("Nightly drift detection job failed: %s", exc, exc_info=True)


def create_scheduler() -> AsyncIOScheduler:
    """Create and configure the AsyncIOScheduler with all registered jobs."""
    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        drift_detection_job,
        trigger="cron",
        hour=2,
        minute=0,
        id="nightly_drift_detection",
        name="Nightly PSI Drift Detection",
        replace_existing=True,
    )
    return scheduler
