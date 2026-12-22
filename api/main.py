"""
RiskStream FastAPI application.

Startup sequence:
  1. Load primary model + isolation forest from MLflow (cached after first load)
  2. Populate merchant fraud rate cache from Postgres (single read at startup)
  3. Warm up Redis connection
  4. Mount predict and admin routers
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from sqlalchemy import text

from api.middleware.latency import (
    LatencyMiddleware,
    get_fraud_rate,
    get_latency_percentiles,
    get_request_count,
)
from api.middleware.rate_limit import FixedWindowLimiter
from api.prediction_log import PredictionLog
from api.routers import admin, predict
from config.settings import settings
from features.online.pipeline import OnlinePipeline
from models.serving.loader import load_isolation_forest, load_model
from monitoring.scheduler.jobs import create_scheduler

logger = logging.getLogger(__name__)

_start_time: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _start_time
    _start_time = time.time()

    logger.info("Loading primary model from MLflow…")
    primary_model = load_model()

    logger.info("Loading isolation forest from MLflow…")
    iso_forest = load_isolation_forest()

    logger.info("Resolving primary model version…")
    primary_version = _resolve_primary_version()

    logger.info("Loading merchant fraud rate cache from Postgres…")
    merchant_cache, global_fraud_rate = _load_merchant_cache()
    logger.info("Merchant cache loaded: %d merchants", len(merchant_cache))

    logger.info("Warming up Redis connection…")
    online_pipeline = OnlinePipeline()
    online_pipeline._redis.ping()

    app.state.primary_model = primary_model
    app.state.primary_version = primary_version
    app.state.iso_forest = iso_forest
    app.state.shadow_model = None
    app.state.shadow_version = None
    app.state.shadow_enabled = False
    app.state.merchant_cache = merchant_cache
    app.state.global_fraud_rate = global_fraud_rate
    app.state.online_pipeline = online_pipeline
    app.state.prediction_log = PredictionLog()
    app.state.limiter = FixedWindowLimiter()
    log_task = asyncio.create_task(app.state.prediction_log.run())

    scheduler = create_scheduler()
    scheduler.start()
    logger.info("APScheduler started — drift detection scheduled nightly at 02:00")

    logger.info("API startup complete — primary model version %s", primary_version)
    yield

    scheduler.shutdown(wait=False)
    log_task.cancel()
    await asyncio.gather(log_task, return_exceptions=True)
    online_pipeline._redis.close()
    logger.info("API shutdown complete")


def _resolve_primary_version() -> str:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{settings.model_name}'")
    if not versions:
        return "unknown"
    return str(sorted(versions, key=lambda v: int(v.version))[-1].version)


def _load_merchant_cache(
    database_url: str | None = None,
) -> tuple[dict[str, float], float]:
    try:
        from db.session import get_engine

        engine = get_engine(database_url)
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT merchant_id, fraud_rate FROM merchant_features")
            ).fetchall()
        cache = {row[0]: float(row[1]) for row in rows}
        global_rate = sum(cache.values()) / len(cache) if cache else 0.00172
        return cache, global_rate
    except Exception as exc:
        logger.warning("Failed to load merchant cache (%s) — using empty cache", exc)
        return {}, 0.00172


app = FastAPI(title="RiskStream Fraud Detection API", version="0.4.0", lifespan=lifespan)
app.add_middleware(LatencyMiddleware)
app.include_router(predict.router)
app.include_router(admin.router)


@app.get("/health")
async def health() -> dict:
    state = app.state
    redis_ok = "unknown"
    try:
        state.online_pipeline._redis.ping()
        redis_ok = "connected"
    except Exception:
        redis_ok = "disconnected"

    return {
        "status": "ok",
        "primary_model_version": getattr(state, "primary_version", None),
        "shadow_model_version": getattr(state, "shadow_version", None),
        "shadow_enabled": getattr(state, "shadow_enabled", False),
        "redis": redis_ok,
        "uptime_seconds": round(time.time() - _start_time, 1),
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics() -> str:
    pcts = get_latency_percentiles()
    req_count = get_request_count()
    fraud_rate = get_fraud_rate()
    primary_version = getattr(app.state, "primary_version", "unknown")

    lines = [
        "# HELP riskstream_requests_total Total predict requests processed",
        "# TYPE riskstream_requests_total counter",
        f"riskstream_requests_total {req_count}",
        "",
        "# HELP riskstream_latency_p50_ms p50 request latency in milliseconds",
        "# TYPE riskstream_latency_p50_ms gauge",
        f"riskstream_latency_p50_ms {pcts['p50']:.3f}",
        "",
        "# HELP riskstream_latency_p95_ms p95 request latency in milliseconds",
        "# TYPE riskstream_latency_p95_ms gauge",
        f"riskstream_latency_p95_ms {pcts['p95']:.3f}",
        "",
        "# HELP riskstream_latency_p99_ms p99 request latency in milliseconds",
        "# TYPE riskstream_latency_p99_ms gauge",
        f"riskstream_latency_p99_ms {pcts['p99']:.3f}",
        "",
        "# HELP riskstream_fraud_rate Fraud rate over last 1000 predict requests",
        "# TYPE riskstream_fraud_rate gauge",
        f"riskstream_fraud_rate {fraud_rate:.6f}",
        "",
        "# HELP riskstream_model_info Primary model version indicator",
        "# TYPE riskstream_model_info gauge",
        f'riskstream_model_info{{version="{primary_version}"}} 1',
        "",
    ]
    return "\n".join(lines)
