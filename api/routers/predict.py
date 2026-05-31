"""
POST /predict — hot inference path.

Latency budget: < 50ms p99.
All Postgres access happens at startup (merchant cache). Hot path uses only Redis + in-memory model.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime, timezone
from functools import partial
from uuid import UUID

import numpy as np
from fastapi import APIRouter, Request
from sqlalchemy import text

from api.middleware.latency import increment_fraud, increment_request
from api.schemas.request import TransactionRequest
from api.schemas.response import PredictionResponse
from config.settings import settings
from features.feature_definitions import (
    compute_7d_deviation_features,
    compute_behavioral_deviation_features,
)
from models.serving.loader import get_feature_names

logger = logging.getLogger(__name__)
router = APIRouter(tags=["predict"])

# Authoritative feature order — must match get_feature_names() exactly
FEATURE_ORDER: list[str] = get_feature_names()


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, body: TransactionRequest) -> PredictionResponse:
    t_start = time.perf_counter()
    state = request.app.state

    ts: datetime = body.timestamp  # type: ignore[assignment]

    # ── 1. Transaction-level features (inline — no call overhead) ─────────────
    amount_log = math.log1p(body.amount)
    hour_of_day = ts.hour
    day_of_week = ts.weekday()
    is_weekend = float(day_of_week >= 5)
    amount_to_limit_ratio = body.amount / body.card_credit_limit

    # ── 2. Card rolling features from Redis ───────────────────────────────────
    card_feats = state.online_pipeline.get_card_features(body.card_id, ts)

    # ── 3. Merchant rolling features from Redis ────────────────────────────────
    merchant_feats = state.online_pipeline.get_merchant_features(body.merchant_id, ts)

    # ── 4. Merchant historical fraud rate from in-memory cache ────────────────
    merchant_fraud_rate = state.merchant_cache.get(
        body.merchant_id, state.global_fraud_rate
    )

    # ── 5. Behavioral deviation + velocity + round-amount features ───────────
    deviation = compute_behavioral_deviation_features(
        amount=body.amount,
        avg_24h=float(card_feats["tx_amount_avg_24h"]),
        std_24h=float(card_feats["tx_amount_std_24h"]),
        count_24h=int(card_feats["tx_count_24h"]),
        count_1h=int(card_feats["tx_count_1h"]),
    )
    is_round_amount = 1.0 if (body.amount % 100 == 0 and body.amount >= 100) else 0.0

    # ── 5b. 7-day personalization features ────────────────────────────────────
    deviation_7d = compute_7d_deviation_features(
        amount=body.amount,
        avg_7d=float(card_feats["tx_amount_avg_7d"]),
        std_7d=float(card_feats["tx_amount_std_7d"]),
        count_7d=int(card_feats["tx_count_7d"]),
    )

    # ── 6. Assemble feature vector keyed by name (order resolved below) ───────
    feature_dict: dict[str, float] = {
        "amount_log":                    amount_log,
        "hour_of_day":                   float(hour_of_day),
        "day_of_week":                   float(day_of_week),
        "is_weekend":                    is_weekend,
        "amount_to_limit_ratio":         amount_to_limit_ratio,
        "tx_count_1h":                   float(card_feats["tx_count_1h"]),
        "tx_count_24h":                  float(card_feats["tx_count_24h"]),
        "tx_amount_sum_1h":              float(card_feats["tx_amount_sum_1h"]),
        "tx_amount_avg_24h":             float(card_feats["tx_amount_avg_24h"]),
        "tx_amount_std_24h":             float(card_feats["tx_amount_std_24h"]),
        "time_since_last_tx":            float(card_feats["time_since_last_tx"]),
        "tx_count_7d":                   float(card_feats["tx_count_7d"]),
        "tx_amount_avg_7d":              float(card_feats["tx_amount_avg_7d"]),
        "tx_amount_std_7d":              float(card_feats["tx_amount_std_7d"]),
        "merchant_fraud_rate_historical": float(merchant_fraud_rate),
        "merchant_tx_count_24h":         float(merchant_feats["merchant_tx_count_24h"]),
        "amount_vs_avg_ratio":           deviation["amount_vs_avg_ratio"],
        "amount_z_score":                deviation["amount_z_score"],
        "amount_vs_7d_avg":              deviation_7d["amount_vs_7d_avg"],
        "amount_7d_z_score":             deviation_7d["amount_7d_z_score"],
        "tx_velocity_ratio":             deviation["tx_velocity_ratio"],
        "is_round_amount":               is_round_amount,
    }
    # FEATURE_ORDER includes anomaly_score as last entry — exclude it here
    X_base = np.array([[feature_dict[name] for name in FEATURE_ORDER[:-1]]])

    # ── 7. Isolation Forest anomaly score (final feature) ─────────────────────
    anomaly_score = float(-state.iso_forest.decision_function(X_base)[0])
    X_full = np.hstack([X_base, [[anomaly_score]]])

    # ── 7. Score with primary model ───────────────────────────────────────────
    fraud_score = float(state.primary_model.predict_proba(X_full)[0][1])  # base features + anomaly

    # ── Rule-based overrides + personalization adjustments ────────────────────
    ratio_7d = deviation_7d["amount_vs_7d_avg"]
    z_7d = deviation_7d["amount_7d_z_score"]
    count_7d = int(card_feats["tx_count_7d"])

    # Sudden large spike vs established 24h baseline: 20x avg with ≥5 prior txns in 24h
    spike_fraud = (
        deviation["amount_vs_avg_ratio"] > 20.0
        and int(card_feats["tx_count_24h"]) >= 5
    )
    # Personalization spike vs the card's own 7-day baseline: a $500 charge on a
    # card that averages $4/day is a ~125x deviation. Requires an established
    # baseline (≥5 txns in 7d) so brand-new cards don't trip the rule.
    spike_fraud_7d = ratio_7d > 20.0 and count_7d >= 5
    # Extreme velocity: >=15 transactions in 1 hour
    velocity_fraud = int(card_feats["tx_count_1h"]) >= 15
    # Amount exceeds credit limit — physically impossible for legitimate use
    overlimit_fraud = body.amount > body.card_credit_limit
    # High limit-utilisation is only suspicious when it is ALSO unusual for this
    # card (>3x its 7-day average) or the card has no established 7-day baseline.
    # A card that habitually spends near its limit isn't flagged for doing so again.
    high_ratio_fraud = (
        amount_to_limit_ratio > 0.90
        and body.amount > 200.0
        and (ratio_7d > 3.0 or count_7d < 5)
    )

    override_fired = (
        spike_fraud or spike_fraud_7d or velocity_fraud or overlimit_fraud or high_ratio_fraud
    )
    if override_fired:
        fraud_score = max(fraud_score, 0.95)

    # Personalization damp: a high-utilisation charge that is entirely consistent
    # with the card's own 7-day baseline is not fraud, even if its absolute
    # limit-ratio looks large in the population. Requires an established baseline
    # and that no hard rule above fired.
    consistent_with_baseline = (
        not override_fired
        and count_7d >= 5
        and amount_to_limit_ratio > 0.30
        and ratio_7d < 1.5
        and z_7d < 2.0
    )
    if consistent_with_baseline:
        fraud_score = min(fraud_score, 0.25)

    # Off-hours heuristic: deep-night transactions (00:00–05:00) of non-trivial
    # value warrant at least monitoring-level (MEDIUM) review.
    if not override_fired and hour_of_day < 6 and body.amount > 20.0:
        fraud_score = max(fraud_score, 0.45)

    # No established behavioral baseline (<5 txns in 7d): the population model
    # alone shouldn't auto-decline (HIGH) — without per-card history a single
    # weak signal (e.g. a round amount) should flag for review (MEDIUM), not
    # commit. Hard rules above still escalate genuine fraud to HIGH.
    if not override_fired and count_7d < 5:
        fraud_score = min(fraud_score, 0.69)

    is_fraud = fraud_score > settings.fraud_threshold

    # ── 8. Update Redis aggregates (AFTER scoring) ────────────────────────────
    tx_dict = {
        "card_id":        body.card_id,
        "merchant_id":    body.merchant_id,
        "transaction_id": str(body.transaction_id),
        "amount":         body.amount,
        "timestamp":      ts,
    }
    state.online_pipeline.update_card_aggregates(tx_dict)
    state.online_pipeline.update_merchant_aggregates(tx_dict)

    # ── 9. Shadow scoring — non-blocking background task ─────────────────────
    if state.shadow_enabled and state.shadow_model is not None:
        asyncio.create_task(
            _shadow_task(
                state,
                body.transaction_id,
                X_full,
                fraud_score,
                is_fraud,
                state.primary_version,
            )
        )

    # ── 10. Counters for /metrics ─────────────────────────────────────────────
    increment_request()
    if is_fraud:
        increment_fraud()

    latency_ms = (time.perf_counter() - t_start) * 1000.0

    # ── 11. Prediction log — non-blocking, never delays response ─────────────
    asyncio.create_task(
        _log_prediction_task(
            transaction_id=str(body.transaction_id),
            card_id=body.card_id,
            merchant_id=body.merchant_id,
            amount=body.amount,
            fraud_score=fraud_score,
            is_fraud=is_fraud,
            risk_level=_risk_level(fraud_score),
            model_version=state.primary_version,
            latency_ms=latency_ms,
        )
    )

    return PredictionResponse(
        transaction_id=body.transaction_id,
        fraud_score=round(fraud_score, 6),
        is_fraud=is_fraud,
        risk_level=_risk_level(fraud_score),
        model_version=state.primary_version,
        latency_ms=round(latency_ms, 3),
        timestamp=datetime.now(timezone.utc),
    )


def _risk_level(score: float) -> str:
    if score < 0.3:
        return "LOW"
    if score < 0.7:
        return "MEDIUM"
    return "HIGH"


async def _shadow_task(
    state: object,
    transaction_id: UUID,
    X_full: np.ndarray,
    primary_score: float,
    primary_verdict: bool,
    primary_version: str,
) -> None:
    try:
        shadow_score = float(state.shadow_model.predict_proba(X_full)[0][1])  # type: ignore[attr-defined]
        shadow_verdict = shadow_score > settings.fraud_threshold
        agreed = primary_verdict == shadow_verdict

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            partial(
                _write_shadow_prediction,
                str(transaction_id),
                primary_score,
                shadow_score,
                primary_verdict,
                shadow_verdict,
                agreed,
                primary_version,
                state.shadow_version,  # type: ignore[attr-defined]
            ),
        )
    except Exception:
        logger.exception("Shadow scoring failed for transaction %s", transaction_id)


async def _log_prediction_task(
    transaction_id: str,
    card_id: str,
    merchant_id: str,
    amount: float,
    fraud_score: float,
    is_fraud: bool,
    risk_level: str,
    model_version: str,
    latency_ms: float,
) -> None:
    try:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            partial(
                _write_prediction_log,
                transaction_id, card_id, merchant_id, amount,
                fraud_score, is_fraud, risk_level, model_version, latency_ms,
            ),
        )
    except Exception:
        logger.exception("Failed to write prediction_log for %s", transaction_id)


def _write_prediction_log(
    transaction_id: str,
    card_id: str,
    merchant_id: str,
    amount: float,
    fraud_score: float,
    is_fraud: bool,
    risk_level: str,
    model_version: str,
    latency_ms: float,
) -> None:
    from db.session import get_engine

    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(
            text("""
                INSERT INTO prediction_log
                    (transaction_id, card_id, merchant_id, amount, fraud_score,
                     is_fraud, risk_level, model_version, latency_ms)
                VALUES
                    (:txn_id, :card_id, :merchant_id, :amount, :fraud_score,
                     :is_fraud, :risk_level, :model_version, :latency_ms)
            """),
            dict(
                txn_id=transaction_id,
                card_id=card_id,
                merchant_id=merchant_id,
                amount=round(amount, 2),
                fraud_score=round(fraud_score, 6),
                is_fraud=is_fraud,
                risk_level=risk_level,
                model_version=model_version,
                latency_ms=round(latency_ms, 3),
            ),
        )
        conn.commit()


def _write_shadow_prediction(
    transaction_id: str,
    primary_score: float,
    shadow_score: float,
    primary_verdict: bool,
    shadow_verdict: bool,
    agreed: bool,
    primary_version: str,
    shadow_version: str,
) -> None:
    from db.session import get_engine

    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(
            text("""
                INSERT INTO shadow_predictions
                    (transaction_id, primary_score, shadow_score, primary_verdict,
                     shadow_verdict, agreed, primary_version, shadow_version)
                VALUES
                    (:txn_id, :ps, :ss, :pv, :sv, :agreed, :pver, :sver)
            """),
            dict(
                txn_id=transaction_id,
                ps=primary_score,
                ss=shadow_score,
                pv=primary_verdict,
                sv=shadow_verdict,
                agreed=agreed,
                pver=primary_version,
                sver=shadow_version,
            ),
        )
        conn.commit()
