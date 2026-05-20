from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    transaction_id: UUID
    fraud_score: float
    is_fraud: bool
    risk_level: str
    model_version: str
    latency_ms: float
    timestamp: datetime


class ShadowStatusResponse(BaseModel):
    enabled: bool
    primary_version: str | None
    shadow_version: str | None
    agreement_rate: float | None
