from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID

from pydantic import BaseModel, field_validator, model_validator


class TransactionRequest(BaseModel):
    transaction_id: UUID
    card_id: str
    merchant_id: str
    merchant_category: str
    amount: float
    timestamp: datetime | None = None
    card_credit_limit: float

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("amount must be > 0")
        return v

    @field_validator("card_credit_limit")
    @classmethod
    def limit_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("card_credit_limit must be > 0")
        return v

    @model_validator(mode="after")
    def set_default_timestamp(self) -> "TransactionRequest":
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)
        elif self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)
        return self
