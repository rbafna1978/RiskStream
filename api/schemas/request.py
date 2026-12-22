from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


# Bounds match the prediction_log columns. Rows are written in batches, so one value
# Postgres refuses would lose every other row in its batch.
Identifier = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[\w:.\-]+$")]
Money = Annotated[float, Field(ge=0.01, le=9_999_999_999, allow_inf_nan=False)]


class TransactionRequest(BaseModel):
    transaction_id: UUID
    card_id: Identifier
    merchant_id: Identifier
    merchant_category: Identifier
    amount: Money
    timestamp: datetime | None = None
    card_credit_limit: Money

    @model_validator(mode="after")
    def set_default_timestamp(self) -> "TransactionRequest":
        if self.timestamp is None:
            self.timestamp = datetime.now(timezone.utc)
        elif self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)
        return self
