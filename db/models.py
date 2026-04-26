import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    Boolean,
    Column,
    ForeignKey,
    Index,
    Numeric,
    String,
    TIMESTAMP,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class Card(Base):
    __tablename__ = "cards"

    card_id: str = Column(String, primary_key=True)
    card_type: str = Column(String, nullable=False)
    credit_limit: Decimal = Column(Numeric(12, 2), nullable=False)
    country: str = Column(String(3), nullable=False)


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id: uuid.UUID = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    card_id: str = Column(String, ForeignKey("cards.card_id"), nullable=False)
    merchant_id: str = Column(String, nullable=False)
    merchant_category: str = Column(String, nullable=False)
    amount: Decimal = Column(Numeric(12, 2), nullable=False)
    currency: str = Column(String(3), nullable=False, default="USD")
    timestamp: datetime = Column(TIMESTAMP(timezone=True), nullable=False)
    is_fraud: bool = Column(Boolean, nullable=False)
    ingested_at: datetime = Column(TIMESTAMP(timezone=True), nullable=False, server_default="now()")

    __table_args__ = (
        Index("idx_transactions_card_id", "card_id"),
        Index("idx_transactions_timestamp", "timestamp"),
        Index("idx_transactions_is_fraud", "is_fraud"),
    )
