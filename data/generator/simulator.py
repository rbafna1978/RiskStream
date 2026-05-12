"""
Synthetic transaction simulator.

Generates a deterministic, calibrated stream of transactions suitable for
training fraud-detection models. Statistical parameters are sourced from
distributions.py — the Kaggle ULB dataset is NOT read at runtime.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import numpy as np

from data.generator.distributions import (
    CARD_TYPES,
    COUNTRIES,
    CREDIT_LIMITS,
    FRAUD_HOURLY_WEIGHTS,
    FRAUD_LIMIT_FRACTION_MU,
    FRAUD_LIMIT_FRACTION_SIGMA,
    FRAUD_RATE,
    HOURLY_WEIGHTS,
    LEGIT_AMOUNT_MU,
    LEGIT_AMOUNT_SIGMA,
    MAX_AMOUNT,
    MERCHANT_CATEGORIES,
    CardProfile,
)

logger = logging.getLogger(__name__)

NUM_CARDS = 10_000
NUM_MERCHANTS = 500

# Categories for merchant names (suffix index aligns with MERCHANT_CATEGORIES)
_MERCHANT_PREFIXES = [
    "FreshMart", "FuelStop", "HomeDepot", "NetShop", "MallStore",
    "PetWorld", "PlayZone", "BistroX", "SalonPlus", "FitLife",
    "TravelHub", "QuickBuy", "LocalMart", "GrocerNet", "CashPoint",
]


@dataclass
class TransactionRecord:
    transaction_id: uuid.UUID
    card_id: str
    merchant_id: str
    merchant_category: str
    amount: Decimal
    currency: str
    timestamp: datetime
    is_fraud: bool


@dataclass
class SimulatorOutput:
    transactions: list[TransactionRecord]
    cards: list[CardProfile]


class TransactionSimulator:
    """
    Generates synthetic transaction data with realistic fraud patterns.

    Card spending profiles are stable across their transaction history,
    which is critical for velocity-based feature engineering downstream.
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)
        self._cards: list[CardProfile] = []
        self._merchants: list[tuple[str, str]] = []  # (merchant_id, category)
        self._merchant_category_index: dict[str, list[int]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        n_transactions: int,
        start_date: date,
        end_date: date,
    ) -> SimulatorOutput:
        logger.info(
            "Generating %d transactions from %s to %s", n_transactions, start_date, end_date
        )
        self._build_cards()
        self._build_merchants()

        transactions = self._sample_transactions(n_transactions, start_date, end_date)
        logger.info("Generated %d transactions (%.4f%% fraud)", len(transactions),
                    100 * sum(t.is_fraud for t in transactions) / len(transactions))
        return SimulatorOutput(transactions=transactions, cards=self._cards)

    # ------------------------------------------------------------------
    # Card + merchant construction
    # ------------------------------------------------------------------

    def _build_cards(self) -> None:
        card_types, ct_weights = zip(*CARD_TYPES)
        countries, co_weights = zip(*COUNTRIES)
        categories, _ = zip(*MERCHANT_CATEGORIES)

        ct_weights_arr = np.array(ct_weights, dtype=float)
        ct_weights_arr /= ct_weights_arr.sum()
        co_weights_arr = np.array(co_weights, dtype=float)
        co_weights_arr /= co_weights_arr.sum()

        chosen_types = self._rng.choice(list(card_types), size=NUM_CARDS, p=ct_weights_arr)
        chosen_countries = self._rng.choice(list(countries), size=NUM_CARDS, p=co_weights_arr)

        for i in range(NUM_CARDS):
            ctype = str(chosen_types[i])
            country = str(chosen_countries[i])
            lo, hi = CREDIT_LIMITS[ctype]
            credit_limit = float(self._rng.uniform(lo, hi))

            # Card-level spending profile: drawn once and frozen
            mean_amount = float(np.exp(self._rng.normal(LEGIT_AMOUNT_MU, 0.4)))
            amount_sigma = float(self._rng.uniform(0.5, 1.2))
            txn_rate = float(self._rng.gamma(shape=1.5, scale=0.8))  # avg ~1.2 txns/day

            # Each card has 2-4 preferred merchant categories
            n_pref = int(self._rng.integers(2, 5))
            preferred = list(
                self._rng.choice(list(categories), size=n_pref, replace=False)
            )

            self._cards.append(
                CardProfile(
                    card_id=f"CARD_{i:06d}",
                    card_type=ctype,
                    credit_limit=round(credit_limit, 2),
                    country=country,
                    mean_amount=round(mean_amount, 2),
                    amount_sigma=round(amount_sigma, 4),
                    preferred_categories=preferred,
                    txn_rate=round(txn_rate, 4),
                )
            )

    def _build_merchants(self) -> None:
        categories, cat_weights = zip(*MERCHANT_CATEGORIES)
        cat_weights_arr = np.array(cat_weights, dtype=float)
        cat_weights_arr /= cat_weights_arr.sum()

        # Distribute merchants proportionally across categories
        merchant_categories = self._rng.choice(
            list(categories), size=NUM_MERCHANTS, p=cat_weights_arr
        )

        self._merchant_category_index = {c: [] for c in categories}

        for i, cat in enumerate(merchant_categories):
            cat_str = str(cat)
            mid = f"MER_{i:04d}"
            self._merchants.append((mid, cat_str))
            self._merchant_category_index[cat_str].append(i)

    # ------------------------------------------------------------------
    # Transaction sampling
    # ------------------------------------------------------------------

    def _sample_transactions(
        self,
        n: int,
        start_date: date,
        end_date: date,
    ) -> list[TransactionRecord]:
        start_dt = datetime(start_date.year, start_date.month, start_date.day, tzinfo=timezone.utc)
        end_dt = datetime(end_date.year, end_date.month, end_date.day, 23, 59, 59, tzinfo=timezone.utc)
        total_seconds = int((end_dt - start_dt).total_seconds())

        # Pre-compute fraud mask
        is_fraud_arr: np.ndarray = self._rng.random(n) < FRAUD_RATE

        # Sample card indices
        card_indices: np.ndarray = self._rng.integers(0, NUM_CARDS, size=n)

        # Deterministic UUIDs from the RNG so ON CONFLICT idempotency works
        uuid_bytes: np.ndarray = self._rng.bytes(16 * n)

        # Sample timestamps via hourly weight CDF
        timestamps = self._sample_timestamps(n, start_dt, total_seconds)

        # Resample hours for fraud transactions: night-concentrated (makes hour_of_day predictive)
        fraud_hourly = np.array(FRAUD_HOURLY_WEIGHTS, dtype=float)
        fraud_hourly /= fraud_hourly.sum()
        fraud_indices = np.where(is_fraud_arr)[0]
        if len(fraud_indices) > 0:
            fraud_hours = self._rng.choice(24, size=len(fraud_indices), p=fraud_hourly)
            for j, idx in enumerate(fraud_indices):
                ts = timestamps[idx]
                timestamps[idx] = ts.replace(hour=int(fraud_hours[j]))

        txns: list[TransactionRecord] = []
        for i in range(n):
            card = self._cards[card_indices[i]]
            is_fraud = bool(is_fraud_arr[i])
            amount = self._sample_amount(card, is_fraud)
            merchant_id, merchant_category = self._sample_merchant(card, is_fraud)
            txn_id = uuid.UUID(bytes=uuid_bytes[i * 16 : (i + 1) * 16])

            txns.append(
                TransactionRecord(
                    transaction_id=txn_id,
                    card_id=card.card_id,
                    merchant_id=merchant_id,
                    merchant_category=merchant_category,
                    amount=Decimal(str(amount)),
                    currency="USD",
                    timestamp=timestamps[i],
                    is_fraud=is_fraud,
                )
            )
        return txns

    def _sample_timestamps(
        self, n: int, start_dt: datetime, total_seconds: int
    ) -> list[datetime]:
        """Sample n timestamps with realistic hourly distribution."""
        hourly = np.array(HOURLY_WEIGHTS, dtype=float)
        hourly /= hourly.sum()

        # Day-level: uniform across date range
        day_offsets = self._rng.integers(0, max(1, total_seconds // 86400), size=n)
        # Hour-level: weighted
        hours = self._rng.choice(24, size=n, p=hourly)
        # Minute + second: uniform within hour
        minutes = self._rng.integers(0, 60, size=n)
        seconds = self._rng.integers(0, 60, size=n)

        return [
            start_dt + timedelta(days=int(day_offsets[i]), hours=int(hours[i]),
                                 minutes=int(minutes[i]), seconds=int(seconds[i]))
            for i in range(n)
        ]

    def _sample_amount(self, card: CardProfile, is_fraud: bool) -> float:
        if is_fraud:
            # High fraction of card's credit limit — makes amount_to_limit_ratio predictive
            fraction = float(np.clip(
                self._rng.normal(FRAUD_LIMIT_FRACTION_MU, FRAUD_LIMIT_FRACTION_SIGMA),
                0.20, 0.95,
            ))
            raw = card.credit_limit * fraction
        else:
            # Use card's own spending profile to maintain consistency
            raw = float(np.exp(self._rng.normal(
                np.log(max(card.mean_amount, 1.0)), card.amount_sigma
            )))
        return round(min(raw, MAX_AMOUNT), 2)

    def _sample_merchant(self, card: CardProfile, is_fraud: bool) -> tuple[str, str]:
        if is_fraud or not card.preferred_categories:
            # Fraud: pick any merchant (ignoring card preferences)
            idx = int(self._rng.integers(0, NUM_MERCHANTS))
        else:
            # Legitimate: 70% chance to use a preferred category
            if self._rng.random() < 0.70:
                pref_cat = card.preferred_categories[
                    int(self._rng.integers(0, len(card.preferred_categories)))
                ]
                candidates = self._merchant_category_index.get(pref_cat, [])
                if candidates:
                    idx = candidates[int(self._rng.integers(0, len(candidates)))]
                else:
                    idx = int(self._rng.integers(0, NUM_MERCHANTS))
            else:
                idx = int(self._rng.integers(0, NUM_MERCHANTS))

        return self._merchants[idx]
