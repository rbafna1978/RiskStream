"""
Online feature pipeline.

Maintains rolling aggregate state in Redis using sorted sets.
All read and write operations use pipelined Redis commands.

Key schema:
  riskstream:card:{card_id}:tx_history
      score  = unix timestamp (float seconds)
      member = "{amount:.6f}:{transaction_id}"

  riskstream:merchant:{merchant_id}:tx_history
      score  = unix timestamp (float seconds)
      member = "{transaction_id}"

TTL on every key: 8 days (covers the 7-day window with a 1-day buffer).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import redis

from config.settings import settings
from features.feature_definitions import (
    DEFAULT_TIME_SINCE_LAST_TX,
    SHARED_CARD_ROLLING_FEATURES,
    SHARED_MERCHANT_ROLLING_FEATURES,
    WINDOW_1H_SECS,
    WINDOW_7D_SECS,
    WINDOW_24H_SECS,
    compute_card_rolling_features,
    compute_std,
)

logger = logging.getLogger(__name__)


def _card_key(card_id: str) -> str:
    return f"riskstream:card:{card_id}:tx_history"


def _merchant_key(merchant_id: str) -> str:
    return f"riskstream:merchant:{merchant_id}:tx_history"


class OnlinePipeline:
    def __init__(self, redis_url: str | None = None) -> None:
        url = redis_url or settings.redis_url
        self._redis = redis.from_url(url, decode_responses=True)
        self._ttl = settings.redis_key_ttl_seconds

    # ── Writes ────────────────────────────────────────────────────────────────

    def update_card_aggregates(self, transaction: dict[str, Any]) -> None:
        """
        Record a new transaction in the card's sorted set.
        Call this AFTER getting features for the current transaction.
        """
        card_id    = transaction["card_id"]
        amount     = float(transaction["amount"])
        ts         = _to_epoch(transaction["timestamp"])
        txn_id     = str(transaction["transaction_id"])
        member     = f"{amount:.6f}:{txn_id}"

        key = _card_key(card_id)
        with self._redis.pipeline(transaction=False) as pipe:
            pipe.zadd(key, {member: ts})
            pipe.expire(key, self._ttl)
            pipe.execute()

    def update_merchant_aggregates(self, transaction: dict[str, Any]) -> None:
        """
        Record a new transaction in the merchant's sorted set.
        Call this AFTER getting features for the current transaction.
        """
        merch_id = transaction["merchant_id"]
        ts       = _to_epoch(transaction["timestamp"])
        txn_id   = str(transaction["transaction_id"])

        key = _merchant_key(merch_id)
        with self._redis.pipeline(transaction=False) as pipe:
            pipe.zadd(key, {txn_id: ts})
            pipe.expire(key, self._ttl)
            pipe.execute()

    # ── Reads ─────────────────────────────────────────────────────────────────

    def get_card_features(
        self, card_id: str, timestamp: datetime
    ) -> dict[str, float | int]:
        """
        Return all card rolling features for card_id at the given timestamp.

        The sorted set is assumed to contain ONLY transactions that occurred
        strictly before `timestamp` (caller is responsible for this invariant).
        """
        ts   = _to_epoch(timestamp)
        key  = _card_key(card_id)

        # Single pipeline round-trip: fetch the full 7-day window members with
        # scores (the widest window we need) and the most-recent entry (for
        # time_since_last_tx). The 1h / 24h subsets are derived by score filter.
        with self._redis.pipeline(transaction=False) as pipe:
            pipe.zrangebyscore(key, ts - WINDOW_7D_SECS, ts, withscores=True)
            pipe.zrevrangebyscore(key, ts, "-inf", start=0, num=1, withscores=True)
            results = pipe.execute()

        members_7d: list[tuple[str, float]] = results[0]
        last_entry: list[tuple[str, float]] = results[1]

        # Parse amounts and split by 1h / 24h / 7d window
        amounts_7d:  list[float] = []
        amounts_24h: list[float] = []
        amounts_1h:  list[float] = []
        lo_1h  = ts - WINDOW_1H_SECS
        lo_24h = ts - WINDOW_24H_SECS

        for member, score in members_7d:
            amt = float(member.split(":", 1)[0])
            amounts_7d.append(amt)
            if score >= lo_24h:
                amounts_24h.append(amt)
                if score >= lo_1h:
                    amounts_1h.append(amt)

        count_7d  = len(amounts_7d)
        count_24h = len(amounts_24h)
        count_1h  = len(amounts_1h)

        if last_entry:
            _, last_ts = last_entry[0]
            time_since = ts - last_ts
        else:
            time_since = DEFAULT_TIME_SINCE_LAST_TX

        return {
            "tx_count_1h":        count_1h,
            "tx_count_24h":       count_24h,
            "tx_amount_sum_1h":   sum(amounts_1h),
            "tx_amount_avg_24h":  sum(amounts_24h) / count_24h if count_24h else 0.0,
            "tx_amount_std_24h":  compute_std(amounts_24h),
            "time_since_last_tx": time_since,
            "tx_count_7d":        count_7d,
            "tx_amount_avg_7d":   sum(amounts_7d) / count_7d if count_7d else 0.0,
            "tx_amount_std_7d":   compute_std(amounts_7d),
        }

    def get_merchant_features(
        self, merchant_id: str, timestamp: datetime
    ) -> dict[str, int]:
        """
        Return merchant rolling features at the given timestamp.
        """
        ts  = _to_epoch(timestamp)
        key = _merchant_key(merchant_id)

        with self._redis.pipeline(transaction=False) as pipe:
            pipe.zcount(key, ts - WINDOW_24H_SECS, ts)
            results = pipe.execute()

        return {"merchant_tx_count_24h": int(results[0])}

    def flush_card(self, card_id: str) -> None:
        """Remove all history for a card. Used in tests."""
        self._redis.delete(_card_key(card_id))

    def flush_merchant(self, merchant_id: str) -> None:
        """Remove all history for a merchant. Used in tests."""
        self._redis.delete(_merchant_key(merchant_id))


# ── Helpers ───────────────────────────────────────────────────────────────────


def _to_epoch(ts: datetime | float | int) -> float:
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.timestamp()
    return float(ts)
