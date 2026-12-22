"""
Point-in-time merchant fraud rate, shared by the offline and online pipelines.

A label counts only once it has had LABEL_DELAY_SECS to arrive, so the rate for a
transaction never reflects its own outcome or anything later. The delay also means
a copy held in memory by the API stays exact if it is reloaded within that time.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left

from sqlalchemy import text

from db.session import get_engine
from features.feature_definitions import DEFAULT_MERCHANT_FRAUD_RATE, LABEL_DELAY_SECS

_LABELS = text("""
    SELECT merchant_id, EXTRACT(EPOCH FROM timestamp)::double precision, is_fraud
    FROM transactions
    ORDER BY timestamp
""")


class MerchantFraudHistory:
    """Transaction and fraud times per merchant. Add in time order."""

    def __init__(self) -> None:
        self._all: dict[str, array[float]] = {}
        self._fraud: dict[str, array[float]] = {}

    def add(self, merchant_id: str, ts_epoch: float, is_fraud: bool) -> None:
        self._all.setdefault(merchant_id, array("d")).append(ts_epoch)
        if is_fraud:
            self._fraud.setdefault(merchant_id, array("d")).append(ts_epoch)

    def rate(self, merchant_id: str, ts_epoch: float) -> float:
        """Share of the merchant's transactions known to be fraud just before ts_epoch."""
        cutoff = ts_epoch - LABEL_DELAY_SECS
        labelled = bisect_left(self._all.get(merchant_id, ()), cutoff)
        if not labelled:
            return DEFAULT_MERCHANT_FRAUD_RATE
        return bisect_left(self._fraud.get(merchant_id, ()), cutoff) / labelled

    def __len__(self) -> int:
        return len(self._all)


def load_merchant_history(database_url: str | None = None) -> MerchantFraudHistory:
    history = MerchantFraudHistory()
    with get_engine(database_url).connect().execution_options(stream_results=True) as conn:
        for merchant_id, ts_epoch, is_fraud in conn.execute(_LABELS):
            history.add(merchant_id, ts_epoch, is_fraud)
    return history
