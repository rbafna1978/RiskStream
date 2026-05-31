"""
Shared fixtures for behavioral scenario tests (tests/test_fraud_scenarios.py).

These fixtures spin up a real FastAPI TestClient with the live model loaded from
MLflow and a real Redis connection, then expose a small harness for building an
isolated per-card transaction history and submitting a scored transaction through
the /predict endpoint.

Isolation strategy: every scenario uses a unique card_id built from the
``SCENARIO_KEY_PREFIX`` so Redis state never collides with production keys or
other scenarios. The harness flushes every card it touches on teardown.

The whole module skips automatically if MLflow / Redis / the registered model are
not reachable, so the rest of the suite still runs in a bare environment.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pytest

# Unique prefix so scenario Redis keys are isolated from any real card history.
SCENARIO_KEY_PREFIX = "SCEN_TEST"

# Fixed reference "now" — all scenario histories are anchored relative to this so
# the 1h / 24h / 7d rolling windows are deterministic regardless of wall clock.
SCENARIO_NOW = datetime(2025, 6, 15, 12, 0, 0, tzinfo=timezone.utc)


def _services_available() -> bool:
    try:
        import redis as redis_lib

        from config.settings import settings

        r = redis_lib.from_url(settings.redis_url)
        r.ping()
    except Exception:
        return False

    try:
        import mlflow

        from config.settings import settings

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        client = mlflow.MlflowClient()
        versions = client.search_model_versions(f"name='{settings.model_name}'")
        return len(versions) > 0
    except Exception:
        return False


@pytest.fixture(scope="session")
def live_client():
    """A real TestClient with the live model + Redis. Session-scoped (model load is slow)."""
    if not _services_available():
        pytest.skip("MLflow model and/or Redis not reachable — skipping scenario tests")

    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        yield client


@dataclass
class ScenarioHarness:
    """Builds isolated per-card Redis history and submits scored transactions."""

    client: object
    pipeline: object
    _cards: list[str] = field(default_factory=list)

    def card_id(self, name: str) -> str:
        """Return a unique, prefixed card id and register it for cleanup."""
        cid = f"{SCENARIO_KEY_PREFIX}:{name}:{uuid.uuid4().hex[:8]}"
        self._cards.append(cid)
        self.pipeline.flush_card(cid)
        return cid

    def seed(
        self,
        card_id: str,
        amount: float,
        ts: datetime,
        merchant_id: str = "MER_0001",
    ) -> None:
        """Insert one historical transaction into the card's Redis history."""
        self.pipeline.update_card_aggregates(
            {
                "card_id": card_id,
                "merchant_id": merchant_id,
                "transaction_id": str(uuid.uuid4()),
                "amount": float(amount),
                "timestamp": ts,
            }
        )

    def seed_daily(
        self,
        card_id: str,
        amount: float,
        days: int,
        end: datetime | None = None,
        per_day: int = 1,
    ) -> None:
        """Seed `days` days of history at `per_day` transactions/day ending before `end`."""
        end = end or SCENARIO_NOW
        for d in range(1, days + 1):
            for k in range(per_day):
                ts = end - timedelta(days=d, hours=k)
                self.seed(card_id, amount, ts)

    def predict(
        self,
        card_id: str,
        amount: float,
        credit_limit: float,
        ts: datetime | None = None,
        merchant_id: str = "MER_0001",
        merchant_category: str = "grocery_pos",
        transaction_id: str | None = None,
    ) -> dict:
        """Submit a transaction to /predict and return the parsed JSON response."""
        payload = {
            "transaction_id": transaction_id or str(uuid.uuid4()),
            "card_id": card_id,
            "merchant_id": merchant_id,
            "merchant_category": merchant_category,
            "amount": float(amount),
            "card_credit_limit": float(credit_limit),
            "timestamp": (ts or SCENARIO_NOW).isoformat(),
        }
        resp = self.client.post("/predict", json=payload)
        assert resp.status_code == 200, f"/predict failed: {resp.status_code} {resp.text}"
        return resp.json()

    def cleanup(self) -> None:
        for cid in self._cards:
            self.pipeline.flush_card(cid)


@pytest.fixture()
def harness(live_client) -> ScenarioHarness:
    """Per-test harness; flushes all cards it created on teardown."""
    pipeline = live_client.app.state.online_pipeline
    h = ScenarioHarness(client=live_client, pipeline=pipeline)
    yield h
    h.cleanup()
