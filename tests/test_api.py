"""
Phase 4 test suite — FastAPI serving layer.

All tests use mocked dependencies (no real MLflow, Redis, or Postgres required).
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, _load_merchant_history
from api.middleware import latency as lat_module
from api.routers.predict import FEATURE_ORDER, _risk_level
from api.schemas.request import TransactionRequest
from api.schemas.response import PredictionResponse
from features.feature_definitions import FEATURE_NAMES, LABEL_DELAY_SECS
from features.merchant_history import MerchantFraudHistory
from models.serving.loader import get_feature_names


# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_model_mock(fraud_prob: float = 0.15) -> MagicMock:
    model = MagicMock()
    model.predict_proba.return_value = np.array([[1 - fraud_prob, fraud_prob]])
    return model


def _make_iso_forest_mock(anomaly: float = 0.05) -> MagicMock:
    iso = MagicMock()
    iso.decision_function.return_value = np.array([-anomaly])  # negated in predict.py
    return iso


def _make_online_pipeline_mock() -> MagicMock:
    pipeline = MagicMock()
    pipeline.get_card_features.return_value = {
        "tx_count_1h": 2,
        "tx_count_24h": 5,
        "tx_amount_sum_1h": 100.0,
        "tx_amount_avg_24h": 50.0,
        "tx_amount_std_24h": 10.0,
        "time_since_last_tx": 3600.0,
        "tx_count_7d": 12,
        "tx_amount_avg_7d": 48.0,
        "tx_amount_std_7d": 9.0,
    }
    pipeline.get_merchant_features.return_value = {"merchant_tx_count_24h": 20}
    pipeline._redis = MagicMock()
    return pipeline


@pytest.fixture(autouse=True)
def reset_latency_counters():
    """Reset latency module counters between tests."""
    lat_module._latencies.clear()
    lat_module._request_count = 0
    lat_module._fraud_count = 0
    yield


@pytest.fixture()
def client():
    """TestClient with mocked app.state — no real services required.

    Patches are applied before TestClient enters so the lifespan never
    touches real MLflow, Redis, or Postgres.
    """
    mock_model = _make_model_mock()
    mock_iso = _make_iso_forest_mock()
    mock_pipeline = _make_online_pipeline_mock()

    with (
        patch("api.main.load_model", return_value=mock_model),
        patch("api.main.load_isolation_forest", return_value=mock_iso),
        patch("api.main._load_merchant_history", return_value=MerchantFraudHistory()),
        patch("api.main._resolve_primary_version", return_value="1"),
        patch("api.main.OnlinePipeline", return_value=mock_pipeline),
    ):
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


@pytest.fixture()
def valid_payload() -> dict:
    return {
        "transaction_id": str(uuid.uuid4()),
        "card_id": "CARD_000001",
        "merchant_id": "MER_0001",
        "merchant_category": "grocery_pos",
        "amount": 45.50,
        "card_credit_limit": 5000.0,
        "timestamp": "2024-01-15T14:30:00Z",
    }


# ── Schema validation tests ────────────────────────────────────────────────────


def test_request_schema_rejects_negative_amount():
    with pytest.raises(Exception):
        TransactionRequest(
            transaction_id=uuid.uuid4(),
            card_id="CARD_000001",
            merchant_id="MER_0001",
            merchant_category="grocery_pos",
            amount=-10.0,
            card_credit_limit=5000.0,
        )


def test_request_schema_rejects_zero_amount():
    with pytest.raises(Exception):
        TransactionRequest(
            transaction_id=uuid.uuid4(),
            card_id="CARD_000001",
            merchant_id="MER_0001",
            merchant_category="grocery_pos",
            amount=0.0,
            card_credit_limit=5000.0,
        )


def test_request_schema_rejects_negative_limit():
    with pytest.raises(Exception):
        TransactionRequest(
            transaction_id=uuid.uuid4(),
            card_id="CARD_000001",
            merchant_id="MER_0001",
            merchant_category="grocery_pos",
            amount=50.0,
            card_credit_limit=-100.0,
        )


def test_request_schema_sets_default_timestamp():
    req = TransactionRequest(
        transaction_id=uuid.uuid4(),
        card_id="CARD_000001",
        merchant_id="MER_0001",
        merchant_category="grocery_pos",
        amount=50.0,
        card_credit_limit=5000.0,
    )
    assert req.timestamp is not None
    assert req.timestamp.tzinfo is not None


def test_request_schema_adds_utc_to_naive_timestamp():
    req = TransactionRequest(
        transaction_id=uuid.uuid4(),
        card_id="CARD_000001",
        merchant_id="MER_0001",
        merchant_category="grocery_pos",
        amount=50.0,
        card_credit_limit=5000.0,
        timestamp=datetime(2024, 1, 15, 14, 30, 0),  # naive
    )
    assert req.timestamp.tzinfo is not None


# ── Prediction response structure tests ───────────────────────────────────────


def test_predict_returns_200(client, valid_payload):
    resp = client.post("/predict", json=valid_payload)
    assert resp.status_code == 200


def test_predict_response_schema(client, valid_payload):
    resp = client.post("/predict", json=valid_payload)
    body = resp.json()
    # Validate via Pydantic
    parsed = PredictionResponse(**body)
    assert 0.0 <= parsed.fraud_score <= 1.0
    assert parsed.risk_level in ("LOW", "MEDIUM", "HIGH")
    assert isinstance(parsed.is_fraud, bool)
    assert isinstance(parsed.latency_ms, float)
    assert parsed.model_version == "1"


def test_predict_transaction_id_echoed(client, valid_payload):
    resp = client.post("/predict", json=valid_payload)
    assert resp.json()["transaction_id"] == valid_payload["transaction_id"]


def test_predict_low_fraud_score_returns_low_risk(client, valid_payload):
    app.state.primary_model = _make_model_mock(fraud_prob=0.1)
    resp = client.post("/predict", json=valid_payload)
    assert resp.json()["risk_level"] == "LOW"
    assert resp.json()["is_fraud"] is False


def test_predict_high_fraud_score_returns_high_risk(client, valid_payload):
    app.state.primary_model = _make_model_mock(fraud_prob=0.95)
    resp = client.post("/predict", json={**valid_payload, "amount": 150.0})
    assert resp.json()["risk_level"] == "HIGH"
    assert resp.json()["is_fraud"] is True


def test_predict_updates_redis_aggregates(client, valid_payload):
    client.post("/predict", json=valid_payload)
    pipeline = app.state.online_pipeline
    pipeline.update_card_aggregates.assert_called_once()
    pipeline.update_merchant_aggregates.assert_called_once()


def _served_merchant_rate(client, payload: dict) -> float:
    assert client.post("/predict", json=payload).status_code == 200
    X = app.state.iso_forest.decision_function.call_args[0][0]
    return float(X[0][FEATURE_NAMES.index("merchant_fraud_rate_historical")])


def test_predict_ignores_merchant_labels_that_had_not_arrived(client, valid_payload):
    now = datetime(2024, 1, 15, 14, 30, tzinfo=timezone.utc).timestamp()  # payload timestamp
    history = MerchantFraudHistory()
    history.add("MER_0001", now - LABEL_DELAY_SECS - 2, True)
    history.add("MER_0001", now - LABEL_DELAY_SECS - 1, False)
    history.add("MER_0001", now - 60, True)  # happened, but nobody knows it is fraud yet
    history.add("MER_0001", now + 60, True)  # has not happened
    app.state.merchant_history = history
    assert _served_merchant_rate(client, valid_payload) == 0.5


def test_predict_unknown_merchant_uses_the_training_default(client, valid_payload):
    """Training sees 0.0 for a merchant with no labels, so serving must send the same."""
    assert _served_merchant_rate(client, {**valid_payload, "merchant_id": "UNKNOWN"}) == 0.0


@pytest.mark.parametrize("tx_last_hour, expected", [(2, 0.25), (3, 0.8)])
def test_charge_matching_card_baseline_is_not_flagged_unless_bursting(
    client, valid_payload, tx_last_hour, expected
):
    """A usual amount is capped whatever the model says. A burst of them could be card testing."""
    app.state.primary_model = _make_model_mock(0.8)
    pipeline = app.state.online_pipeline
    pipeline.get_card_features.return_value = {
        **pipeline.get_card_features.return_value, "tx_count_1h": tx_last_hour,
    }
    assert client.post("/predict", json=valid_payload).json()["fraud_score"] == expected


# ── Feature order test ────────────────────────────────────────────────────────


def test_feature_order_matches_serving_contract():
    """FEATURE_ORDER in predict.py must exactly match get_feature_names()."""
    assert FEATURE_ORDER == get_feature_names()
    assert len(FEATURE_ORDER) == len(FEATURE_NAMES) + 1


def test_feature_order_exact_sequence():
    # Serving contract — registry features in order, anomaly_score appended last.
    # Hardcoded as a regression guard against accidental reordering.
    expected = [
        "amount_log",
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "amount_to_limit_ratio",
        "tx_count_1h",
        "tx_count_24h",
        "tx_amount_sum_1h",
        "tx_amount_avg_24h",
        "tx_amount_std_24h",
        "time_since_last_tx",
        "tx_count_7d",
        "tx_amount_avg_7d",
        "tx_amount_std_7d",
        "merchant_fraud_rate_historical",
        "merchant_tx_count_24h",
        "amount_vs_avg_ratio",
        "amount_z_score",
        "amount_vs_7d_avg",
        "amount_7d_z_score",
        "tx_velocity_ratio",
        "is_round_amount",
        "anomaly_score",
    ]
    assert FEATURE_ORDER == expected


def test_predict_calls_iso_forest_with_base_features(client, valid_payload):
    """Isolation forest receives the base feature vector (no anomaly_score yet)."""
    client.post("/predict", json=valid_payload)
    call_args = app.state.iso_forest.decision_function.call_args
    X = call_args[0][0]
    assert X.shape == (1, len(FEATURE_NAMES))


def test_predict_calls_model_with_all_features(client, valid_payload):
    """Calibrated model receives base features + anomaly_score."""
    client.post("/predict", json=valid_payload)
    call_args = app.state.primary_model.predict_proba.call_args
    X = call_args[0][0]
    assert X.shape == (1, len(FEATURE_NAMES) + 1)


# ── Latency middleware tests ───────────────────────────────────────────────────


def test_latency_middleware_records_requests(client, valid_payload):
    for _ in range(5):
        client.post("/predict", json=valid_payload)
    assert len(lat_module._latencies) == 5


def test_latency_percentiles_populated_after_requests(client, valid_payload):
    for _ in range(10):
        client.post("/predict", json=valid_payload)
    pcts = lat_module.get_latency_percentiles()
    assert pcts["p50"] > 0
    assert pcts["p99"] >= pcts["p95"] >= pcts["p50"]


def test_latency_percentiles_empty_returns_zeros():
    pcts = lat_module.get_latency_percentiles()
    assert pcts == {"p50": 0.0, "p95": 0.0, "p99": 0.0}


def test_request_counter_increments(client, valid_payload):
    client.post("/predict", json=valid_payload)
    client.post("/predict", json=valid_payload)
    assert lat_module.get_request_count() == 2


def test_fraud_counter_increments_on_fraud(client, valid_payload):
    app.state.primary_model = _make_model_mock(fraud_prob=0.99)
    client.post("/predict", json={**valid_payload, "amount": 150.0})
    assert lat_module.get_fraud_rate() == 1.0


# ── /health endpoint tests ────────────────────────────────────────────────────


def test_health_returns_200(client):
    resp = client.get("/health")
    assert resp.status_code == 200


def test_health_response_structure(client):
    resp = client.get("/health")
    body = resp.json()
    assert "status" in body
    assert "primary_model_version" in body
    assert "redis" in body
    assert "uptime_seconds" in body


# ── /metrics endpoint tests ───────────────────────────────────────────────────


def test_metrics_returns_200(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200


def test_metrics_prometheus_format(client, valid_payload):
    for _ in range(3):
        client.post("/predict", json=valid_payload)
    text = client.get("/metrics").text
    assert "riskstream_requests_total" in text
    assert "riskstream_latency_p99_ms" in text
    assert "riskstream_fraud_rate" in text
    assert "riskstream_model_info" in text
    # Must be valid Prometheus text: lines with values
    lines = [l for l in text.splitlines() if l and not l.startswith("#")]
    for line in lines:
        parts = line.split()
        assert len(parts) >= 2, f"Invalid Prometheus line: {line!r}"


# ── Shadow deployment tests ───────────────────────────────────────────────────


def test_shadow_enable_sets_state(client):
    shadow_model = _make_model_mock(fraud_prob=0.15)
    with patch("api.routers.admin.load_model_version", return_value=shadow_model):
        resp = client.post("/admin/shadow/enable", params={"version": "1"})
    assert resp.status_code == 200
    assert app.state.shadow_enabled is True
    assert app.state.shadow_version == "1"


def test_shadow_disable_clears_state(client):
    app.state.shadow_enabled = True
    app.state.shadow_version = "1"
    app.state.shadow_model = _make_model_mock()
    resp = client.post("/admin/shadow/disable")
    assert resp.status_code == 200
    assert app.state.shadow_enabled is False
    assert app.state.shadow_model is None


def test_shadow_status_returns_disabled_by_default(client):
    resp = client.get("/admin/shadow/status")
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is False


def test_shadow_scoring_writes_to_db(client, valid_payload):
    """Shadow task must insert one row per request when enabled."""
    app.state.shadow_model = _make_model_mock(fraud_prob=0.2)
    app.state.shadow_version = "1"
    app.state.shadow_enabled = True

    written: list[dict] = []

    def fake_write(*args):
        written.append(args)

    with patch("api.routers.predict._write_shadow_prediction", side_effect=fake_write):
        for _ in range(3):
            client.post("/predict", json=valid_payload)
        # Give background tasks a moment to execute
        import time
        time.sleep(0.05)

    assert len(written) == 3


def test_shadow_agreement_rate_100_percent_same_model(client, valid_payload):
    """Same model as shadow → agreement rate must be 1.0 on all requests."""
    shadow_model = _make_model_mock(fraud_prob=0.15)  # same prob as primary
    app.state.primary_model = _make_model_mock(fraud_prob=0.15)
    app.state.shadow_model = shadow_model
    app.state.shadow_version = "1"
    app.state.shadow_enabled = True

    rows: list[tuple] = []

    def capture_write(txn_id, ps, ss, pv, sv, agreed, pver, sver):
        rows.append((pv, sv, agreed))

    with patch("api.routers.predict._write_shadow_prediction", side_effect=capture_write):
        for _ in range(10):
            client.post("/predict", json=valid_payload)
        import time
        time.sleep(0.05)

    assert len(rows) == 10
    assert all(row[2] for row in rows), "All 10 shadow predictions must agree"


# ── Merchant cache tests ───────────────────────────────────────────────────────


def test_load_merchant_history_is_empty_on_db_failure():
    with patch("features.merchant_history.get_engine", side_effect=Exception("db down")):
        assert _load_merchant_history().rate("MER_0001", 1e12) == 0.0


def test_risk_level_thresholds():
    assert _risk_level(0.0) == "LOW"
    assert _risk_level(0.29) == "LOW"
    assert _risk_level(0.3) == "MEDIUM"
    assert _risk_level(0.69) == "MEDIUM"
    assert _risk_level(0.7) == "HIGH"
    assert _risk_level(1.0) == "HIGH"
