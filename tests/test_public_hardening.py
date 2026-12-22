"""What stands between the open internet and the public demo."""

from __future__ import annotations

import pytest

from config.settings import settings
from tests.test_api import client, valid_payload  # noqa: F401  (fixtures)


@pytest.fixture()
def limited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "rate_limit_per_minute", 3)


def test_predict_is_limited_per_client(limited, client, valid_payload) -> None:  # noqa: F811
    codes = [client.post("/predict", json=valid_payload).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]


def test_limit_response_says_when_to_retry(limited, client, valid_payload) -> None:  # noqa: F811
    for _ in range(3):
        client.post("/predict", json=valid_payload)
    refused = client.post("/predict", json=valid_payload)
    assert 1 <= int(refused.headers["Retry-After"]) <= 60


def test_health_is_never_limited(limited, client) -> None:  # noqa: F811
    assert {client.get("/health").status_code for _ in range(10)} == {200}


def test_limiter_separates_clients_and_forgets_old_windows() -> None:
    from api.middleware.rate_limit import FixedWindowLimiter

    lim = FixedWindowLimiter()
    assert [lim.allow("a", 2, now=0.0) for _ in range(3)] == [True, True, False]
    assert lim.allow("b", 2, now=1.0)
    assert lim.allow("a", 2, now=60.0)  # new window
    assert len(lim.counts) == 1  # memory is bounded by one window's clients


def test_forged_forwarded_header_does_not_reset_the_limit(limited, client, valid_payload) -> None:  # noqa: F811
    codes = [
        client.post("/predict", json=valid_payload, headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code
        for i in range(5)
    ]
    assert codes[-1] == 429


def test_admin_requires_the_token_when_one_is_set(monkeypatch, client) -> None:  # noqa: F811
    monkeypatch.setattr(settings, "admin_token", "s3cret")
    assert client.get("/admin/shadow/status").status_code == 401
    assert client.post("/admin/retrain").status_code == 401
    assert client.get("/admin/shadow/status", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert client.get("/admin/shadow/status", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_retraining_sends_the_token_to_reload(monkeypatch) -> None:
    import httpx

    from monitoring.alerts.handler import _call_reload_endpoint

    monkeypatch.setattr(settings, "admin_token", "s3cret")
    seen: dict = {}
    monkeypatch.setattr(httpx, "post", lambda url, **kw: seen.update(kw) or httpx.Response(200, json={}))
    _call_reload_endpoint()
    assert seen["headers"] == {"X-Admin-Token": "s3cret"}


@pytest.mark.parametrize(
    "bad",
    [
        {"amount": 1e12},  # overflows NUMERIC(12, 2) and would fail its whole log batch
        {"amount": "Infinity"},
        {"amount": "NaN"},
        {"card_credit_limit": 1e-300},
        {"card_id": "x" * 65},
        {"card_id": "nul\x00byte"},  # Postgres rejects NUL in text
        {"merchant_id": ""},
    ],
)
def test_rejects_input_that_storage_cannot_hold(client, valid_payload, bad) -> None:  # noqa: F811
    assert client.post("/predict", json={**valid_payload, **bad}).status_code == 422
