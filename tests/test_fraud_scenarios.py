"""
Behavioral, end-to-end fraud scenarios.

Unlike the unit tests in test_api.py (which mock the model and Redis), these
exercise the FULL inference pipeline: real Redis-backed feature computation, the
live model loaded from MLflow, and the rule/personalization layer in
api/routers/predict.py.

Each scenario:
  1. builds an isolated transaction history for a UNIQUE card (via the `harness`
     fixture, which seeds Redis directly and cleans up afterwards),
  2. submits a new transaction through POST /predict,
  3. asserts the resulting risk_level matches the expected fraud behavior.

Risk bands (api.routers.predict._risk_level): LOW < 0.3 ≤ MEDIUM < 0.7 ≤ HIGH.

If a scenario fails, the fix belongs in the feature/model/rule logic — not in
lowering the assertion.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from tests.conftest import SCENARIO_NOW

pytestmark = pytest.mark.usefixtures("live_client")

LOW = "LOW"
MEDIUM = "MEDIUM"
HIGH = "HIGH"


def _assert_risk(resp: dict, allowed: set[str]) -> None:
    assert resp["risk_level"] in allowed, (
        f"expected risk in {allowed}, got {resp['risk_level']} "
        f"(fraud_score={resp['fraud_score']})"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Group 1 — Spending spike detection (personalization)
# ─────────────────────────────────────────────────────────────────────────────


def test_coffee_card_sudden_500_dollar_charge_is_suspicious(harness):
    """A card with 30 days of $4 coffee buys suddenly charges $500.

    The charge is ~125x the card's own 7-day average — a textbook account-takeover
    spike. Even though $500 is unremarkable in the population, it is wildly out of
    character for THIS card, so it must score MEDIUM or HIGH.
    """
    card = harness.card_id("coffee_spike")
    harness.seed_daily(card, amount=4.0, days=30)
    resp = harness.predict(card, amount=500.0, credit_limit=8000.0)
    _assert_risk(resp, {MEDIUM, HIGH})


def test_big_spender_500_dollar_charge_is_normal(harness):
    """A card with 30 days of $500 purchases makes another $500 purchase.

    $500 is exactly this card's baseline (ratio ≈ 1.0, z ≈ 0), so despite the
    large absolute amount it must score LOW — personalization should recognise
    it as routine.
    """
    card = harness.card_id("big_spender")
    harness.seed_daily(card, amount=500.0, days=30)
    resp = harness.predict(card, amount=500.0, credit_limit=8000.0)
    _assert_risk(resp, {LOW})


def test_coffee_card_small_increase_is_not_a_spike(harness):
    """A $4-coffee card spends $5. A 1.25x deviation is noise, not a spike → LOW."""
    card = harness.card_id("coffee_small")
    harness.seed_daily(card, amount=4.0, days=30)
    resp = harness.predict(card, amount=5.0, credit_limit=8000.0)
    _assert_risk(resp, {LOW})


def test_new_card_moderate_charge_no_baseline(harness):
    """A brand-new card (no history) makes a $500 charge.

    With no baseline there is no per-card z-score signal, so the system must fall
    back on the population model. A single moderate charge should land LOW or
    MEDIUM — not be force-flagged as fraud.
    """
    card = harness.card_id("new_card")
    resp = harness.predict(card, amount=500.0, credit_limit=8000.0)
    _assert_risk(resp, {LOW, MEDIUM})


# ─────────────────────────────────────────────────────────────────────────────
# Group 2 — Velocity fraud
# ─────────────────────────────────────────────────────────────────────────────


def test_15_transactions_in_an_hour_triggers_high(harness):
    """16th transaction after 15 in 60 minutes → HIGH (card-testing burst)."""
    card = harness.card_id("velocity_burst")
    for i in range(1, 16):
        harness.seed(card, amount=40.0, ts=SCENARIO_NOW - timedelta(minutes=3 * i))
    resp = harness.predict(card, amount=40.0, credit_limit=5000.0)
    _assert_risk(resp, {HIGH})


def test_3_transactions_in_an_hour_is_normal(harness):
    """4th transaction after only 3 in an hour is normal velocity → LOW."""
    card = harness.card_id("velocity_normal")
    for i in range(1, 4):
        harness.seed(card, amount=40.0, ts=SCENARIO_NOW - timedelta(minutes=15 * i))
    resp = harness.predict(card, amount=40.0, credit_limit=5000.0)
    _assert_risk(resp, {LOW})


def test_20_transactions_over_a_day_is_normal(harness):
    """20 transactions spread across 24h (not bursty) → next one LOW."""
    card = harness.card_id("velocity_spread")
    for i in range(1, 21):
        harness.seed(card, amount=40.0, ts=SCENARIO_NOW - timedelta(minutes=70 * i))
    resp = harness.predict(card, amount=40.0, credit_limit=5000.0)
    _assert_risk(resp, {LOW})


# ─────────────────────────────────────────────────────────────────────────────
# Group 3 — Amount vs credit limit
# ─────────────────────────────────────────────────────────────────────────────


def test_amount_over_credit_limit_is_high(harness):
    """A charge exceeding the credit limit is physically impossible legitimately → HIGH."""
    card = harness.card_id("overlimit")
    harness.seed_daily(card, amount=100.0, days=10)
    resp = harness.predict(card, amount=6000.0, credit_limit=5000.0)
    _assert_risk(resp, {HIGH})


def test_95pct_limit_on_low_spend_card_is_high(harness):
    """95% of limit on a card that normally uses ~10% → HIGH.

    The charge is both near the limit AND ~9.5x the card's baseline, so it is
    anomalous on both axes.
    """
    card = harness.card_id("limit_lowspend")
    harness.seed_daily(card, amount=500.0, days=30)  # 10% of a 5000 limit
    resp = harness.predict(card, amount=4750.0, credit_limit=5000.0)
    _assert_risk(resp, {HIGH})


def test_95pct_limit_on_high_spend_card_is_not_high(harness):
    """95% of limit on a card that normally uses ~90% → MEDIUM or LOW.

    High utilisation is this card's normal behavior (ratio ≈ 1.05), so
    personalization must keep it out of the HIGH band.
    """
    card = harness.card_id("limit_highspend")
    harness.seed_daily(card, amount=4500.0, days=30)  # 90% of a 5000 limit
    resp = harness.predict(card, amount=4750.0, credit_limit=5000.0)
    _assert_risk(resp, {LOW, MEDIUM})


def test_50pct_limit_consistent_card_is_low(harness):
    """A charge at 50% of limit, consistent with the card's own baseline → LOW."""
    card = harness.card_id("limit_half")
    harness.seed_daily(card, amount=2500.0, days=30)  # 50% of a 5000 limit
    resp = harness.predict(card, amount=2500.0, credit_limit=5000.0)
    _assert_risk(resp, {LOW})


# ─────────────────────────────────────────────────────────────────────────────
# Group 4 — Time-of-day anomalies
# ─────────────────────────────────────────────────────────────────────────────


def test_daytime_card_transacts_at_3am_is_suspicious(harness):
    """A card that only ever transacts 9am–6pm suddenly transacts at 3am → MEDIUM/HIGH."""
    card = harness.card_id("daytime_card")
    # 30 days of daytime (14:00) transactions
    for d in range(1, 31):
        ts = (SCENARIO_NOW - timedelta(days=d)).replace(hour=14)
        harness.seed(card, amount=50.0, ts=ts)
    three_am = SCENARIO_NOW.replace(hour=3)
    resp = harness.predict(card, amount=50.0, credit_limit=5000.0, ts=three_am)
    _assert_risk(resp, {MEDIUM, HIGH})


def test_mixed_hours_card_at_3am_is_tolerable(harness):
    """A card that already transacts at varied hours transacting at 3am → LOW/MEDIUM."""
    card = harness.card_id("mixed_hours")
    hours = [2, 8, 13, 19, 23, 4, 11, 16, 21, 6]
    for d, h in enumerate(hours * 3, start=1):
        ts = (SCENARIO_NOW - timedelta(days=d)).replace(hour=h)
        harness.seed(card, amount=50.0, ts=ts)
    three_am = SCENARIO_NOW.replace(hour=3)
    resp = harness.predict(card, amount=50.0, credit_limit=5000.0, ts=three_am)
    _assert_risk(resp, {LOW, MEDIUM})


# ─────────────────────────────────────────────────────────────────────────────
# Group 5 — Legitimate diverse spending
# ─────────────────────────────────────────────────────────────────────────────


def test_gradually_increasing_spend_then_large_charge_is_low(harness):
    """A card whose spend ramps up over 30 days (e.g. a raise) makes a large but
    in-trend charge → LOW. Recent 7-day average tracks the new higher level."""
    card = harness.card_id("salary_raise")
    for d in range(30, 0, -1):
        # Older days cheaper, recent days pricier; last week ≈ $300
        amount = 100.0 + (30 - d) * 7.0
        harness.seed(card, amount=amount, ts=SCENARIO_NOW - timedelta(days=d))
    resp = harness.predict(card, amount=310.0, credit_limit=8000.0)
    _assert_risk(resp, {LOW})


def test_weekly_grocery_run_same_merchant_is_low(harness):
    """A consistent weekly grocery run at the same merchant and amount → LOW."""
    card = harness.card_id("weekly_grocery")
    for w in range(1, 9):
        harness.seed(card, amount=120.0, ts=SCENARIO_NOW - timedelta(days=7 * w), merchant_id="MER_0002")
    resp = harness.predict(card, amount=120.0, credit_limit=6000.0, merchant_id="MER_0002")
    _assert_risk(resp, {LOW})


def test_first_ever_transaction_reasonable_amount_is_low(harness):
    """The very first transaction on a new card, for a reasonable amount → LOW."""
    card = harness.card_id("first_txn")
    resp = harness.predict(card, amount=60.0, credit_limit=5000.0)
    _assert_risk(resp, {LOW})


def test_steady_local_spending_pattern_continues_is_low(harness):
    """A card used consistently at the same merchants/amounts for 30 days, doing
    the same thing again → LOW."""
    card = harness.card_id("steady_local")
    for d in range(1, 31):
        harness.seed(card, amount=75.0, ts=SCENARIO_NOW - timedelta(days=d), merchant_id="MER_0003")
    resp = harness.predict(card, amount=75.0, credit_limit=5000.0, merchant_id="MER_0003")
    _assert_risk(resp, {LOW})


# ─────────────────────────────────────────────────────────────────────────────
# Group 6 — Edge cases
# ─────────────────────────────────────────────────────────────────────────────


def test_one_cent_transaction_does_not_crash_and_is_low(harness):
    """A $0.01 transaction must score (not crash) and is clearly LOW."""
    card = harness.card_id("one_cent")
    resp = harness.predict(card, amount=0.01, credit_limit=5000.0)
    _assert_risk(resp, {LOW})


def test_single_prior_transaction_no_std_crash(harness):
    """A card with exactly one prior transaction must not crash on std computation
    (population std of one sample is 0.0)."""
    card = harness.card_id("single_prior")
    harness.seed(card, amount=60.0, ts=SCENARIO_NOW - timedelta(hours=2))
    resp = harness.predict(card, amount=65.0, credit_limit=5000.0)
    assert 0.0 <= resp["fraud_score"] <= 1.0
    _assert_risk(resp, {LOW})


def test_unknown_merchant_uses_global_rate(harness):
    """A merchant absent from the merchant_features cache must fall back to the
    global mean fraud rate without crashing."""
    card = harness.card_id("unknown_merchant")
    resp = harness.predict(
        card, amount=60.0, credit_limit=5000.0, merchant_id="MERCHANT_NOT_IN_CACHE_ZZZ"
    )
    assert 0.0 <= resp["fraud_score"] <= 1.0
    _assert_risk(resp, {LOW})


def test_duplicate_transaction_id_is_idempotent(harness):
    """Submitting the same transaction_id twice must not double-count the card's
    history in Redis (member keyed by amount:txn_id, so ZADD updates in place)."""
    card = harness.card_id("idempotent")
    txn_id = "11111111-1111-1111-1111-111111111111"
    harness.predict(card, amount=80.0, credit_limit=5000.0, transaction_id=txn_id)
    harness.predict(card, amount=80.0, credit_limit=5000.0, transaction_id=txn_id)

    # After two identical submissions the card should have exactly one stored tx.
    feats = harness.pipeline.get_card_features(card, SCENARIO_NOW + timedelta(minutes=1))
    assert feats["tx_count_24h"] == 1, f"expected 1 stored tx, got {feats['tx_count_24h']}"
