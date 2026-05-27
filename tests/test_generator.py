"""
Tests for the synthetic data generator.

All tests use a small transaction count for speed; statistical assertions
use tolerances appropriate for the sample size.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import date

import numpy as np
import pytest

from data.generator.distributions import (
    FRAUD_RATE,
    HOURLY_WEIGHTS,
    MERCHANT_CATEGORIES,
)
from data.generator.simulator import TransactionSimulator


N_SMALL = 50_000  # fast enough for unit tests; large enough for statistics
SEED = 42


@pytest.fixture(scope="module")
def sim_output():
    sim = TransactionSimulator(seed=SEED)
    return sim.generate(
        n_transactions=N_SMALL,
        start_date=date(2024, 1, 1),
        end_date=date(2024, 3, 31),
    )


# ---------------------------------------------------------------------------
# Fraud rate
# ---------------------------------------------------------------------------


def test_fraud_rate_within_bounds(sim_output):
    txns = sim_output.transactions
    fraud_count = sum(t.is_fraud for t in txns)
    observed_rate = fraud_count / len(txns)
    # Allow generous tolerance given sample size
    assert 0.001 <= observed_rate <= 0.003, (
        f"Fraud rate {observed_rate:.4%} outside [0.1%, 0.3%]"
    )


# ---------------------------------------------------------------------------
# Amount distributions
# ---------------------------------------------------------------------------


def test_fraud_and_legit_amounts_are_distinct(sim_output):
    """Fraud amounts should have a higher median than legitimate amounts.

    Fraud is modelled as high-value transactions (~60% of card credit limit),
    so the median fraud amount is far above the typical $23 legit median.
    """
    fraud_amounts = [float(t.amount) for t in sim_output.transactions if t.is_fraud]
    legit_amounts = [float(t.amount) for t in sim_output.transactions if not t.is_fraud]

    assert len(fraud_amounts) >= 10, "Not enough fraud transactions to compare amounts"

    fraud_median = np.median(fraud_amounts)
    legit_median = np.median(legit_amounts)

    assert fraud_median > legit_median, (
        f"Fraud median ({fraud_median:.2f}) should be higher than legit median ({legit_median:.2f})"
    )


def test_amount_distributions_have_distinct_log_means(sim_output):
    """Log-space means must differ between fraud and legitimate transactions."""
    fraud_log = [math.log(float(t.amount)) for t in sim_output.transactions
                 if t.is_fraud and float(t.amount) > 0]
    legit_log = [math.log(float(t.amount)) for t in sim_output.transactions
                 if not t.is_fraud and float(t.amount) > 0]

    fraud_log_mean = np.mean(fraud_log)
    legit_log_mean = np.mean(legit_log)

    # Fraud log-mean should be higher by at least 0.3 natural log units
    assert fraud_log_mean - legit_log_mean >= 0.3, (
        f"Log-mean gap too small: fraud={fraud_log_mean:.3f}, legit={legit_log_mean:.3f}"
    )


def test_all_amounts_positive(sim_output):
    for t in sim_output.transactions:
        assert float(t.amount) > 0, f"Non-positive amount: {t.amount}"


def test_all_amounts_within_cap(sim_output):
    from data.generator.distributions import MAX_AMOUNT
    for t in sim_output.transactions:
        assert float(t.amount) <= MAX_AMOUNT, f"Amount {t.amount} exceeds cap {MAX_AMOUNT}"


# ---------------------------------------------------------------------------
# Temporal distribution
# ---------------------------------------------------------------------------


def test_temporal_distribution_follows_hourly_curve(sim_output):
    """
    Transactions should follow the configured hourly weight curve.
    We verify that the overnight valley (2-5am) has significantly fewer
    transactions than the midday / evening peaks (12pm, 6pm).
    """
    hour_counts: Counter = Counter()
    for t in sim_output.transactions:
        hour_counts[t.timestamp.hour] += 1

    total = len(sim_output.transactions)
    # Observed fractions per hour
    observed = {h: hour_counts[h] / total for h in range(24)}

    # Valley hours: 2, 3, 4
    valley_mean = np.mean([observed[h] for h in [2, 3, 4]])
    # Peak hours: 12, 18
    peak_mean = np.mean([observed[h] for h in [12, 18]])

    assert peak_mean > valley_mean * 5, (
        f"Peak mean {peak_mean:.4f} not sufficiently above valley mean {valley_mean:.4f}"
    )


def test_transactions_span_full_date_range(sim_output):
    dates = {t.timestamp.date() for t in sim_output.transactions}
    assert min(dates) >= date(2024, 1, 1)
    assert max(dates) <= date(2024, 3, 31)


# ---------------------------------------------------------------------------
# Card spending profiles
# ---------------------------------------------------------------------------


def test_card_spending_profiles_are_consistent(sim_output):
    """
    Each card should have transactions grouped around its configured
    mean_amount (in log-space). The card's own mean amount must be a better
    predictor of its transactions than the global mean.
    """
    card_profiles = {c.card_id: c for c in sim_output.cards}

    # Build per-card transaction lists (legitimate only — fraud is intentionally different)
    card_txns: dict[str, list[float]] = {}
    for t in sim_output.transactions:
        if not t.is_fraud:
            card_txns.setdefault(t.card_id, []).append(float(t.amount))

    global_log_mean = np.mean([math.log(a) for amounts in card_txns.values() for a in amounts if a > 0])

    per_card_residuals_profile: list[float] = []
    per_card_residuals_global: list[float] = []

    for card_id, amounts in card_txns.items():
        if len(amounts) < 3:
            continue
        profile = card_profiles[card_id]
        card_log_mean = math.log(max(profile.mean_amount, 1.0))
        obs_log_mean = np.mean([math.log(a) for a in amounts if a > 0])
        per_card_residuals_profile.append(abs(obs_log_mean - card_log_mean))
        per_card_residuals_global.append(abs(obs_log_mean - global_log_mean))

    mean_profile_err = np.mean(per_card_residuals_profile)
    mean_global_err = np.mean(per_card_residuals_global)

    assert mean_profile_err < mean_global_err, (
        f"Profile-based prediction ({mean_profile_err:.4f}) should be better "
        f"than global mean prediction ({mean_global_err:.4f})"
    )


def test_card_preferred_categories_used_more_than_random(sim_output):
    """
    Cards should use their preferred merchant categories more often
    than a uniform distribution would predict.
    """
    card_profiles = {c.card_id: c for c in sim_output.cards}
    n_categories = len(MERCHANT_CATEGORIES)
    uniform_rate = 1.0 / n_categories

    preferred_hit_rates: list[float] = []

    for card_id, profile in card_profiles.items():
        if not profile.preferred_categories:
            continue
        card_txns = [
            t for t in sim_output.transactions
            if t.card_id == card_id and not t.is_fraud
        ]
        if len(card_txns) < 3:
            continue
        hit = sum(
            1 for t in card_txns
            if t.merchant_category in profile.preferred_categories
        )
        preferred_hit_rates.append(hit / len(card_txns))

    if not preferred_hit_rates:
        pytest.skip("No cards with enough transactions to test category preference")

    mean_hit_rate = np.mean(preferred_hit_rates)
    # Should be meaningfully above the uniform baseline
    # Each card has ~2-4 preferred categories; expected rate if uniform = (2-4)/15 ≈ 13-27%
    # With 70% preference probability, the actual rate should be much higher
    expected_min = uniform_rate * 2  # at least 2x uniform as a conservative lower bound
    assert mean_hit_rate > expected_min, (
        f"Mean preferred-category hit rate {mean_hit_rate:.3f} not above {expected_min:.3f}"
    )


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_output_is_deterministic():
    """Same seed must produce identical transaction IDs and amounts."""
    sim1 = TransactionSimulator(seed=99)
    out1 = sim1.generate(1000, date(2024, 1, 1), date(2024, 1, 31))

    sim2 = TransactionSimulator(seed=99)
    out2 = sim2.generate(1000, date(2024, 1, 1), date(2024, 1, 31))

    ids1 = [str(t.transaction_id) for t in out1.transactions]
    ids2 = [str(t.transaction_id) for t in out2.transactions]
    assert ids1 == ids2, "Same seed must produce identical transaction IDs"

    amounts1 = [float(t.amount) for t in out1.transactions]
    amounts2 = [float(t.amount) for t in out2.transactions]
    assert amounts1 == amounts2, "Same seed must produce identical amounts"
