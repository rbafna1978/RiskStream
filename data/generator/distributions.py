"""
Statistical distribution parameters calibrated to real-world fraud patterns.
Source: Kaggle Credit Card Fraud Detection dataset (ULB) statistics + domain literature.
Parameters are hardcoded — the actual dataset is NOT used.
"""

from dataclasses import dataclass, field

FRAUD_RATE: float = 0.00172  # ~0.172% per Kaggle ULB dataset

# Amount distributions: log-normal parameterised as (mu, sigma) of the underlying normal
# Legitimate: right-skewed, median ~$22, tail to $25k+
LEGIT_AMOUNT_MU: float = 3.15   # exp(3.15) ≈ $23
LEGIT_AMOUNT_SIGMA: float = 1.45

# Fraud: high relative to the card's own credit limit (amount_to_limit_ratio signal)
# Sampled as a fraction of the card's credit limit: median ~60%, range 20-95%
FRAUD_LIMIT_FRACTION_MU: float = 0.60
FRAUD_LIMIT_FRACTION_SIGMA: float = 0.18

# Maximum plausible transaction amount (cap outliers)
MAX_AMOUNT: float = 25_000.0

# Hourly volume weights (24 values, index = hour of day UTC-adjusted)
# Low volume 2-5am; twin peaks at 12pm and 6pm
HOURLY_WEIGHTS: list[float] = [
    0.012,  # 0
    0.008,  # 1
    0.005,  # 2
    0.004,  # 3
    0.005,  # 4
    0.010,  # 5
    0.022,  # 6
    0.038,  # 7
    0.052,  # 8
    0.060,  # 9
    0.065,  # 10
    0.068,  # 11
    0.072,  # 12  ← noon peak
    0.063,  # 13
    0.058,  # 14
    0.055,  # 15
    0.060,  # 16
    0.065,  # 17
    0.070,  # 18  ← evening peak
    0.062,  # 19
    0.052,  # 20
    0.040,  # 21
    0.028,  # 22
    0.016,  # 23
]

# Fraud hourly weights: concentrated 0am-5am (cardholder asleep, delayed detection)
FRAUD_HOURLY_WEIGHTS: list[float] = [
    0.100,  # 0
    0.100,  # 1
    0.100,  # 2
    0.100,  # 3
    0.100,  # 4
    0.100,  # 5
    0.021,  # 6
    0.021,  # 7
    0.021,  # 8
    0.021,  # 9
    0.021,  # 10
    0.021,  # 11
    0.021,  # 12
    0.021,  # 13
    0.021,  # 14
    0.021,  # 15
    0.021,  # 16
    0.021,  # 17
    0.025,  # 18
    0.025,  # 19
    0.025,  # 20
    0.025,  # 21
    0.025,  # 22
    0.025,  # 23
]

MERCHANT_CATEGORIES: list[tuple[str, float]] = [
    ("grocery_pos", 0.145),
    ("gas_transport", 0.098),
    ("home", 0.085),
    ("shopping_net", 0.083),
    ("shopping_pos", 0.081),
    ("kids_pets", 0.075),
    ("entertainment", 0.068),
    ("food_dining", 0.065),
    ("personal_care", 0.060),
    ("health_fitness", 0.055),
    ("travel", 0.048),
    ("misc_net", 0.044),
    ("misc_pos", 0.040),
    ("grocery_net", 0.030),
    ("cash_advance", 0.023),
]

CARD_TYPES: list[tuple[str, float]] = [
    ("visa",       0.52),
    ("mastercard", 0.30),
    ("amex",       0.11),
    ("discover",   0.07),
]

COUNTRIES: list[tuple[str, float]] = [
    ("USA", 0.78),
    ("GBR", 0.07),
    ("CAN", 0.05),
    ("AUS", 0.03),
    ("DEU", 0.03),
    ("FRA", 0.02),
    ("MEX", 0.02),
]

# Credit limit ranges per card type: (min, max) in USD
CREDIT_LIMITS: dict[str, tuple[float, float]] = {
    "visa":       (500.0,  25_000.0),
    "mastercard": (500.0,  20_000.0),
    "amex":       (2_000.0, 50_000.0),
    "discover":   (500.0,  15_000.0),
}


@dataclass
class CardProfile:
    """Per-card spending profile ensuring temporal consistency."""
    card_id: str
    card_type: str
    credit_limit: float
    country: str
    # Spending profile — determines what transactions for this card look like
    mean_amount: float
    amount_sigma: float
    preferred_categories: list[str] = field(default_factory=list)
    # Typical transactions per day (Poisson lambda)
    txn_rate: float = 1.0
