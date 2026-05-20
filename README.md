# RiskStream

End-to-end real-time transaction fraud detection system built as a portfolio project
demonstrating production ML engineering depth.

**Stack:** Python 3.11 · PostgreSQL · Redis · XGBoost · FastAPI · Docker Compose

---

## Project Status

| Phase | What was built | Status |
|-------|---------------|--------|
| 1 | Synthetic data generator, PostgreSQL schema, idempotent ingestion loader | ✅ Complete |
| 2 | Offline feature pipeline (Parquet), online Redis aggregates, shared feature registry | ✅ Complete |
| 3 | Model training (XGBoost + Isolation Forest), MLflow tracking, Platt calibration | ✅ Complete |
| 4 | FastAPI inference endpoint, shadow deployment, hot model reload | ✅ Complete |
| 5 | PSI drift detection, automated retraining trigger, Prometheus metrics | 🔜 Upcoming |

---

## Quick Start

### Prerequisites

- Docker + Docker Compose
- Python 3.11+

### Setup

```bash
# Install dependencies
.venv/bin/pip install -r requirements.txt   # or: python3.11 -m venv .venv && pip install -r requirements.txt

# Start Postgres, Redis, and MLflow
docker compose up -d

# Load 500k synthetic transactions
.venv/bin/python -m ingestion.loader

# Compute merchant fraud rate statistics
.venv/bin/python -m features.offline.compute_merchant_stats

# Build the training feature dataset (→ data/features/training_features.parquet)
.venv/bin/python -m features.offline.pipeline

# Train and register the fraud detection model
.venv/bin/python -m models.training.train
```

### Run all tests

```bash
.venv/bin/python -m pytest tests/ -v
```

---

## Phase 1 — Synthetic Data Generation + Ingestion

Generates 500,000 synthetic credit card transactions calibrated to real-world fraud
distribution statistics (Kaggle ULB dataset parameters — dataset itself not used).

Key properties:
- **0.172% fraud rate** matching real-world class imbalance
- **Log-normal amount distributions** — fraud skews lower than legitimate (real fraud behaviour)
- **Realistic hourly volume curve** — low 2–5 am, twin peaks at noon and 6 pm
- **Per-card spending profiles** — each of 10,000 cards has a stable mean amount and preferred
  merchant categories, making velocity features meaningful
- **Deterministic** given a random seed; idempotent insertion via `ON CONFLICT DO NOTHING`

### Verify

```sql
-- psql postgresql://riskstream:riskstream@localhost:5432/riskstream

SELECT COUNT(*)                        FROM transactions;        -- 500000
SELECT AVG(is_fraud::int)              FROM transactions;        -- ~0.00172
SELECT MIN(timestamp), MAX(timestamp)  FROM transactions;
-- Zero duplicates:
SELECT COUNT(*) FROM (
  SELECT transaction_id, COUNT(*) FROM transactions GROUP BY 1 HAVING COUNT(*) > 1
) d;
```

---

## Phase 2 — Feature Engineering Pipeline

Two fully wired feature pipelines that share a single source of truth
(`features/feature_definitions.py`) to eliminate training/serving skew.

### Features (13 total)

| Feature | Type | Source |
|---------|------|--------|
| `amount_log` | float | Transaction (log1p of amount) |
| `hour_of_day` | int | Transaction (0–23) |
| `day_of_week` | int | Transaction (0–6) |
| `is_weekend` | bool | Transaction |
| `amount_to_limit_ratio` | float | Transaction ÷ card credit limit |
| `tx_count_1h` | int | Card rolling — last 1 h |
| `tx_count_24h` | int | Card rolling — last 24 h |
| `tx_amount_sum_1h` | float | Card rolling — last 1 h |
| `tx_amount_avg_24h` | float | Card rolling — last 24 h |
| `tx_amount_std_24h` | float | Card rolling — last 24 h (0.0 if ≤ 1 tx) |
| `time_since_last_tx` | float | Card rolling — seconds since last tx |
| `merchant_fraud_rate_historical` | float | Merchant lookup table (offline only) |
| `merchant_tx_count_24h` | int | Merchant rolling — last 24 h |

### Offline pipeline

Produces a **point-in-time correct** training dataset — rolling aggregates for each
transaction use only transactions with strictly earlier timestamps (no label leakage).
Uses bisect-based sliding windows over sorted per-card histories; processes 500k rows in
under 2 seconds.

```bash
.venv/bin/python -m features.offline.compute_merchant_stats   # populate merchant_features
.venv/bin/python -m features.offline.pipeline                 # → data/features/training_features.parquet
```

### Online pipeline

Maintains rolling state in Redis using sorted sets (score = unix timestamp).
All feature reads are a single pipeline round-trip; median latency < 5 ms.
Keys expire after 48 hours automatically.

```python
from features.online.pipeline import OnlinePipeline

pipeline = OnlinePipeline()

# After each new transaction arrives:
pipeline.update_card_aggregates(transaction)
pipeline.update_merchant_aggregates(transaction)

# At inference time (before updating):
card_feats     = pipeline.get_card_features(card_id, timestamp)
merchant_feats = pipeline.get_merchant_features(merchant_id, timestamp)
```

### Feature parity guarantee

The test suite includes a mandatory parity test that feeds the same transaction sequence
through both pipelines and asserts all shared rolling features match within 1e-6.

---

## Phase 3 — Model Training + MLflow

XGBoost + Isolation Forest ensemble trained on the 500k-row Parquet feature dataset, with
Platt calibration so output scores are true probabilities.

**Results:**

| Metric | Value |
|--------|-------|
| PR-AUC | 0.9588 |
| ROC-AUC | 0.9999 |
| Best F1 | 0.8978 (threshold = 0.76) |
| F1 @ 0.5 | 0.8901 |

**Pipeline steps:**
1. Feature selector validates all 13 features, fills nulls with column median
2. Stratified 80/20 train/test split preserving 0.172% fraud rate
3. Isolation Forest (contamination=0.002) adds `anomaly_score` as a 14th feature
4. XGBoost with `scale_pos_weight=581` and early stopping (stopped at iteration 71)
5. Platt calibration on held-out test set
6. Full evaluation suite — PR-AUC, ROC-AUC, F1 sweep, confusion matrices
7. MLflow experiment logged + model registered as `riskstream-fraud-detector` v1

**Top feature by importance:** `amount_to_limit_ratio` (97.9%) — fraud transactions are
generated at 20–95% of the card's credit limit, making this feature highly discriminative.

```bash
# Train and register (MLflow UI at http://localhost:5001)
.venv/bin/python -m models.training.train

# Apply shadow predictions migration
docker exec -i riskstream_postgres psql -U riskstream -d riskstream < db/migrations/003_shadow_predictions.sql

# Start the inference API (http://localhost:8000)
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

---

## Phase 4 — FastAPI Inference Endpoint + Shadow Deployment

Production-grade inference endpoint that fetches Redis features, scores with the registered
model, and returns a calibrated fraud probability in under 50ms p99.

### Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Score a transaction — returns fraud_score, is_fraud, risk_level, latency_ms |
| `/health` | GET | Service status, model version, Redis connectivity, uptime |
| `/metrics` | GET | Prometheus text — request count, p50/p95/p99 latency, fraud rate |
| `/admin/shadow/enable` | POST | Load a second model version for silent shadow scoring |
| `/admin/shadow/disable` | POST | Disable shadow scoring |
| `/admin/shadow/status` | GET | Shadow state + agreement rate over last 100 requests |

### Hot path design

1. Transaction-level features computed inline (no function call overhead)
2. Card rolling features — single Redis pipeline round-trip
3. Merchant rolling features — single Redis pipeline round-trip
4. Merchant historical fraud rate — in-memory dict loaded at startup (zero Postgres reads on hot path)
5. Isolation Forest → anomaly_score (14th feature)
6. Calibrated XGBoost scores 14-feature vector → fraud probability
7. Redis aggregates updated AFTER scoring (preserves point-in-time correctness)
8. Shadow model (if enabled) fires as `asyncio.create_task` — never delays primary response

### Shadow deployment

Results are written to `shadow_predictions` (Postgres). Agreement rate is computed over the
last 100 scored requests. Enabling shadow with the same model version gives 100% agreement
rate — useful as a smoke test before promoting a new version.

---

## Repository Structure

```
RiskStream/
├── config/settings.py              # All config via pydantic-settings
├── data/
│   ├── generator/                  # Synthetic transaction simulator
│   └── features/                   # Pipeline output (training_features.parquet)
├── db/
│   ├── models.py                   # SQLAlchemy ORM models
│   ├── session.py                  # DB session management
│   └── migrations/                 # init.sql + 002_merchant_features.sql + 003_shadow_predictions.sql
├── ingestion/loader.py             # Idempotent batch ingestion
├── features/
│   ├── feature_definitions.py      # Shared feature registry (single source of truth)
│   ├── offline/pipeline.py         # Batch Parquet pipeline
│   ├── offline/compute_merchant_stats.py
│   └── online/pipeline.py          # Redis rolling aggregates
├── models/
│   ├── training/
│   │   ├── feature_selector.py     # Parquet loader + validation
│   │   ├── calibration.py          # Platt scaling wrapper
│   │   ├── evaluator.py            # PR-AUC, ROC-AUC, confusion matrices
│   │   └── train.py                # Full training pipeline entrypoint
│   └── serving/
│       └── loader.py               # MLflow model + isolation forest loader (cached)
├── api/
│   ├── main.py                     # FastAPI app, lifespan, /health, /metrics
│   ├── routers/
│   │   ├── predict.py              # POST /predict — hot inference path
│   │   └── admin.py                # /admin/shadow/* endpoints
│   ├── middleware/latency.py       # Rolling latency deque, Prometheus counters
│   └── schemas/
│       ├── request.py              # TransactionRequest
│       └── response.py             # PredictionResponse, ShadowStatusResponse
├── Dockerfile.api                  # API container image
└── tests/                          # pytest suite (95 tests, all passing)
```
