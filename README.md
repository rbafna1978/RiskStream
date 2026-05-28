# RiskStream

Real-time transaction fraud detection system. Scores transactions in under 50ms p99 using an XGBoost + Isolation Forest ensemble, with online feature computation from Redis rolling aggregates, MLflow model versioning, PSI-based drift detection, and zero-downtime hot model reload.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          RiskStream Pipeline                            │
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐  │
│  │  Synthetic   │───▶│  PostgreSQL  │───▶│   Offline Feature        │  │
│  │  Generator   │    │  (500k txns) │    │   Pipeline (Parquet)     │  │
│  │  500k txns   │    │              │    │   point-in-time correct   │  │
│  └──────────────┘    └──────┬───────┘    └──────────┬───────────────┘  │
│                             │                        │                  │
│                             │                        ▼                  │
│                             │            ┌──────────────────────────┐  │
│                             │            │   Model Training          │  │
│                             │            │   XGBoost (14 features)   │  │
│                             │            │   + Isolation Forest      │  │
│                             │            │   + Platt calibration     │  │
│                             │            │   PR-AUC = 0.9588         │  │
│                             │            │   Registered in MLflow    │  │
│                             │            └──────────────────────────┘  │
│                             │                                           │
│  ┌──────────────┐           │            ┌──────────────────────────┐  │
│  │    Redis     │◀──────────┘            │   PSI Drift Detector     │  │
│  │  Rolling     │                        │   Nightly @ 02:00        │  │
│  │  Aggregates  │                        │   Auto-retrain on PSI    │  │
│  │  (48h TTL)   │                        │   ≥ 0.2                  │  │
│  └──────┬───────┘                        └──────────────────────────┘  │
│         │                                                               │
│         ▼                                                               │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                     FastAPI Inference Layer                       │  │
│  │                                                                   │  │
│  │  POST /predict          — score transaction (< 50ms p99)         │  │
│  │  GET  /metrics          — Prometheus text format                 │  │
│  │  POST /admin/shadow/*   — shadow deployment enable/disable       │  │
│  │  POST /admin/reload     — hot-swap primary model                 │  │
│  │  POST /admin/drift/run  — on-demand drift detection              │  │
│  │  POST /admin/retrain    — manual retraining trigger              │  │
│  └──────────────────────────┬─────────────────────────────────────┘   │
│                              │                                          │
│                              ▼                                          │
│              ┌─────────────────────────────────────┐                   │
│              │   Streamlit Dashboard (port 8501)    │                   │
│              │   System Overview / Live Scoring /   │                   │
│              │   Model Performance / Drift Monitor / │                  │
│              │   Retraining History                 │                   │
│              └─────────────────────────────────────┘                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## What Makes This Non-Trivial

**Point-in-time correct features.** The offline pipeline computes rolling aggregates (tx count 1h/24h, amount sum/avg/std) using only transactions that occurred strictly before each event. No label leakage. The online pipeline replicates the same logic using Redis sorted sets so training and serving produce identical feature vectors.

**Training/serving skew prevention.** Feature names and order are defined once in `features/registry.py` and imported by both the training pipeline and the serving layer. The feature contract is enforced at module import time — a mismatch raises at startup, not at inference.

**Isolation Forest as a feature, not a gate.** Anomaly score from Isolation Forest is computed from the 13-dimensional feature vector and fed as a 14th feature into XGBoost. XGBoost learns how much to trust it. This avoids the false positive rate problems of a hard anomaly gate and captures non-linear interactions between anomaly signal and transaction context.

**Sub-50ms hot path.** No Postgres reads during inference. Merchant fraud rates are loaded into memory at startup. Card and merchant rolling aggregates come from Redis. Model inference is in-process. The only blocking I/O is a Redis pipeline read, which completes in ~1ms on localhost.

**Zero-downtime model reload.** `POST /admin/reload` clears the module-level model cache, fetches the latest registered MLflow version, and swaps `app.state` atomically. In-flight requests finish on the old model; new requests get the new one. No restart required.

**Shadow deployment.** Two model versions score every request simultaneously. Shadow scores are written to `shadow_predictions` in a non-blocking background task — primary response latency is unaffected. Agreement rate is tracked via `/admin/shadow/status`.

**PSI-based drift detection with automated retraining.** Population Stability Index is computed using quantile-based bucket edges derived from the training distribution (not fixed-width), which handles skewed financial data correctly. A nightly APScheduler job checks all 14 features. PSI ≥ 0.2 on any feature triggers a full retraining run, MLflow registration, and hot-swap without manual intervention.

---

## Performance

| Metric | Value |
|--------|-------|
| PR-AUC | 0.9588 |
| ROC-AUC | ~0.99 |
| Inference latency target | < 50ms p99 |
| Feature pipeline throughput | 500k rows in ~1s |
| Redis aggregate reads | < 5ms |
| Synthetic dataset | 500k transactions, 90 days, calibrated fraud rate |

---

## Quick Start

**Prerequisites:** Docker, Docker Compose, Python 3.11+

```bash
# Clone and start everything with a single command
git clone <repo>
cd RiskStream
docker compose up --build
```

The `init` container runs automatically and handles the full setup sequence:
1. Applies all DB migrations
2. Generates 500k synthetic transactions and loads them into Postgres
3. Runs the offline feature pipeline (writes `training_features.parquet`)
4. Trains XGBoost + Isolation Forest, registers model in MLflow
5. Builds the PSI drift baseline

First run takes ~5–10 minutes. Once `riskstream_init` exits 0, the API and dashboard are live.

| Service | URL |
|---------|-----|
| API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| MLflow | http://localhost:5001 |

**Score a transaction:**
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "123e4567-e89b-12d3-a456-426614174000",
    "card_id": "card_001",
    "merchant_id": "merchant_042",
    "amount": 4500.00,
    "card_credit_limit": 8000.00,
    "timestamp": "2024-03-15T14:30:00Z"
  }'
```

**Local development (without Docker):**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Start infrastructure
docker compose up -d postgres redis mlflow

# Run init sequence
.venv/bin/python scripts/init_system.py

# Start API
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Start dashboard (separate terminal)
.venv/bin/streamlit run dashboard/app.py
```

**Run tests:**
```bash
.venv/bin/pytest tests/ -v --tb=short
```

---

## Services

| Service | Port | Description |
|---------|------|-------------|
| `api` | 8000 | FastAPI inference server |
| `dashboard` | 8501 | Streamlit monitoring dashboard |
| `postgres` | 5432 | PostgreSQL — transactions, predictions, drift reports |
| `redis` | 6379 | Online feature store (rolling aggregates) |
| `mlflow` | 5001 | Model registry + experiment tracking |
| `init` | — | One-shot init container (exits 0 on success) |

---

## Project Structure

```
RiskStream/
├── api/
│   ├── main.py                  # FastAPI app, lifespan, APScheduler
│   ├── middleware/latency.py    # Rolling latency deque, Prometheus counters
│   ├── routers/
│   │   ├── predict.py           # POST /predict — hot inference path
│   │   └── admin.py             # Shadow, reload, drift, retrain endpoints
│   └── schemas/                 # Pydantic request/response models
├── config/settings.py           # All config via pydantic-settings
├── dashboard/app.py             # 5-page Streamlit dashboard
├── data/
│   ├── generator/               # Synthetic transaction generator
│   └── monitoring/              # baseline.json (PSI reference distribution)
├── db/
│   ├── migrations/              # SQL migration files 001–005
│   ├── models.py                # SQLAlchemy table definitions
│   └── session.py               # Engine factory
├── features/
│   ├── registry.py              # Authoritative feature name list
│   ├── offline/                 # Point-in-time correct Parquet pipeline
│   └── online/                  # Redis rolling aggregate pipeline
├── models/
│   ├── training/                # XGBoost + Isolation Forest training
│   └── serving/loader.py        # MLflow model loader, hot-reload
├── monitoring/
│   ├── alerts/handler.py        # Retraining trigger, retraining_log writes
│   ├── drift/
│   │   ├── psi.py               # PSI computation, drift classification
│   │   ├── baseline.py          # Baseline builder/loader
│   │   ├── detector.py          # Full drift detection run
│   │   └── simulate_drift.py    # Test utility: artificially shift distribution
│   └── scheduler/jobs.py        # APScheduler nightly job definition
├── scripts/init_system.py       # One-shot idempotent init sequence
├── tests/                       # pytest suite (~118 tests)
├── Dockerfile.api
├── Dockerfile.dashboard
├── Dockerfile.init
└── docker-compose.yml
```

---

## Design Decisions

**Why XGBoost and not a neural net?** XGBoost is the industry standard for tabular fraud detection. It handles missing values, is interpretable via feature importance, trains in seconds on 500k rows, and generalizes well without hyperparameter sensitivity. A neural net here would add complexity with no accuracy benefit on this feature set.

**Why Redis sorted sets for rolling aggregates?** Each card/merchant has a sorted set keyed by timestamp. Range queries (`ZRANGEBYSCORE`) return all events in a time window in O(log n + k). This supports arbitrary window sizes without schema changes and keeps the hot path at a single Redis pipeline call.

**Why PSI with quantile-based buckets?** Transaction amounts follow a heavy-tailed distribution. Fixed-width buckets would concentrate almost all mass in the first few bins and make PSI insensitive to tail drift — which is exactly where fraud distribution shifts happen. Quantile-based edges ensure each bucket has equal baseline mass.

**Why a prediction_log table instead of file-based logging?** The dashboard queries recent predictions live, the drift detector uses recent transactions to compute current distributions, and the retraining pipeline needs clean historical data. A database makes all of this trivially queryable without parsing log files or maintaining separate sinks.

**Why an init container instead of `docker compose run`?** The init sequence has ordering dependencies (Postgres healthy → migrations → data → training → baseline) that are hard to express cleanly as separate commands. An init container with `condition: service_completed_successfully` gives clean dependency ordering and a single-command startup.

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.11 |
| Inference server | FastAPI + Uvicorn |
| ML models | XGBoost, scikit-learn (Isolation Forest, Platt calibration) |
| Model registry | MLflow 3.12 |
| Database | PostgreSQL 16 |
| Online feature store | Redis 7 |
| Drift detection | PSI (Population Stability Index) |
| Scheduling | APScheduler 3.x (AsyncIOScheduler) |
| Dashboard | Streamlit + Plotly |
| Containerization | Docker Compose |
| Testing | pytest, fakeredis |
| Data generation | Faker, NumPy (calibrated fraud distributions) |
