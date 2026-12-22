# RiskStream

Real-time card fraud scoring. A FastAPI service computes rolling features from Redis, scores each transaction with an Isolation Forest feeding a calibrated XGBoost model, and logs the result to PostgreSQL. MLflow versions the models, and a nightly job checks the input features for drift.

The transactions are synthetic. The generator is calibrated to published card-fraud statistics (0.17% fraud).

---

## Measured results

Every number here came from the command next to it. Raw load-test output is in [`loadtest/results/`](loadtest/results/).

### Latency

`POST /predict`, full Docker Compose stack, one API worker, on an Apple M5 (10 cores) running Docker Desktop. k6 sends requests at a fixed rate whether or not earlier ones have returned, so queueing shows up in the percentiles. It ran on the same machine as the server. Each rate ran for 8 seconds, three times. The table shows the median run, plus the p99 of all three.

| Requests/s | p50 ms | p95 ms | p99 ms | p99, all runs |
|---:|---:|---:|---:|---|
| 50 | 3.25 | 4.42 | 5.37 | 5.11 to 6.17 |
| 200 | 1.65 | 2.56 | 3.97 | 3.57 to 8.99 |
| 500 | 0.76 | 0.97 | 10.09 | 6.96 to 10.93 |
| **1,000** | 0.95 | 8.66 | **35.11** | 34.85 to 36.70 |
| 1,100 | 1.51 | 29.05 | 50.97 | 46.82 to 58.13 |
| 1,200 | 61.57 | 251.71 | 295.60 | 171.24 to 513.00 |

**1,000 requests/s is the highest rate where p99 stayed under 50 ms in every run.** No request failed at any rate in the table.

Before optimisation the limit was 225 requests/s:

| Requests/s | p50 ms before | p50 ms after | p99 ms before | p99 ms after |
|---:|---:|---:|---:|---:|
| 50 | 4.83 | 3.25 | 7.70 | 5.37 |
| 200 | 3.25 | 1.65 | 21.68 | 3.97 |
| 225 | 3.35 | 1.53 | 31.05 | 3.00 |
| 250 | 40.41 | 1.47 | 74.81 | 5.84 |

Three changes made the difference:

1. scikit-learn scores one row by looping over 100 trees in Python, which took 1.61 ms. [`fast_forest.py`](models/serving/fast_forest.py) walks all the trees together in NumPy arrays in 0.018 ms. Over 20,000 rows the scores differ from scikit-learn's by at most 3.9e-16 (`python -m loadtest.bench_forest`).
2. XGBoost was starting a thread pool to score a single row. Serving now uses one thread.
3. Every request submitted its own Postgres insert to a thread pool with no queue limit. Rows are now buffered (10,000 at most) and written in batches.

```bash
docker compose up -d --build
docker compose exec api python -m loadtest.make_payloads   # real rows from Postgres
loadtest/run.sh mine 50,200,500,1000,1100 8                # writes loadtest/results/mine.json
```

### Model

`python -m scripts.evaluate_model` trains on the committed feature file (500,000 rows, 859 fraud) and tests on 100,000 rows with 172 fraud cases.

| Evaluation | PR-AUC | 95% bootstrap interval | ROC-AUC |
|---|---:|---|---:|
| As shipped (model v21) | 0.9373 | 0.9020 to 0.9638 | 0.9995 |
| Held-out test set | 0.9287 | 0.8926 to 0.9560 | 0.9979 |
| Held-out, without the merchant fraud rate | 0.9271 | 0.8878 to 0.9578 | 0.9996 |

Quote 0.9287 if you want one number. The training script uses its test split to decide when to stop boosting, so 0.9373 is slightly optimistic. Guessing at random would score about 0.0017.

These figures are from an ARM Mac. The same training on an x86 GitHub runner gives a shipped PR-AUC of 0.9366. A fresh clone generates its own data ending today, so its model will also score a little differently.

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
│                             │            │   XGBoost (23 inputs)     │  │
│                             │            │   + Isolation Forest      │  │
│                             │            │   + Platt calibration     │  │
│                             │            │   PR-AUC = 0.9373 (v21)   │  │
│                             │            │   Registered in MLflow    │  │
│                             │            └──────────────────────────┘  │
│                             │                                           │
│  ┌──────────────┐           │            ┌──────────────────────────┐  │
│  │    Redis     │◀──────────┘            │   PSI Drift Detector     │  │
│  │  Rolling     │                        │   Nightly @ 02:00        │  │
│  │  Aggregates  │                        │   Auto-retrain on PSI    │  │
│  │  (8-day TTL) │                        │   ≥ 0.2                  │  │
│  └──────┬───────┘                        └──────────────────────────┘  │
│         │                                                               │
│         ▼                                                               │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                     FastAPI Inference Layer                       │  │
│  │                                                                   │  │
│  │  POST /predict          — score one transaction                  │  │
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

## How it works

**Point-in-time features.** The offline pipeline computes each rolling aggregate from transactions strictly before the one being scored. The online pipeline does the same from Redis sorted sets, and a test checks that both agree within 1e-6. One feature is an exception: `merchant_fraud_rate_historical` is computed once over the whole dataset, so it leaks some label information into evaluation. The table above shows the score without it.

**One feature list.** Names, order and formulas live in `features/feature_definitions.py`, which training and serving both import. There are 22 engineered features. The Isolation Forest score is the 23rd input.

**Isolation Forest as a feature.** The anomaly score goes into XGBoost as an input, so the model learns how much weight to give it.

**Rules on top of the model.** `api/routers/predict.py` raises the score for spending far above the card's average, 15 or more transactions in an hour, or an amount over the credit limit. It also caps the score for cards with little history. The PR-AUC figures measure the model alone, without these rules.

**Hot path.** Scoring reads Redis and memory. Merchant fraud rates are loaded at startup, and Postgres writes happen in the background. If Postgres is down, up to 10,000 rows wait in memory and later ones are dropped and counted.

**Model reload.** `POST /admin/reload` loads the newest registered version on a background thread, then swaps it in between requests.

**Shadow deployment.** A second version can score the same traffic. Its results go to `shadow_predictions`, and `/admin/shadow/status` reports how often the two agree.

**Drift detection.** PSI over all 23 inputs, using quantile buckets from the training data. A PSI of 0.2 or more on any feature starts a retrain. The retrain reads the existing feature file, so rebuild that first if you want the model to learn from newer transactions.

---

## Quick start

You need Docker with Compose.

```bash
git clone https://github.com/rbafna1978/RiskStream.git
cd RiskStream
docker compose up -d --build
```

The `init` container applies migrations, generates 500,000 transactions, loads the last 7 days into Redis, builds the feature file, trains and registers a model, and writes the drift baseline. The API and dashboard start when it finishes.

| Service | URL |
|---------|-----|
| API docs | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |
| MLflow | http://localhost:5001 |

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "123e4567-e89b-12d3-a456-426614174000",
    "card_id": "CARD_000001",
    "merchant_id": "MER_0042",
    "merchant_category": "grocery_pos",
    "amount": 4500.00,
    "card_credit_limit": 8000.00
  }'
```

**Tests**

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
docker compose up -d
scripts/test.sh
```

The suite runs in three parallel parts, each with its own Postgres database and Redis database, so it never touches the application's data. [CI](.github/workflows/ci.yml) runs it on every push and fails if any test is skipped. CI also starts the full stack from scratch and load-tests it at 50 requests/s (p99 was 3.36 ms on the [first run](https://github.com/rbafna1978/RiskStream/actions/runs/50932204422)).

**Deploying:** see [deploy/README.md](deploy/README.md).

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
│   ├── prediction_log.py        # Batched writer for prediction_log
│   ├── middleware/              # Latency counters, rate limit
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
│   ├── feature_definitions.py   # The one list of feature names, order and formulas
│   ├── offline/                 # Point-in-time correct Parquet pipeline
│   └── online/                  # Redis rolling aggregates, backfill from Postgres
├── models/
│   ├── training/                # XGBoost + Isolation Forest training
│   └── serving/                 # MLflow loader, flat-array isolation forest
├── monitoring/
│   ├── alerts/handler.py        # Retraining trigger, retraining_log writes
│   ├── drift/
│   │   ├── psi.py               # PSI computation, drift classification
│   │   ├── baseline.py          # Baseline builder/loader
│   │   ├── detector.py          # Full drift detection run
│   │   └── simulate_drift.py    # Test utility: artificially shift distribution
│   └── scheduler/jobs.py        # APScheduler nightly job definition
├── scripts/                     # init_system, evaluate_model, refresh_demo, test.sh
├── loadtest/                    # k6 script, runner, raw results
├── deploy/                      # Caddyfile, server start script, AWS up/down
├── tests/                       # pytest suite
├── Dockerfile.api
├── Dockerfile.dashboard
├── Dockerfile.init
├── docker-compose.prod.yml      # Overrides for the public server
└── docker-compose.yml
```

---

## Design Decisions

**Why XGBoost and not a neural net?** XGBoost is the industry standard for tabular fraud detection. It is interpretable through feature importance and trains quickly on 500k rows. I have not benchmarked a neural net against it.

**Why Redis sorted sets for rolling aggregates?** Each card/merchant has a sorted set keyed by timestamp. Range queries (`ZRANGEBYSCORE`) return all events in a time window in O(log n + k). This supports arbitrary window sizes without schema changes and keeps each read to one pipelined round trip.

**Why PSI with quantile-based buckets?** Transaction amounts follow a heavy-tailed distribution. Fixed-width buckets would concentrate almost all mass in the first few bins and make PSI insensitive to drift in the tail, where fraud shifts tend to show. Quantile-based edges ensure each bucket has equal baseline mass.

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
| Containerization | Docker Compose, Caddy (public deployment) |
| Testing | pytest, fakeredis, k6 |
| Data generation | Faker, NumPy (calibrated fraud distributions) |
