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
| 50 | 4.65 | 6.09 | 7.13 | 6.66 to 7.35 |
| 100 | 2.96 | 4.85 | 6.29 | 5.96 to 45.78 |
| 200 | 1.56 | 2.23 | 3.37 | 2.31 to 28.29 |
| 225 | 1.42 | 1.96 | 3.08 | 2.67 to 11.58 |
| 250 | 1.27 | 1.76 | 5.15 | 2.40 to 6.42 |
| 500 | 0.80 | 1.07 | 12.25 | 9.27 to 16.52 |
| **600** | 0.71 | 2.07 | **32.31** | 15.79 to 37.17 |
| 700 | 0.71 | 1.04 | 17.53 | 17.16 to 139.93 |
| 800 | 0.73 | 2.41 | 54.77 | 24.67 to 118.05 |
| 900 | 0.80 | 6.56 | 35.87 | 29.29 to 55.90 |
| 1,000 | 1.22 | 19.76 | 47.48 | 45.49 to 53.69 |
| 1,100 | 1.52 | 42.68 | 67.08 | 55.21 to 129.16 |
| 1,200 | 26.48 | 76.69 | 95.26 | 94.44 to 1010.64 |

**600 requests/s is the highest rate where that rate and every lower one kept p99 under 50 ms in all three runs.** Above that, some runs stay under and some spike. No request failed at any rate. Source: `loadtest/results/pit_low_*.json`, `pit_mid_*.json` and `pit_*.json`.

An earlier version of this page said 1,000. Those runs (`local_final_*.json`) were real but did not repeat. To check that the current model and merchant-rate code were not the cause, the old and new versions ran alternately on the same machine, three runs each (`compare_*.json`). Median p99, with the range:

| Requests/s | p99 ms, old code and v21 | p99 ms, new code and v24 |
|---:|---|---|
| 50 | 6.47 (6.44 to 6.59) | 6.32 (6.09 to 6.60) |
| 1,000 | 43.78 (34.82 to 266.30) | 47.94 (32.85 to 207.28) |
| 1,100 | 79.75 (68.01 to 116.97) | 50.58 (49.39 to 137.52) |

The spread between runs is larger than any difference between versions.

Before optimisation, 225 requests/s was the limit. This comparison comes from one earlier session with model v21 (`local_before_*.json` and `local_final_low_*.json`):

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

**Test PR-AUC: 0.9293** (model v24), on 100,000 transactions that training never read. Guessing at random would score about 0.0019.

Rows are split by time. The oldest 320,000 train the model. The next 80,000 decide when to stop boosting, fit the calibration and set the decision threshold. The newest 100,000 are only scored.

| Evaluation | PR-AUC | 95% bootstrap interval | ROC-AUC | Test fraud |
|---|---:|---|---:|---:|
| **Shipped (model v24)** | 0.9293 | 0.8972 to 0.9558 | 0.9997 | 191 |
| Without the merchant fraud rate | 0.9345 | 0.9036 to 0.9602 | 0.9997 | 191 |
| Random split, for comparison only | 0.9267 | 0.8924 to 0.9532 | 0.9996 | 163 |

At the threshold chosen on validation (0.84), test precision is 0.8624 and recall is 0.8534.

The merchant fraud rate does not help on this data. Leaving it out scores slightly higher, though the intervals overlap almost completely. There are 859 fraud cases across 500 merchants, so there is little history to learn from.

Reproduce with `python -m scripts.evaluate_model`, which reads the committed feature file and writes [`evaluation.json`](models/training/evaluation.json). These figures are from an ARM Mac. A fresh clone generates its own data ending today, so its model will score a little differently.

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
│                             │            │   PR-AUC = 0.9293 (v24)   │  │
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

**Point-in-time features.** The offline pipeline computes each rolling aggregate from transactions strictly before the one being scored. The online pipeline does the same from Redis sorted sets, and a test checks that both agree within 1e-6.

**Merchant fraud rate without leakage.** A fraud label is not known when the transaction happens. The data has no confirmation time, so a label counts only once it is 7 days old (`LABEL_DELAY_SECS`, an assumption). Both pipelines use the same class, [`merchant_history.py`](features/merchant_history.py). [`test_merchant_history.py`](tests/test_merchant_history.py) flips every label after day 20 and fails if any earlier feature changes. It also checks that the API's rate equals the training rate for every transaction.

**One feature list.** Names, order and formulas live in `features/feature_definitions.py`, which training and serving both import. There are 22 engineered features. The Isolation Forest score is the 23rd input.

**Isolation Forest as a feature.** The anomaly score goes into XGBoost as an input, so the model learns how much weight to give it.

**Rules on top of the model.** `api/routers/predict.py` raises the score for spending far above the card's average, 15 or more transactions in an hour, or an amount over the credit limit. It also caps the score for cards with little history. A charge in line with the card's own 7-day average is capped low, unless the card has made more than two transactions in the last hour. The PR-AUC figures measure the model alone, without these rules.

**Hot path.** Scoring reads Redis and memory. Merchant label history is loaded at startup and refreshed daily, and Postgres writes happen in the background. If Postgres is down, up to 10,000 rows wait in memory and later ones are dropped and counted.

**Model reload.** `POST /admin/reload` loads the newest registered version on a background thread, then swaps it in between requests.

**Shadow deployment.** A second version can score the same traffic. Its results go to `shadow_predictions`, and `/admin/shadow/status` reports how often the two agree.

**Drift detection.** PSI over all 23 inputs, using quantile buckets from the training data. Each run compares the last 24 hours with baseline rows from the same weekdays. Otherwise a single day never matches a baseline covering the whole week, and every night would start a retrain. A PSI of 0.2 or more on any feature starts a retrain. The retrain reads the existing feature file, so rebuild that first if you want the model to learn from newer transactions.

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
