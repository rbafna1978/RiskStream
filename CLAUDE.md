# RiskStream — Claude Code Project Rules

## What This Project Is
RiskStream is an end-to-end real-time transaction fraud detection system built as a
portfolio project demonstrating production ML engineering depth. It is NOT a notebook
or tutorial project — every component must be production-quality: typed, tested, and
structured like real engineering.

## Target Stack (Finalized — Do Not Deviate Without Flagging)
- **Language:** Python 3.11+
- **Database:** PostgreSQL (system of record for raw transactions)
- **Online feature store:** Redis (precomputed rolling aggregates)
- **Message queue:** TBD — will be decided in Phase 1 sync. Do not implement until specified.
- **Model training:** XGBoost + Isolation Forest, scikit-learn, MLflow
- **Serving:** FastAPI (target p99 inference < 50ms)
- **Monitoring:** PSI-based drift detection, Prometheus metrics
- **Containerization:** Docker Compose
- **Optional frontend:** Streamlit
- **OS:** macOS Apple Silicon (M5)

## Architecture Overview
1. Synthetic transaction stream (calibrated to real fraud distributions)
2. PostgreSQL ingestion (system of record)
3. Feature pipeline — offline (point-in-time correct, no label leakage) + online (Redis aggregates)
4. Model training — XGBoost + Isolation Forest ensemble, MLflow tracking, Platt calibration
5. FastAPI serving — inference endpoint, shadow deployment mode, hot model reload
6. Drift monitoring — nightly PSI job, automated retraining trigger, Prometheus metrics
7. Optional Streamlit dashboard

## Phase Completion Rule (MANDATORY)
After every phase completion, always end your response with this exact format:
✅ Phase [N] Complete: [one line — what was built]
📦 State: [one line — what is now running/persisted and ready for the next phase]

## General Rules
- Never scaffold code for future phases. Build only what the current phase specifies.
- Never add placeholder functions or TODO stubs unless explicitly asked.
- Every phase must have passing tests before it is considered complete.
- All config must go through `config/settings.py` via pydantic-settings. No hardcoded values.
- All database access uses SQLAlchemy. No raw psycopg2 calls directly in business logic.
- Batch operations always use SQLAlchemy core (not ORM) for performance.
- Docker Compose uses named volumes only. No anonymous volumes.
- Use `ON CONFLICT DO NOTHING` for all insert operations to ensure idempotency.
- Every module must have type hints. No untyped functions.
- Log progress for any operation processing more than 1000 records.

## Project Directory Structure (Locked)
RiskStream/
├── docker-compose.yml
├── .gitignore
├── CLAUDE.md
├── README.md
├── requirements.txt
├── config/
│   └── settings.py
├── data/
│   └── generator/
│       ├── __init__.py
│       ├── simulator.py
│       └── distributions.py
├── db/
│   ├── __init__.py
│   ├── models.py
│   ├── session.py
│   └── migrations/
│       └── init.sql
├── ingestion/
│   ├── __init__.py
│   └── loader.py
├── features/
│   ├── __init__.py
│   ├── offline/
│   └── online/
├── models/
│   ├── __init__.py
│   ├── training/
│   └── serving/
├── api/
│   ├── __init__.py
│   └── main.py
├── monitoring/
│   ├── __init__.py
│   └── drift/
└── tests/
    ├── __init__.py
    ├── test_generator.py
    └── test_ingestion.py

## What Has Been Built (Update This After Every Phase)
- **Phase 1 ✅** — Synthetic transaction generator (500k transactions, calibrated fraud
  distributions), PostgreSQL schema + ingestion loader, Docker Compose (Postgres + Redis),
  idempotent batch insertion, full test suite passing.
- **Phase 2 ✅** — Offline feature pipeline (point-in-time correct, 500k rows → Parquet in
  ~1s), online Redis pipeline (sorted-set rolling aggregates, pipelined commands, 8-day TTL),
  shared feature registry preventing training/serving skew, point-in-time merchant fraud rate (7-day label delay),
  feature parity verified (offline == online within 1e-6), latency benchmark passing (< 5ms).
- **Phase 3 ✅** — XGBoost + Isolation Forest trained, Platt calibrated,
  PR-AUC=0.9588 at the time (v1, 14 features). Current: v24, PR-AUC=0.9293 on the newest
  20% of rows (never read by training; time split, tuning on a separate validation split),
  22 engineered features + anomaly score,
  14/14 tests passing.
- **Phase 4 ✅** — FastAPI inference endpoint (POST /predict, p99 < 50ms target),
  shadow deployment (enable/disable/status via /admin, results in shadow_predictions table),
  latency middleware (rolling deque, /metrics Prometheus text), merchant label
  history in memory (zero Postgres reads on hot path), isolation forest logged to MLflow
  alongside calibrated model so serving can compute anomaly_score at inference time,
  33/33 tests passing.
- **Phase 5 ✅** — PSI drift detection engine (14 features, quantile bucketing, epsilon-safe),
  training distribution baseline builder (10k-sample JSON, anomaly_score included),
  nightly drift orchestrator (APScheduler 02:00, writes to drift_reports + drift_run_summary),
  automated retraining trigger (imports run_training(), updates retraining_log, calls
  /admin/reload for zero-downtime hot-swap), simulate_drift utility for testing,
  /admin/drift/run on-demand endpoint, /admin/reload hot-swap endpoint,
  116/118 tests passing (2 pre-existing offline integration test failures unrelated to Phase 5).
- **Phase 6 ✅** — One-command Docker startup (init container handles full setup: migrations,
  500k transaction ingest, offline pipeline, model training, MLflow registration, PSI baseline),
  prediction_log table (async fire-and-forget logging on every /predict call), 5-page Streamlit
  dashboard (System Overview, Live Scoring, Model Performance, Drift Monitor, Retraining History),
  /admin/retrain manual trigger endpoint, Dockerfile.init + Dockerfile.dashboard,
  complete README rewrite. 
- **Production readiness (Dec 2026)** — tests isolated from the app database (`scripts/test.sh`),
  k6 load test (`loadtest/`), hot path optimised (p99 < 50ms in every run up to 600 rps on an M5, was 225),
  Redis backfill at init, rate limit + admin token, GitHub Actions CI, AWS scripts (`deploy/`).
  Numbers and how to reproduce them are in README.md.

## Known Decisions + Reasons (Do Not Revisit These)
- Synthetic data calibrated to Kaggle CC fraud statistics — not piped directly to avoid
  Kaggle notebook perception
- XGBoost chosen over neural nets — interpretable, industry standard for tabular fraud detection
- Isolation Forest output feeds as a feature INTO XGBoost, not as a separate system
- Platt scaling applied post-training so scores are calibrated probabilities, not raw rankings
- Shadow deployment: two model versions score every request, logged separately, no impact
  on primary response
- PSI threshold for retraining trigger: > 0.2 on any input feature distribution

## What Claude Code Should Never Do
- Do not use anonymous Docker volumes
- Do not hardcode database URLs, ports, or credentials anywhere outside .env / settings.py
- Do not build beyond the current phase spec
- Do not use jupyter notebooks — this is a Python project with proper module structure
- Do not use pandas for anything in the serving path — latency sensitive
- Do not skip tests — every phase requires pytest passing before completion