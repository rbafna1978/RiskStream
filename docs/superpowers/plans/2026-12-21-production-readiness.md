# RiskStream Production Readiness Implementation Plan

> **For agentic workers:** execute inline with superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Every claim in the README can be clicked or re-run, on a public deployment that is safe to leave up.

**Spec:** the task brief (docs match code, measured latency, CI, AWS free-tier deploy, teardown, rate limit).

## Global Constraints
- Python 3.11, SQLAlchemy only, settings through `config/settings.py`, type hints everywhere, named volumes only.
- Never invent or round up a number. Every README number names the command that reproduces it.
- No AWS resource is created before the user approves the cost. No secrets in git.
- Tests never touch the `riskstream` database.

## Review Focus
- `/admin/*` on a public host without a token: must be refused.
- Many clients behind one proxy, or a spoofed `X-Forwarded-For`: limit must key on the real peer.
- Redis or Postgres slow/down while scoring: prediction logging must not grow without bound.
- Fresh Redis after init: cards must have history, not look brand new.
- Optimised scoring must return the same scores as the sklearn path.

## Tasks
- [ ] 1. **Test isolation** (`tests/conftest.py`, `db/session.py`): dedicated `*_test` database, `get_engine(url)` honours its argument, offline tests ingest their own rows. Expect 0 failures.
- [ ] 2. **Pin dependencies** (`requirements.txt`) to the versions the model was trained with.
- [ ] 3. **Metric reproduction** (`scripts/evaluate_model.py`): prints shipped-split PR-AUC and an untouched-test PR-AUC from the committed Parquet.
- [ ] 4. **Redis backfill** (`features/online/backfill.py`, called from `scripts/init_system.py`): last 7 days from Postgres.
- [ ] 5. **Load test** (`loadtest/locustfile.py`, `loadtest/run_sweep.py`): open-model fixed request rates, realistic payloads from Postgres; save raw results to `loadtest/results/`. Record the BEFORE numbers.
- [ ] 6. **Hot path**: profile, fix what the profile shows, assert score parity, record AFTER numbers.
- [ ] 7. **Public hardening**: per-IP rate limit on `/predict`, token on `/admin/*`, internal ports not published.
- [ ] 8. **CI** (`.github/workflows/ci.yml`): full suite against Postgres + Redis + MLflow, plus load smoke.
- [ ] 9. **AWS** (`deploy/aws/up.sh`, `down.sh`): one tagged EC2 instance running Compose. Ask before running `up.sh`.
- [ ] 10. **Docs**: README, CLAUDE.md, dashboard copy.
