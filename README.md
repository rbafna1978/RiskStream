# RiskStream

End-to-end real-time transaction fraud detection system.

## Phase 1 — Synthetic Data Generation + PostgreSQL Ingestion

### Prerequisites

- Docker + Docker Compose
- Python 3.11+

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Start Postgres and Redis
docker compose up -d

# Wait for Postgres to be healthy, then run ingestion
python -m ingestion.loader
```

### Verify

```sql
-- Connect: psql postgresql://riskstream:riskstream@localhost:5432/riskstream

SELECT COUNT(*)                          FROM transactions;          -- 500000
SELECT AVG(is_fraud::int)                FROM transactions;          -- ~0.00172
SELECT MIN(timestamp), MAX(timestamp)    FROM transactions;
SELECT COUNT(*) FROM (
  SELECT transaction_id, COUNT(*) FROM transactions GROUP BY 1 HAVING COUNT(*) > 1
) d;                                                                  -- 0 (no dupes)
```

### Run tests

```bash
pytest tests/ -v
```

Generator tests run without a database. Ingestion tests require the docker-compose stack to be up (`TEST_DATABASE_URL` env var can override the default connection).
