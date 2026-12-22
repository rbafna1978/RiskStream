#!/usr/bin/env bash
# Package the local database and model registry, so the server never has to train.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p deploy/seed
docker compose exec -T postgres pg_dump -U riskstream --clean --if-exists --no-owner \
  --exclude-table-data=prediction_log --exclude-table-data=shadow_predictions riskstream | gzip >deploy/seed/db.sql.gz
docker compose exec -T mlflow tar czf - -C /mlflow backend artifacts >deploy/seed/mlflow.tgz
ls -lh deploy/seed
