#!/usr/bin/env bash
# Runs on the server, from the repository root. Safe to re-run: secrets and data are
# only created once. Needs deploy/seed/ (made by deploy/export_seed.sh) the first time.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f .env ]; then
  umask 077
  cat >.env <<ENV
POSTGRES_PASSWORD=$(openssl rand -hex 24)
ADMIN_TOKEN=$(openssl rand -hex 24)
SITE_HOST=${SITE_HOST:?set SITE_HOST for the first start}
RATE_LIMIT_PER_MINUTE=60
ENV
fi

compose() { docker compose -f docker-compose.yml -f docker-compose.prod.yml "$@"; }

compose build --quiet init api dashboard
compose up -d --wait postgres redis
loaded=$(compose exec -T postgres psql -U riskstream -tAc "SELECT 1 FROM transactions LIMIT 1")
if [ "$loaded" != 1 ]; then
  echo "Loading database and model registry"
  # The database goes last and in one transaction: the check above reads it, so a
  # failed attempt is retried in full.
  compose run --rm --no-deps -T --entrypoint sh mlflow -c "tar xzf - -C /mlflow" <deploy/seed/mlflow.tgz
  gunzip -c deploy/seed/db.sql.gz | compose exec -T postgres psql -q -1 -v ON_ERROR_STOP=1 -U riskstream >/dev/null
fi
compose up -d
# Weekly: keep card history current. See scripts/refresh_demo.py.
if command -v crontab >/dev/null && [ "$(uname)" = Linux ]; then
  echo "0 4 * * 0 cd $PWD && docker compose -f docker-compose.yml -f docker-compose.prod.yml run --rm --no-deps init" | crontab -
fi
echo "Waiting for the API"
timeout 180 sh -c 'until curl -sf http://localhost/health; do sleep 3; done'
echo
