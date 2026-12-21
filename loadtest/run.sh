#!/usr/bin/env bash
# Usage: loadtest/run.sh NAME RATES [STEP_SECONDS] [URL]
# Runs k6 in a container on the Compose network and saves loadtest/results/NAME.json.
set -euo pipefail
cd "$(dirname "$0")"
docker run --rm -u "$(id -u)" --network "${NETWORK:-riskstream_default}" -v "$PWD:/lt" -w /lt \
  -e OUT="results/$1.json" -e RATES="$2" -e STEP="${3:-20}" -e URL="${4:-http://api:8000}" \
  -e MAX_P99="${MAX_P99:-}" grafana/k6:1.4.2 run --quiet predict.js
