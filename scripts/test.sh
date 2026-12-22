#!/usr/bin/env bash
# Run the whole suite as independent parts in parallel. Each part gets its own
# Postgres database and Redis logical DB, so they cannot disturb each other.
set -uo pipefail
cd "$(dirname "$0")/.." || exit
PYTEST=${PYTEST:-.venv/bin/pytest}
PG=${TEST_PG:-postgresql://riskstream:riskstream@localhost:5432}
RD=${TEST_REDIS:-redis://localhost:6379}
parts=(
  "tests/test_offline_features.py tests/test_ingestion.py"
  "tests/test_generator.py tests/test_training.py"
)
# Anything not named above lands in the last part, so new files always run.
rest=$(printf '%s\n' tests/test_*.py | grep -vxF "$(tr ' ' '\n' <<<"${parts[*]}")" | tr '\n' ' ')
parts+=("$rest")
logs=$(mktemp -d); pids=()
for i in "${!parts[@]}"; do
  TEST_DATABASE_URL="$PG/riskstream_test_$i" TEST_REDIS_URL="$RD/$((13 + i))" \
    $PYTEST -q -rsfE -p no:cacheprovider ${parts[$i]} "$@" >"$logs/$i" 2>&1 & pids+=($!)
done
rc=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || rc=1
  echo "== ${parts[$i]}"; tail -n "${TAIL:-4}" "$logs/$i"
  # In CI every service is up, so a skip means the check silently did not happen.
  if [ -n "${CI:-}" ] && grep -q "[0-9] skipped" "$logs/$i"; then echo "FAIL: skipped tests"; rc=1; fi
done
exit $rc
