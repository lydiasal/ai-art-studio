#!/usr/bin/env bash
# Check for R-25: run_all.sh refuses to retrain once the project is frozen.
# Runs a COPY of run_all.sh in a temporary folder (no .venv there, so nothing can train).
set -u
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/student/checkpoints" && cp run_all.sh "$tmp/" && echo '{}' > "$tmp/student/checkpoints/style_policy.json"
fail=0
for s in "" all part1 part2 part3; do
  out=$(bash "$tmp/run_all.sh" $s 2>&1); code=$?
  if [[ $code -eq 1 && "$out" == *"overwrites the frozen files"* ]]; then echo "PASS  '${s:-<none>}' refused"; else echo "FAIL  '${s:-<none>}' was not refused (exit $code)"; fail=1; fi
done
for s in report tests; do
  out=$(bash "$tmp/run_all.sh" $s 2>&1)
  if [[ "$out" != *"overwrites the frozen files"* ]]; then echo "PASS  '$s' passes the guard"; else echo "FAIL  '$s' was refused"; fail=1; fi
done
out=$(ALLOW_RETRAIN=1 bash "$tmp/run_all.sh" part1 2>&1)
if [[ "$out" != *"overwrites the frozen files"* ]]; then echo "PASS  ALLOW_RETRAIN=1 passes the guard"; else echo "FAIL  ALLOW_RETRAIN=1 was refused"; fail=1; fi
exit $fail
