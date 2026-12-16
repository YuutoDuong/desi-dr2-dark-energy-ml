#!/bin/bash
# Stage 2c: exact ln B of the simulated test sets for one row: nested sampling (resumes; waits for a run in
# progress), then the grid cross-check.
#   bash scripts/run_evidence_reference.sh <data,comma>
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
LOG="$ROOT/logs/stage2_evidence_${1//,/_}"
mkdir -p "$LOG"
cd "$ROOT" || exit 1
while pgrep -f "50_evidence_reference.py" > /dev/null; do sleep 2; done
nice -n 10 "$PY" -I scripts/50_evidence_reference.py "$1" sets >> "$LOG/reference_sets.log" 2>&1 || exit 1
nice -n 10 "$PY" -I scripts/50_evidence_reference.py "$1" grid > "$LOG/reference_grid.log" 2>&1
echo "grid exit $?"
tail -5 "$LOG/reference_grid.log"
