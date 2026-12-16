#!/bin/bash
# Stage 2b, the other five rows: score input, both models, one network each, four jobs
# at a time. Each job trains, evaluates and runs the exact-summary diagnostic; then one summary table per row.
#   bash scripts/run_npe_rows.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PY="${PYTHON:-python}"
export LOG="$ROOT/logs/stage2_npe_rows"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p "$LOG"
cd "$ROOT" || exit 1

note() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG/queue.log"; }
job() {
  local data="$1" m="$2"
  local tag="${data//,/_}_$m"
  if ! "$PY" -I scripts/43_npe_ensemble.py train "$data" "$m" score 1 > "$LOG/${tag}_train.log" 2>&1; then
    note "$tag TRAINING FAILED: $(tail -1 "$LOG/${tag}_train.log")"
    return 1
  fi
  note "$tag trained:$(grep -h 'member 1 done' "$LOG/${tag}_train.log" | tail -1 | cut -d']' -f2-)"
  "$PY" -I scripts/43_npe_ensemble.py eval "$data" "$m" score > "$LOG/${tag}_eval.log" 2>&1
  note "$tag eval exit $?:$(grep -E 'evaluation done|Error|Traceback' "$LOG/${tag}_eval.log" | tail -1 | cut -d']' -f2-)"
  "$PY" -I scripts/42_npe_score_exact.py "$data" "$m" score_a2 > "$LOG/${tag}_exact.log" 2>&1
  note "$tag exact-summary exit $?"
}
export -f note job

note "other rows: start"
printf '%s\n' "bao,cmbprior w0wa" "bao,cmbprior lcdm" "bao,pantheonplus w0wa" "bao,desy5 w0wa" \
  "bao,dovekie w0wa" "bao,union3 w0wa" "bao,pantheonplus lcdm" "bao,desy5 lcdm" "bao,dovekie lcdm" \
  "bao,union3 lcdm" | xargs -P 4 -L 1 bash -c 'job "$0" "$1"'
for d in bao,cmbprior bao,pantheonplus bao,union3 bao,desy5 bao,dovekie; do
  "$PY" -I scripts/41_npe_summary.py "$d" > "$LOG/summary_${d//,/_}.log" 2>&1
  note "summary $d: $(tail -1 "$LOG/summary_${d//,/_}.log")"
done
note "other rows: done"
