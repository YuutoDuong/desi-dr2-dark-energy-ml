#!/bin/bash
# Stage 2b attempt 2 driver: for each input, the 4 ensemble members train side by side on
# the GPU, then the ensemble is evaluated; finally the exact-summary diagnostic and the summary table.
#   bash scripts/run_npe_a2.sh bao w0wa
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
DATA="$1"
MODEL="$2"
LOG="$ROOT/logs/stage2_npe_${DATA//,/_}"
mkdir -p "$LOG"
cd "$ROOT" || exit 1
note() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG/queue.log"; }

note "attempt 2, $MODEL: start"
for inp in score full; do
  for k in 1 2 3 4; do
    "$PY" -I scripts/43_npe_ensemble.py train "$DATA" "$MODEL" "$inp" "$k" > "$LOG/a2_${MODEL}_${inp}_member$k.log" 2>&1 &
  done
  wait
  note "a2 $MODEL $inp: $(grep -l 'member .* done in' "$LOG"/a2_"${MODEL}"_"${inp}"_member*.log | wc -l) of 4 members trained"
  "$PY" -I scripts/43_npe_ensemble.py eval "$DATA" "$MODEL" "$inp" > "$LOG/a2_${MODEL}_${inp}_eval.log" 2>&1
  note "a2 $MODEL $inp eval exit $?: $(grep -E 'evaluation done|Error|Traceback' "$LOG/a2_${MODEL}_${inp}_eval.log" | tail -1)"
done
"$PY" -I scripts/42_npe_score_exact.py "$DATA" "$MODEL" score_a2 > "$LOG/a2_${MODEL}_score_exact.log" 2>&1
note "a2 exact-summary diagnostic exit $?"
"$PY" -I scripts/41_npe_summary.py "$DATA" > "$LOG/summary.log" 2>&1
note "summary: $(tail -1 "$LOG/summary.log")"
note "attempt 2, $MODEL: done"
