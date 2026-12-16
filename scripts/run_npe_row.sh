#!/bin/bash
# Stage 2b driver for one row: NPE configurations one after another on the GPU, then the summary table.
# Default: both models and both inputs; further arguments pick configurations, e.g. w0wa:score w0wa:full.
# Configurations run one at a time: four side by side overflowed the 4 GB card into shared memory on
# 2026-12-12.
#   bash scripts/run_npe_row.sh bao [model:input ...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
DATA="$1"
shift
CONFIGS=("$@")
[ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=(lcdm:score lcdm:full w0wa:score w0wa:full)
LOG="$ROOT/logs/stage2_npe_${DATA//,/_}"
mkdir -p "$LOG"
cd "$ROOT" || exit 1
note() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG/queue.log"; }

note "row $DATA start: ${CONFIGS[*]}"
for c in "${CONFIGS[@]}"; do
  m="${c%%:*}"
  inp="${c##*:}"
  "$PY" -I scripts/40_npe.py "$DATA" "$m" "$inp" > "$LOG/${m}_${inp}.log" 2>&1
  note "$m $inp exit $?: $(grep -E 'done in|Error|Traceback' "$LOG/${m}_${inp}.log" | tail -1)"
done
"$PY" -I scripts/41_npe_summary.py "$DATA" > "$LOG/summary.log" 2>&1
note "summary: $(tail -1 "$LOG/summary.log")"
note "row $DATA done"
