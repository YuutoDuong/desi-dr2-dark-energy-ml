#!/bin/bash
# Stage 2c: train evidence networks one after the other (one already fills the GPU). Waits for a training that is
# already running.
#   bash scripts/run_evidence_nets.sh <data,comma> <setting:seed> [<setting:seed> ...]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
DATA="$1"; shift
LOG="$ROOT/logs/stage2_evidence_${DATA//,/_}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$LOG"
cd "$ROOT" || exit 1
while pgrep -f "52_evidence_train.py" > /dev/null; do sleep 2; done
for job in "$@"; do
  s="${job%%:*}"; seed="${job##*:}"
  "$PY" -I scripts/52_evidence_train.py "$DATA" "$s" "$seed" > "$LOG/train_${s}_s${seed}.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] $s seed $seed exit $rc: $(tail -1 "$LOG/train_${s}_s${seed}.log")" | tee -a "$LOG/queue.log"
done
