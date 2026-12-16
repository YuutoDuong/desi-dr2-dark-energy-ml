#!/bin/bash
# Stage 2d for several rows, one after the other. Each row stops by itself if a check of the
# fitter fails. Finished rows are skipped when the driver is started again.
#   bash scripts/run_wilks.sh bao bao,pantheonplus bao,union3 bao,desy5 bao,dovekie bao,cmbprior
# Progress: logs/stage2_wilks/queue.log, one log per row next to it.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT" || exit 1
L=logs/stage2_wilks
mkdir -p "$L"
for d in "$@"; do
  t="${d//,/_}"
  if grep -q "done in" "$L/$t.log" 2>/dev/null; then echo "[$(date +%H:%M:%S)] $t: already there" >> "$L/queue.log"; continue; fi
  "$PY" -I scripts/60_wilks_run.py "$d" > "$L/$t.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] $t exit $rc: $(tail -1 "$L/$t.log" | cut -c1-200)" >> "$L/queue.log"
done
echo "[$(date +%H:%M:%S)] queue finished" >> "$L/queue.log"
