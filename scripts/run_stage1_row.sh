#!/bin/bash
# Stage 1 driver for one data combination (both models), run from WSL:
#   bash scripts/run_stage1_row.sh bao [camb|fast]      (or bao,desy5 ...)
# The second argument picks the theory code for the MCMC chains and nested sampling (default camb);
# the best fits always use CAMB, DESI's own code.
# 4 MCMC chains per model and nested sampling (dynesty seeds 1 and 2, nautilus seed 1) per model, all in
# parallel with one thread each; then the best fits and the comparison with the published numbers.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
DATA="$1"
THEORY="${2:-camb}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG="$ROOT/logs/stage1_${DATA//,/_}"
mkdir -p "$LOG"
cd "$ROOT" || exit 1

for m in lcdm w0wa; do
  for n in 1 2 3 4; do
    "$PY" -I scripts/10_mcmc.py "$m" "$DATA" "$n" "$THEORY" > "$LOG/mcmc_${m}_$n.log" 2>&1 &
  done
  "$PY" -I scripts/12_evidence.py "$m" "$DATA" dynesty 1 "$THEORY" > "$LOG/evidence_${m}_dynesty1.log" 2>&1 &
  "$PY" -I scripts/12_evidence.py "$m" "$DATA" dynesty 2 "$THEORY" > "$LOG/evidence_${m}_dynesty2.log" 2>&1 &
  "$PY" -I scripts/12_evidence.py "$m" "$DATA" nautilus 1 "$THEORY" > "$LOG/evidence_${m}_nautilus1.log" 2>&1 &
done
wait
for m in lcdm w0wa; do
  "$PY" -I scripts/11_bestfit.py "$m" "$DATA" > "$LOG/bestfit_$m.log" 2>&1
done
"$PY" -I scripts/13_compare_row.py "$DATA" > "$LOG/compare.log" 2>&1
echo "row $DATA done" >> "$LOG/compare.log"
