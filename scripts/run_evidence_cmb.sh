#!/bin/bash
# Stage 2c for the CMB-prior row: the exact integral first, then nested sampling on the CPU
# next to the networks on the GPU, then evaluation, diagnostics and table. Finished steps are skipped on a new start.
#   bash scripts/run_evidence_cmb.sh
# Progress: logs/stage2_evidence_bao_cmbprior/queue.log, one log per step next to it.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT" || exit 1
D=bao,cmbprior; T=bao_cmbprior
if [ -n "${EV_SMOKE:-}" ]; then L=tmp/evidence_smoke/logs; E=tmp/evidence_smoke/$T; S=tmp/evidence_smoke/sims
else L=logs/stage2_evidence_$T; E=results/stage2/evidence/$T; S=data/sims; fi
mkdir -p "$L"
rm -f "$L/failed" "$L/nested_finished"

note() { echo "[$(date +%H:%M:%S)] $*" >> "$L/queue.log"; }

# run <name> <product or -> <nice> <script> <args...>: one step, skipped if its product exists
run() {
  local name="$1" product="$2" level="$3" rc; shift 3
  if [ "$product" != "-" ] && [ -e "$product" ]; then note "$name: already there"; return 0; fi
  nice -n "$level" "$PY" -I "$@" > "$L/$name.log" 2>&1
  rc=$?
  note "$name exit $rc: $(tail -1 "$L/$name.log" | cut -c1-260)"
  [ $rc -eq 0 ] || touch "$L/failed"
  return $rc
}

note "start"
run reference_grid "$E/grid.json" 0 scripts/50_evidence_reference.py $D grid || exit 1
run sims "$S/evidence_$T.npz" 0 scripts/51_evidence_sims.py $D || exit 1
(
  run reference_sets - 10 scripts/50_evidence_reference.py $D sets && run reference_check - 10 scripts/50_evidence_reference.py $D check
  touch "$L/nested_finished"
) &
for job in linear:0 relative:0 A:1 A:2 A:3 A:4; do
  s="${job%%:*}"; seed="${job##*:}"
  run "train_${s}_s$seed" "$E/nets/${s}_s$seed.json" 0 scripts/52_evidence_train.py $D "$s" "$seed" || break
done
until [ -e "$L/nested_finished" ]; do sleep 3; done
if [ ! -e "$L/failed" ]; then
  run eval - 0 scripts/53_evidence_eval.py $D A &&
    run savage_dickey - 0 scripts/54_evidence_savage_dickey.py $D score
  run edges - 0 scripts/59_evidence_prior_edges.py $D
  run summary - 0 scripts/55_evidence_summary.py $D
fi
note "queue finished"
