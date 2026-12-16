#!/bin/bash
# Stage 2c for several rows: a CPU queue (simulations, grid, nested sampling) and a GPU
# queue (four networks, evaluation, Savage-Dickey diagnostic, table) work through the rows side by side.
#   bash scripts/run_evidence_rows.sh bao,union3 bao,pantheonplus bao,desy5 bao,dovekie
# Progress: logs/stage2_evidence_rows/queue.log. Finished steps are skipped when the driver is started again.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT" || exit 1
Q="$ROOT/logs/stage2_evidence_rows"
mkdir -p "$Q"
ROWS=("$@")

note() { echo "[$(date +%H:%M:%S)] $*" >> "$Q/$QUEUE.log"; }

# run <log> <product or -> <nice> <script> <args...>: one step, skipped if its product exists
run() {
  local log="$1" product="$2" level="$3" rc; shift 3
  if [ "$product" != "-" ] && [ -e "$product" ]; then note "$(basename "$(dirname "$log")") $(basename "$log" .log): already there"; return 0; fi
  nice -n "$level" "$PY" -I "$@" > "$log" 2>&1
  rc=$?
  note "$(basename "$(dirname "$log")") $(basename "$log" .log) exit $rc: $(tail -1 "$log" | cut -c1-230)"
  return $rc
}

cpu_queue() {
  QUEUE=cpu
  for d in "${ROWS[@]}"; do
    t="${d//,/_}"; L="logs/stage2_evidence_$t"; E="results/stage2/evidence/$t"
    run "$L/sims.log" "data/sims/evidence_$t.npz" 10 scripts/51_evidence_sims.py "$d" || { touch "$L/failed"; continue; }
    run "$L/reference_grid.log" "$E/grid.json" 10 scripts/50_evidence_reference.py "$d" grid &&
      run "$L/reference_sets.log" "-" 10 scripts/50_evidence_reference.py "$d" sets &&
      run "$L/reference_check.log" "-" 10 scripts/50_evidence_reference.py "$d" check || touch "$L/failed"
    touch "$L/reference_finished"
  done
  note "CPU queue finished"
}

gpu_queue() {
  QUEUE=gpu
  for d in "${ROWS[@]}"; do
    t="${d//,/_}"; L="logs/stage2_evidence_$t"; E="results/stage2/evidence/$t"
    until [ -e "data/sims/evidence_$t.npz" ] || [ -e "$L/failed" ]; do sleep 5; done
    [ -e "data/sims/evidence_$t.npz" ] || { note "$t skipped: no simulations"; continue; }
    for s in 1 2 3 4; do
      run "$L/train_A_s$s.log" "$E/nets/A_s$s.json" 0 scripts/52_evidence_train.py "$d" A "$s"
    done
    until [ -e "$L/reference_finished" ]; do sleep 5; done
    run "$L/eval.log" "-" 0 scripts/53_evidence_eval.py "$d" A || continue
    run "$L/savage_dickey.log" "-" 0 scripts/54_evidence_savage_dickey.py "$d" score
    run "$L/summary.log" "-" 0 scripts/55_evidence_summary.py "$d"
  done
  note "GPU queue finished"
}

for d in "${ROWS[@]}"; do
  mkdir -p "logs/stage2_evidence_${d//,/_}"
  rm -f "logs/stage2_evidence_${d//,/_}/failed" "logs/stage2_evidence_${d//,/_}/reference_finished"
done
cpu_queue &
gpu_queue &
wait
cat "$Q/cpu.log" "$Q/gpu.log" | sort > "$Q/queue.log"
echo "all rows finished"
