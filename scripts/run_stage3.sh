#!/bin/bash
# Stage 3 queue, after the final networks exist (scripts/76 ... train final). Run:
#   bash scripts/run_stage3.sh all            everything below, after the networks pass their test
#   bash scripts/run_stage3.sh fits|nested|best|check|report
# Every step appends one line per run to logs/stage3_queue.log.
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"
LOG=logs/stage3_queue.log
TAG=${TAG:-final}
SNS="none pantheonplus union3 desy5 dovekie"
ROWS=""                                   # "cmb sn" pairs; .none: without the lensing data
for c in desi ong; do ROWS="$ROWS $c:none $c.none:none"; for s in pantheonplus union3 desy5 dovekie; do ROWS="$ROWS $c:$s"; done; done
mkdir -p logs/stage3
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
run() {  # name, command...
  local name=$1; shift
  if "$@" > "logs/stage3/$name.log" 2>&1; then say "$name: exit 0"; else say "$name: exit $? FAILED"; fi
}
case "$1" in
fits)      # walkers + importance sampling, one after the other (the GPU does the work)
  say "fits start"
  for r in $ROWS; do for m in w0wa lcdm; do
    run "fit_${r%%:*}_${r##*:}_${m}_gpu" $PY scripts/77_stage3_fit.py gpu "$TAG" ${r%%:*} ${r##*:} $m 1
  done; done
  say "fits done";;
nested)    # nested sampling, three at a time (the processor does the work)
  say "nested start"
  export PY TAG LOG
  for r in $ROWS; do for m in w0wa lcdm; do echo "${r%%:*} ${r##*:} $m"; done; done |
    xargs -P ${JOBS:-3} -L 1 bash -c 'n="fit_$0_$1_$2_nested"; if OMP_NUM_THREADS=3 $PY scripts/77_stage3_fit.py nested $TAG $0 $1 $2 1 > logs/stage3/$n.log 2>&1; then r="exit 0"; else r="exit $? FAILED"; fi; echo "$(date "+%F %T") $n: $r" > logs/stage3/$n.status'
  cat logs/stage3/*_nested.status | sort | tee -a "$LOG"      # parallel appends to one file on this drive lose lines
  say "nested done";;
best)
  say "best fits start"
  for r in $ROWS; do run "best_${r%%:*}_${r##*:}" $PY scripts/78_stage3_bestfit.py "$TAG" ${r%%:*} ${r##*:}; done
  say "best fits done";;
check)
  say "CAMB check start"
  all=""; for s in $SNS; do all="$all $s:w0wa $s:lcdm"; done
  run check_desi $PY scripts/79_stage3_camb_check.py "$TAG" desi 1000 $all
  run check_desi.none $PY scripts/79_stage3_camb_check.py "$TAG" desi.none 1000 none:w0wa none:lcdm
  run check_ong $PY scripts/79_stage3_camb_check.py "$TAG" ong 300 $all
  run check_ong.none $PY scripts/79_stage3_camb_check.py "$TAG" ong.none 300 none:w0wa none:lcdm
  say "CAMB check done";;
report)
  run summary $PY scripts/80_stage3_summary.py "$TAG"
  run figures $PY scripts/81_stage3_figures.py "$TAG";;
all)
  say "queue start"
  T=results/stage3/emulator_${TAG}_test_train.json
  until [ -f "$T" ]; do sleep 10; done
  sleep 5
  if ! $PY - "$T" <<'EOF2'
import json, sys
d = json.load(open(sys.argv[1]))
a, b = d["per_multipole_99"], max(d["total_desi"]["inner_q99"], d["total_ong"]["inner_q99"])
print(f"networks: error per multipole at 99% of the test spectra {a:.4f} (limit 0.1); chi2 error at 99% of the reachable ones {b:.5f} (limit 0.1)")
sys.exit(0 if a <= 0.1 and b <= 0.1 else 1)
EOF2
  then say "the networks miss their limits: queue stopped"; exit 1; fi
  say "networks pass their limits"
  bash "$0" fits & F=$!
  JOBS=2 bash "$0" nested & N=$!
  wait $F $N
  bash "$0" best
  bash "$0" check
  bash "$0" report
  say "queue done";;
esac
