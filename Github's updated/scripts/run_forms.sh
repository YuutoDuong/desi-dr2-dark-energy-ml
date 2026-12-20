#!/bin/bash
# Stage 4 queue, after the CAMB spectra exist (scripts/run_forms_make.sh). Run:
#   bash "Github's updated/scripts/run_forms.sh" all          networks, fits with the check against CAMB beside them, best fits, nested
#                                                             sampling, diagnostics, summary and figures; finished parts are skipped
#   bash "Github's updated/scripts/run_forms.sh" train|fits|best|nested|without|report
# Every step appends one line to logs/stage4/queue.log.
set -u
cd "$(dirname "$0")/../.." || exit 1
PY="${PYTHON:-python} -I"
S="Github's updated/scripts"
L=logs/stage4
TAG=forms
ROWS="union3 pantheonplus desy5 dovekie none nolens"
FORMS="cpl mirage thawcal wcdm ba exp log jbp jbpwide thawalg emergent"      # forms with the same physics follow each other
mkdir -p $L
say() { echo "$(date '+%F %T') $*" | tee -a $L/queue.log; }
run() { local name=$1; shift; if "$@" > "$L/$name.log" 2>&1; then say "$name: exit 0"; else say "$name: exit $? FAILED"; fi; }
jobs_list() { for r in $ROWS; do for f in $FORMS; do echo "$r:$f"; done; done; }
case "$1" in
train)
  [ -f results/stage4/emulator_$TAG.pt ] || run train $PY "$S"/92_forms_emulator.py train $TAG
  run test $PY "$S"/92_forms_emulator.py test $TAG;;
fits)      # walkers and importance sampling, two processes share the GPU; the check against CAMB follows on the processor; then the
           # best fits
  say "fits start"
  A=""
  for part in "union3 desy5 none" "pantheonplus dovekie nolens"; do      # a third process would not fit into the memory
    ( ROWS=$part; run "fits_${part%% *}" $PY "$S"/93_forms_fit.py many $TAG $(jobs_list) ) & A="$A $!"
  done
  ( run camb_check $PY "$S"/95_forms_camb_check.py watch 200 $(jobs_list) ) & B=$!
  wait $A
  say "fits done"
  bash "$0" best
  wait $B
  say "CAMB check done";;
best)
  for r in $ROWS; do run "best_$r" $PY "$S"/94_forms_bestfit.py $TAG $r $FORMS; done;;
nested)    # every form on the Union3 row, three at a time
  say "nested start"
  export PY TAG L S
  echo $FORMS | tr ' ' '\n' | grep -v -x -e jbpwide | xargs -P 3 -I{} bash -c '[ -f results/stage4/fits/{}_union3_1.json ] && exit 0
    if OMP_NUM_THREADS=3 $PY "$S"/93_forms_fit.py nested $TAG {} union3 1 > $L/nested_{}.log 2>&1; then r="exit 0"; else r="exit $? FAILED"; fi
    echo "$(date "+%F %T") nested_{}: $r" > $L/nested_{}.status'
  cat $L/nested_*.status 2>/dev/null | sort | tee -a $L/queue.log      # parallel appends to one file on this drive lose lines
  say "nested done";;
without)   # networks trained without one form, tested on it
  for f in ba exp log jbp thawalg emergent; do
    [ -f results/stage4/emulator_without_${f}_test.json ] && continue
    run "train_without_$f" $PY "$S"/92_forms_emulator.py train "without_$f" without $f
    run "test_without_$f" $PY "$S"/92_forms_emulator.py test "without_$f" $f
  done;;
report)
  run summary $PY "$S"/96_forms_summary.py $TAG
  run figures $PY "$S"/97_forms_figures.py;;
all)
  say "queue start"
  bash "$0" train
  if ! $PY - results/stage4/emulator_${TAG}_test.json <<'EOF2'
import json, sys
d, bad = json.load(open(sys.argv[1])), []
for k, t in d.items():
    if t["per_multipole_99"] > 0.1 or t["total"]["reachable_q99"] > 0.1:
        bad.append(k)
print("networks miss their limits for: " + ", ".join(bad) if bad else "networks pass their limits for every form")
sys.exit(1 if bad else 0)
EOF2
  then say "the networks miss their limits: queue stopped"; exit 1; fi
  say "networks pass their limits"
  bash "$0" fits
  bash "$0" nested
  bash "$0" without
  bash "$0" report
  say "queue done";;
esac
