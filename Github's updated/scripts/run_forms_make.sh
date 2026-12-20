#!/bin/bash
# Stage 4: the CAMB spectra of all new forms, one form after the other (about an hour). Run:
#   bash "Github's updated/scripts/run_forms_make.sh"
set -u
cd "$(dirname "$0")/../.." || exit 1
PY="${PYTHON:-python} -I"
S="Github's updated/scripts"
mkdir -p logs/stage4
for job in "cpl 500 60" "ba 800 100" "exp 800 100" "log 800 100" "jbp 800 100" "thawalg 800 100" "emergent 800 100"; do
  k=${job%% *}
  if [ -f "data/sims/stage4_$k.npz" ]; then echo "$(date +%T) $k: done before"; continue; fi
  if $PY "$S"/92_forms_emulator.py make $job > "logs/stage4/make_$k.log" 2>&1; then echo "$(date +%T) $k: exit 0"; else echo "$(date +%T) $k: exit $? FAILED"; fi
done
echo "$(date +%T) all spectra made"
