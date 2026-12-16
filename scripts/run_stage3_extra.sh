#!/bin/bash
# Stage 3, diagnostics after the main fits: which part of the CMB data makes ln B differ between DESI's set and Ong et al.'s?
# "a.b" is CamSpec of data set a with the lensing data of data set b. Networks only. Run:
#   bash scripts/run_stage3_extra.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python} -I"
TAG=${TAG:-final}
for c in desi.ong ong.desi; do for m in w0wa lcdm; do
  n="fit_${c}_none_${m}_gpu"
  if $PY scripts/77_stage3_fit.py gpu "$TAG" $c none $m 1 > "logs/stage3/$n.log" 2>&1; then r="exit 0"; else r="exit $? FAILED"; fi
  echo "$(date '+%F %T') $n: $r" | tee -a logs/stage3_extra.log
done; done
