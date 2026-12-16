#!/bin/bash
# Stage 1: the five remaining rows, one after another. Run:
#   bash scripts/run_stage1_rest.sh
# The supernova rows are sampled with the fast background: on these data it gives the same log-posterior
# as CAMB to within 4e-6 at a quarter of the cost (21_fast_vs_camb_rows.py); their best fits still use
# CAMB. The compressed-CMB row needs r_d and theta_* across the whole prior, so it is sampled with CAMB.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
Q="$ROOT/logs/stage1_queue.log"
cd "$ROOT" || exit 1
note() { echo "$(date '+%F %T') $*" >> "$Q"; }

note "queue start"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "${PYTHON:-python}" -I scripts/21_fast_vs_camb_rows.py > logs/stage1b_fast_vs_camb_rows.log 2>&1
note "fast-vs-camb check exit $?"
for job in bao,pantheonplus:fast bao,union3:fast bao,desy5:fast bao,dovekie:fast bao,cmbprior:camb; do
  data="${job%%:*}"; theory="${job##*:}"
  note "row $data start (theory $theory)"
  bash scripts/run_stage1_row.sh "$data" "$theory"
  if grep -q "^- Delta chi2_MAP" "results/stage1/row_${data//,/_}.md" 2>/dev/null; then
    note "row $data end: $(grep -h '^- Delta chi2_MAP' "results/stage1/row_${data//,/_}.md")"
  else
    note "row $data end: NO ROW REPORT, see logs/stage1_${data//,/_}/"
  fi
done
note "all rows done"
