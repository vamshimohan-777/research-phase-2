#!/usr/bin/env bash
# Milestone 4, the validation analyses in order (run from src_m4/ once the
# fit rule is frozen; they do not depend on the gene model):
#   A7 fresh clone controls, A8 graded truth by thinning, N8 the mouse
#   labelled corpus, N5 resolvable-fraction robustness, N9 the mixology
#   titration, N6 the midpoint statistic, then the planted validation (5.1)
#
#   bash run_v10_m4_valid.sh <workers>
set -u
PY="/c/Users/kasiv/AppData/Local/Python/bin/python.exe"
W=${1:-4}
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
run() {
  local name=$1; shift
  log "start $name"
  "$PY" -W ignore -B "$@" > "../logs/v10_m4_$name.log" 2>&1 \
    && log "done $name" || log "FAILED $name"
}

run clone_controls run_clone_controls.py read "$W"
run clone_summary run_clone_controls.py summarise
run thinned run_thinned_validation.py "$W"
run mouse_validation run_mouse_validation.py "$W"
run mouse_calibration v10_corrections.py mouse
run mixology run_mixology.py "$W"
run midpoint run_midpoint.py
run resolvable_robustness run_resolvable_robustness.py "$W"
log "start planted validation"
bash run_v10_v1.sh "$W" "$W" > ../logs/v10_m4_v1.log 2>&1 && log "done v1" \
  || log "FAILED v1"
log "valid done"
