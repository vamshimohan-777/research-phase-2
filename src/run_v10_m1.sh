#!/bin/bash
# Version 10, milestone 1: every result that depends on the graded model's
# extra-variance profile, rerun on the refined grid (analysis plan v10,
# section 3.1c), in the order the plan requires: labelled experiments, then
# the fit rule frozen from them, and only then the real controls and
# treatment experiments. Run from a snapshot of src/ so that src/ can be
# edited while it runs:
#
#   rm -rf ../src_run && cp -r ../src ../src_run && bash ../src_run/run_v10_m1.sh
set -euo pipefail
PY="${PY:-C:/Users/kasiv/AppData/Local/Python/bin/python.exe}"
cd "$(dirname "$0")"
L=../logs
step() { echo "[$(date '+%F %T')] $1"; }

step "graded model checks";          "$PY" -B test_ebrescue.py > $L/v10_test_ebrescue.log 2>&1
step "graded model, labelled";       "$PY" -W ignore -B run_graded_validation.py 14 > $L/v10_graded_validation.log 2>&1
step "fit rule frozen";              "$PY" -W ignore -B freeze_fit_rule.py > $L/v10_freeze_fit_rule.log 2>&1
                                     grep -E '"threshold|frozen_at|n_exch' ../results/tables/v10_fit_rule.json
step "real readings";                "$PY" -W ignore -B run_eb_readings.py > $L/v10_eb_readings.log 2>&1
step "selective reading";            "$PY" -W ignore -B run_selective.py > $L/v10_selective.log 2>&1
step "SEQC mixtures";                "$PY" -W ignore -B run_seqc_mixtures.py 8 > $L/v10_seqc_mixtures.log 2>&1
step "graded rescue, simulated";     "$PY" -W ignore -B run_partial_rescue.py 8 > $L/v10_partial_rescue.log 2>&1
step "planning table";               "$PY" -W ignore -B run_design_table.py 4 > $L/v10_design_table.log 2>&1
step "selective reading, final";     "$PY" -W ignore -B run_selective.py > $L/v10_selective_final.log 2>&1
step "done"
