#!/usr/bin/env bash
# Milestone 4 follow-ups after the primary gene model, most informative
# first (run from src_m4/):
#   biology: rescue gradients incl. the MECP2 long-gene test (N1, R3),
#   rescue-resistant genes and similarity (N2, N3), cell composition (N4);
#   amendment 2: technical GC/length drift and the corrected H1/H2 (R1-R4);
#   then interactions, strata, the sensitivity analyses, partial dependence
#   and the feature-level tests.
#
#   bash run_v10_m4_core2.sh <workers>
set -u
PY="/c/Users/kasiv/AppData/Local/Python/bin/python.exe"
W=${1:-6}
TAB=../data/processed/v10_lik/real
META=../results/tables/v10_lik_experiments.csv
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
run() {
  local name=$1; shift
  log "start $name"
  "$PY" -W ignore -B "$@" > "../logs/v10_m4_$name.log" 2>&1 \
    && log "done $name" || log "FAILED $name"
}

run gradients run_rescue_gradients.py "$TAB" "$META"
run gradients_all run_rescue_gradients.py "$TAB" "$META" all
run rescue_genes run_rescue_genes.py genes "$TAB" "$META"
run rescue_enrich run_rescue_genes.py enrich
run rescue_similarity run_rescue_genes.py similarity "$TAB" "$META"
run composition run_composition.py estimate
run composition_mediation run_composition.py mediation
run gc_tables run_gc_robustness.py tables "$W"
run gc_drift run_gc_robustness.py drift
run gc_model run_gc_robustness.py model "$W" 100
run followup_interactions run_gene_model_followup.py interactions primary "$TAB" "$META"
run followup_strata run_gene_model_followup.py strata primary "$TAB" "$META" 0 "$W"
run sensitivity run_gene_model_sens.py "$TAB" "$META" all 100 "$W"
run sensitivity_composition run_gene_model_sens.py "$TAB" "$META" composition 100 "$W"
run followup_pd run_gene_model_followup.py pd primary "$TAB" "$META" 200 "$W"
run followup_features run_gene_model_followup.py features primary "$TAB" "$META" 150 "$W"
log "core2 done"
