#!/usr/bin/env bash
# Milestone 4, the real-data analyses in order (run from src_m4/ after
# build_lik_tables.py):
#   A  version-9 corrections: estimators, FCR readings, restoration test
#   B  the primary gene model: H1 (B = 200) and H2 (200 per group)
#   C  follow-ups of the primary model, the rescue gradients (N1), the
#      rescue-resistant genes and similarity (N2, N3), cell composition (N4)
#      and the sensitivity analyses (B = 100 each)
#
#   bash run_v10_m4_core.sh <workers>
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

run estimators v10_corrections.py estimators
run fcr v10_corrections.py fcr
run restoration v10_corrections.py restoration
run primary run_gene_model.py "$TAB" "$META" primary 200 200 "$W"
run followup_features run_gene_model_followup.py features primary "$TAB" "$META" 200 "$W"
run followup_topotecan run_gene_model_followup.py topotecan primary "$TAB" "$META" 2000 "$W"
run followup_interactions run_gene_model_followup.py interactions primary "$TAB" "$META"
run followup_strata run_gene_model_followup.py strata primary "$TAB" "$META" 0 "$W"
run followup_pd run_gene_model_followup.py pd primary "$TAB" "$META" 200 "$W"
run gradients run_rescue_gradients.py "$TAB" "$META"
run gradients_all run_rescue_gradients.py "$TAB" "$META" all
run rescue_genes run_rescue_genes.py genes "$TAB" "$META"
run rescue_enrich run_rescue_genes.py enrich
run rescue_similarity run_rescue_genes.py similarity "$TAB" "$META"
run composition run_composition.py estimate
run composition_mediation run_composition.py mediation
run sensitivity run_gene_model_sens.py "$TAB" "$META" all 100 "$W"
run sensitivity_composition run_gene_model_sens.py "$TAB" "$META" composition 100 "$W"
log "core done"
