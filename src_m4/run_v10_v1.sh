#!/usr/bin/env bash
# Validation of the gene-level model on planted structure (analysis plan v10,
# section 5.1; the design and its deviations: prereg/deviations.md, entry 13).
# Builds every planted corpus, then fits the model to each:
#   - the full corpus (8 splits), B = 50; per-group nulls (B2 = 20) for the
#     null and genomic span at beta = 0.2;
#   - four matched-size replicates from disjoint pairs of splits (B = 20) for
#     the null and genomic span at beta = 0.1 and 0.2.
#
#   bash run_v10_v1.sh <build workers> <model workers>   (from src_run/)
set -u
PY="/c/Users/kasiv/AppData/Local/Python/bin/python.exe"
BW=${1:-6}
MW=${2:-6}
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# tag kind feature beta rho0 m
SETTINGS=(
  "v1_null_r0 graded log_span 0.0 0.6 3"
  "v1_span_b01 graded log_span 0.1 0.6 3"
  "v1_span_b02 graded log_span 0.2 0.6 3"
  "v1_span_b03 graded log_span 0.3 0.6 3"
  "v1_astro_b02 graded spec_astro 0.2 0.6 3"
  "v1_sfari_b02 graded sfari_score 0.2 0.6 3"
  "v1_span_b02_r03 graded log_span 0.2 0.3 3"
  "v1_mosaic_null mosaic log_span 0.0 0.6 3"
  "v1_mosaic_span_b02 mosaic log_span 0.2 0.6 3"
  "v1_m4_span_b02 graded log_span 0.2 0.6 4"
)
GROUP_NULL=(v1_null_r0 v1_span_b02)
MATCHED=(v1_null_r0 v1_span_b01 v1_span_b02)
PLANTED=../data/processed/v10_lik/planted

for s in "${SETTINGS[@]}"; do
  set -- $s
  if [ -f "$PLANTED/$1/meta.csv" ]; then
    log "build $1: exists"
    continue
  fi
  log "build $1"
  "$PY" -W ignore -B build_planted.py "$1" "$2" "$3" "$4" "$5" "$6" 1 "$BW" \
    > "../logs/v10_planted_build_$1.log" 2>&1 || log "build $1 FAILED"
done

for s in "${SETTINGS[@]}"; do
  set -- $s
  B2=0
  for g in "${GROUP_NULL[@]}"; do [ "$g" = "$1" ] && B2=20; done
  if [ -f "../results/tables/v10_planted_$1.csv" ]; then
    log "model $1: exists"
  else
    log "model $1 (all splits, B = 50, B2 = $B2)"
    "$PY" -W ignore -B run_planted_model.py "$1" 50 "$MW" all "$B2" \
      > "../logs/v10_planted_model_$1.log" 2>&1 || log "model $1 FAILED"
  fi
done

for t in "${MATCHED[@]}"; do
  for pr in 0,1 2,3 4,5 6,7; do
    f="../results/tables/v10_planted_${t}_s${pr/,/-}.csv"
    if [ -f "$f" ]; then
      log "model $t splits $pr: exists"
      continue
    fi
    log "model $t splits $pr (B = 20)"
    "$PY" -W ignore -B run_planted_model.py "$t" 20 "$MW" "$pr" \
      > "../logs/v10_planted_model_${t}_s${pr/,/-}.log" 2>&1 \
      || log "model $t $pr FAILED"
  done
done
log "V1 done"
