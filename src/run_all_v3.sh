#!/bin/bash
# Reproduce every result, figure, table and quoted number of the manuscript
#   "Machine learning from experiments with known outcomes for reading
#    transcriptomic rescue in autism and related neurodevelopmental conditions"
# (Molecular Autism; the "manuscript" step builds the earlier NAR Genomics and
# Bioinformatics version) from public downloads. Run from src/. Steps marked (network) fetch from GEO
# or Europe PMC and cache what they download; later steps are offline.
#
#   PY=/path/to/python bash run_all_v3.sh
set -euo pipefail
PY="${PY:-python}"
cd "$(dirname "$0")"
L=../logs
mkdir -p "$L"

step() { echo "[$(date +%T)] $1"; }

step "validation suites";            "$PY" -B test_ebayes.py; "$PY" -B test_theory.py
                                     "$PY" -B test_sham2.py;  "$PY" -B test_deconv.py

# 1. datasets (network)
step "general corpus (network)";     "$PY" -B build_corpus.py 1400       > $L/corpus.log 2>&1
step "NDD corpus (network)";         "$PY" -B build_ndd_corpus.py        > $L/ndd_corpus.log 2>&1
step "NDD curation";                 "$PY" -B ndd_curation.py            > $L/ndd_curation.log 2>&1
# the mouse treatment experiments: raw files listed in ndd_datasets.py are
# fetched into data/raw by find_ndd_datasets.py / screen_ndd_designs.py

# 2. null experiments, deconvolution, prediction, call rates
step "corpus analysis, general";     "$PY" -W ignore -B run_corpus.py 12 general > $L/corpus_run3.log 2>&1
step "corpus analysis, NDD";         "$PY" -W ignore -B run_corpus.py 12 ndd     > $L/ndd_corpus_run.log 2>&1
step "exchangeability check";        "$PY" -W ignore -B run_exchangeability.py   > $L/exchangeability.log 2>&1
step "separation at p<0.05";         "$PY" -W ignore -B run_p05_auc.py           > $L/auc_p05.log 2>&1
step "transfer across data sizes";   "$PY" -W ignore -B run_transfer.py          > $L/transfer.log 2>&1
step "design curves";                "$PY" -W ignore -B run_design_curve.py general > $L/design_curve.log 2>&1
                                     "$PY" -W ignore -B run_design_curve.py ndd     > $L/design_curve_ndd.log 2>&1

# 3. calibration and pooled estimates on known truth
step "calibrated position";          "$PY" -W ignore -B run_position_validation.py 6 > $L/position_validation.log 2>&1
step "graded rescue, simulated";     "$PY" -W ignore -B run_partial_rescue.py 8 > $L/partial_rescue.log 2>&1
step "pooled slope, general";        "$PY" -W ignore -B run_pooled_validation.py corpus > $L/pooled_corpus.log 2>&1
step "pooled slope, NDD";            "$PY" -W ignore -B run_pooled_validation.py ndd    > $L/pooled_ndd.log 2>&1

# 4. treatment experiments and replication
step "autism-model series (network)"; "$PY" -B find_asd_treatments.py > $L/asd_treatment_find.log 2>&1
                                     "$PY" -B fetch_asd_treatments.py > $L/asd_treatment_fetch.log 2>&1
step "cohort resolution";            "$PY" -W ignore -B run_cohort_predict.py > $L/cohort_predict.log 2>&1
step "cohort shares";                "$PY" -W ignore -B run_cohort_calls.py   > $L/cohort_calls.log 2>&1
step "cohort pooled slope";          "$PY" -W ignore -B run_cohort_pooled.py  > $L/cohort_pooled.log 2>&1
step "replication, SMA";             "$PY" -W ignore -B run_replication.py    > $L/replication.log 2>&1
step "replication, autism models";   "$PY" -W ignore -B run_replication_asd.py > $L/replication_asd.log 2>&1

step "real-data controls";           "$PY" -W ignore -B run_real_controls.py  > $L/real_controls.log 2>&1
step "published studies re-read";    "$PY" -W ignore -B run_table1_rereads.py > $L/table1_rereads.log 2>&1
step "refractory lists";             "$PY" -W ignore -B run_refractory_tests.py > $L/refractory_tests.log 2>&1
step "selection rules";              "$PY" -W ignore -B run_selection_rules.py > $L/selection_rules.log 2>&1
step "mouse brain, metric check";    "$PY" -W ignore -B run_mouse_nulls.py 4  > $L/mouse_nulls.log 2>&1
step "trained models";               "$PY" -W ignore -B run_ml_calls.py        > $L/ml_calls.log 2>&1
step "learned intervals";            "$PY" -W ignore -B run_ml_intervals.py    > $L/ml_intervals.log 2>&1
step "posterior";                    "$PY" -W ignore -B run_posterior.py       > $L/posterior.log 2>&1
step "count model, donor clustering"; "$PY" -W ignore -B run_stress.py         > $L/stress.log 2>&1
step "DESeq2 reanalysis";            "$PY" -W ignore -B run_deseq2.py human 8 3 > $L/deseq2_human.log 2>&1
                                     "$PY" -W ignore -B run_deseq2.py mouse 8 3 > $L/deseq2_mouse.log 2>&1
                                     "$PY" -W ignore -B run_deseq2.py cohort 8  > $L/deseq2_cohort.log 2>&1

# 4b. the within-group check, count models in R, thresholds and group sizes,
#     the empirical-Bayes reading, graded rescue in the SEQC titration
#     mixtures, the planning table and autism genes.
#     R (with DESeq2, edgeR, limma, ashr) is needed for count_check.R:
#     RSCRIPT=/path/to/Rscript
RSCRIPT="${RSCRIPT:-Rscript}"
step "gene annotation (network)";    "$PY" -B fetch_annotations.py > $L/fetch_annotations.log 2>&1
step "within-group check";           "$PY" -W ignore -B run_null_diagnosis.py 12 40 > $L/null_diagnosis.log 2>&1
step "count models, same splits";    "$PY" -W ignore -B export_count_splits.py 8 8 > $L/export_count_splits.log 2>&1
                                     for w in 0 1 2 3; do
                                       "$RSCRIPT" count_check.R ../data/processed/count_check ../results/tables/count_check_r_$w.tsv $w 4 > $L/count_check_r_$w.log 2>&1 &
                                     done; wait
                                     "$PY" -W ignore -B run_count_check.py 0 1 > $L/count_check_py_0.log 2>&1
step "treated-group variance";       "$PY" -W ignore -B run_variance_check.py 4 > $L/variance_check.log 2>&1
step "thresholds and group sizes";   "$PY" -W ignore -B run_thresholds.py 8 6 3 > $L/thresholds.log 2>&1
step "empirical-Bayes checks";       "$PY" -B test_ebrescue.py > $L/test_ebrescue.log 2>&1
                                     "$PY" -W ignore -B run_eb_validation.py 8 > $L/eb_validation.log 2>&1
                                     "$PY" -W ignore -B run_eb_readings.py > $L/eb_readings.log 2>&1
step "SEQC mixtures (network)";      "$PY" -B fetch_seqc.py > $L/fetch_seqc.log 2>&1
                                     "$PY" -W ignore -B run_seqc_mixtures.py 8 > $L/seqc_mixtures.log 2>&1
step "planning table";               "$PY" -W ignore -B run_design_table.py 4 > $L/design_table.log 2>&1
step "autism genes, large cohorts";  "$PY" -W ignore -B run_gene_sets.py > $L/gene_sets.log 2>&1
                                     "$PY" -W ignore -B run_asd_large.py > $L/asd_large.log 2>&1

# 4c. the machine-learning revision: the Bayes limit of a gene-level call,
#     learning curve and transfer, the deconvolution check in idiopathic
#     autism, the graded latent-variable model on labelled, simulated and
#     SEQC experiments and on every real treated group, and selective
#     reading (abstention rules fixed on the labelled experiments). The
#     graded model is also read by run_partial_rescue.py, run_eb_readings.py
#     and run_seqc_mixtures.py above, which must be rerun after ebrescue.py
#     changes.
step "Bayes limit";                  "$PY" -W ignore -B run_bayes_limit.py 8 > $L/bayes_limit.log 2>&1
step "learning curve, transfer";     "$PY" -W ignore -B run_ml_transfer.py > $L/ml_transfer.log 2>&1
step "deconvolution check";          "$PY" -W ignore -B run_shrinkage_check.py > $L/shrinkage_check.log 2>&1
step "graded model, labelled";       "$PY" -W ignore -B run_graded_validation.py 14 > $L/graded_validation.log 2>&1
step "selective reading";            "$PY" -W ignore -B run_selective.py > $L/selective.log 2>&1

# 5. literature (network)
step "survey (network)";             "$PY" -B survey_mine.py 7000 > $L/survey_mine.log 2>&1
                                     "$PY" -B survey_geo.py       > $L/survey_geo.log 2>&1
step "survey coding (network)";      "$PY" -B survey_code.py      > $L/survey_code.log 2>&1

# 6. numbers, figures, tables, manuscript
step "numbers";                      "$PY" -W ignore -B analyse_v3.py
step "figures";                      "$PY" -W ignore -B figures_v3.py
step "tables";                       "$PY" -B make_tables_v3.py > /dev/null
                                     "$PY" -W ignore -B make_supplementary_v3.py > /dev/null
step "manuscript";                   (cd ../paper/nargab && "$PY" -B assemble.py \
                                      && pdflatex -interaction=nonstopmode manuscript.tex >/dev/null \
                                      && pdflatex -interaction=nonstopmode manuscript.tex >/dev/null \
                                      && pdflatex -interaction=nonstopmode manuscript.tex >/dev/null \
                                      && pdflatex -interaction=nonstopmode supplementary.tex >/dev/null \
                                      && pdflatex -interaction=nonstopmode supplementary.tex >/dev/null)
# the tool comes before the Molecular Autism version, whose code bundle
# (Additional file 4) includes the package and the planning page
step "tool";                         "$PY" -B make_tool.py > /dev/null
                                     "$PY" -W ignore -B test_tool.py
                                     "$PY" -B make_planner.py > /dev/null
step "Molecular Autism version";     FIG_OUT=molecular_autism FIG_W=6.69 "$PY" -W ignore -B figures_ma.py
                                     FIG_OUT=molecular_autism FIG_W=6.69 "$PY" -W ignore -B figures_ml.py
                                     "$PY" -B make_tables_v3.py --ma > /dev/null
                                     "$PY" -B make_data_refs.py > /dev/null
                                     "$PY" -W ignore -B make_supplementary_v3.py --ma > /dev/null
                                     (cd ../paper/molecular_autism \
                                      && pdflatex -interaction=nonstopmode additional_file_1.tex >/dev/null \
                                      && pdflatex -interaction=nonstopmode additional_file_1.tex >/dev/null \
                                      && "$PY" -B assemble_ma.py && "$PY" -B make_code_bundle.py)
step "done"
