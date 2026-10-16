# Gene-level rescue in autism and related neurodevelopmental conditions

Code for *Machine learning from experiments with known outcomes for reading
transcriptomic rescue in autism and related neurodevelopmental conditions*
(Puppala, Kasi, Tanuku, Kota, Annabathula; research article prepared for
Molecular Autism).

Licensed under the [MIT License](LICENSE). Everything runs on one machine with
Python (numpy / scipy / pandas / scikit-learn / statsmodels / PyDESeq2 /
matplotlib / openpyxl; exact versions in `requirements-lock.txt`) and, for the
count-model checks only, R with DESeq2, edgeR, limma and ashr
(`src/r_versions.txt`). All inputs are public and downloaded by the scripts.

**Quick start:** `notebooks/quick_headlines.ipynb` (or
`python src/quick_headlines.py`) reproduces the headline numbers for the 26
neurodevelopmental datasets in a few minutes; `tool/planner.html` is a static
page that predicts what a planned experiment can resolve.

## The findings

Machine learning could read transcriptomic rescue experiments gene by gene,
but it needs labelled examples. We built them from real data: the healthy and
disease groups of 26 neurodevelopmental datasets (and 134 of other
conditions) are split into halves, and the treated group is drawn from the
held-out halves so that its outcome is known --- complete rescue, none, a
known share of genes (mosaic) or every gene a known part of the way
(graded). Power analysis, from the healthy and disease groups alone, explains
every result.

* **Trained classifiers reach a Bayes limit, and the rescue fraction is
  already at it.** Boosted trees, a neural network and logistic regression
  trained on about a million labelled genes (159 datasets, grouped
  cross-validation) score a median AUC of 0.80, 0.78 and 0.78 against 0.78
  for the rescue fraction. No rule can exceed Phi(|delta| sqrt(n/3)) for a
  gene of true effect delta at n units per group (`theory.bayes_auc`;
  checked to within 0.008 of the most powerful test in every effect class).
  More training data (5 to 120 datasets) and training on other conditions do
  not help.
* **Idiopathic autism is beyond reach at feasible sizes.** At three to six
  units per group 24-48% of genes are resolvable in genetic conditions and
  0.1-0.2% in idiopathic autism; half of the genes a study would select
  become resolvable at about 3 units (median genetic) against 32 (median
  idiopathic). Deconvolution recovers 96-99% of spiked large effects, so
  this is not shrinkage.
* **A latent-variable model estimates how much was rescued.** The graded
  model (`ebrescue.fit_graded`) has a mean absolute error of 0.22 against
  0.27 for a two-state model and 0.37 for the published shares' calibrated
  position (3,992 labelled experiments); it reads graded rescue correctly
  (0.27 and 0.71 at truth 0.25 and 0.75, where the two-state model reads
  0.04 and 0.93) and the SEQC titration mixtures (0.80 and 0.35 at 0.78 and
  0.35). Honest negatives: per-gene probabilities are overconfident near 0
  and 1, recalibration does not help, and refractory lists still fail when a
  held-out healthy half sits partway toward disease.
* **It knows when not to answer.** Abstaining below a band of 0.25 (power
  rule) or when the treated group's extra variance exceeds 5 (fit rule, the
  99th percentile in exchangeable labelled experiments) answers 68% of
  labelled experiments with 95.5% interval coverage; on real controls every
  coverage failure was abstained and all ten single-clone controls were set
  aside. A learned selector does no better than the band alone.
* **Treatment experiments.** 20 of 33 experiments in autism models are
  answered; six unconfounded ones from four series exclude no rescue, five
  of them restoring the causal gene (Dravet, Rett, MECP2 duplication).

## Where each result comes from

| Result | Script | Output |
|---|---|---|
| NDD and general datasets | `build_ndd_corpus.py`, `ndd_curation.py`, `build_corpus.py` | `results/tables/ndd_corpus_curation.csv` |
| Null experiments, separation, call rates, prediction | `run_corpus.py` (uses `sham2.py`, `calls.py`, `deconv.py`) | `corpus_results.csv`, `ndd_corpus_results.csv` |
| Within-group check (tests, sex, structure, inflation) | `run_null_diagnosis.py` (uses `nullcheck.py`) | `null_diagnosis*.csv` |
| Count models in R on the same splits | `export_count_splits.py`, `count_check.R`, `run_count_check.py` | `count_check_*.tsv` |
| Treated-group variance | `run_variance_check.py` | `variance_check.csv` |
| Thresholds (p, FDR, ashr lfsr) and group sizes 2-6 | `run_thresholds.py` | `thresholds_raw.csv` |
| Empirical-Bayes reading: checks, validation, readings | `ebrescue.py`, `test_ebrescue.py`, `run_eb_validation.py`, `run_eb_readings.py` | `eb_validation_raw.csv`, `eb_readings.csv` |
| Graded rescue of known extent (SEQC titration mixtures, GSE47774) | `fetch_seqc.py`, `run_seqc_mixtures.py` | `seqc_mixtures.csv`, `seqc_mixing.csv` |
| Planning table (refractory lists, effect sizes) | `run_design_table.py` | `design_table.csv` |
| Autism risk and constrained genes | `fetch_annotations.py`, `run_gene_sets.py` | `gene_sets*.csv*` |
| The largest idiopathic autism cohorts | `run_asd_large.py` | `asd_large.csv` |
| Separation among p<0.05 genes | `run_p05_auc.py` | `auc_p05.csv` |
| Prediction on independent samples, across data sizes | `run_independent_prediction.py`, `run_transfer.py` | `independent_prediction.csv`, `transfer.csv` |
| Design curves | `run_design_curve.py` | `design_curve*_raw.csv` |
| Calibration against known partial rescue | `run_position_validation.py`, `run_partial_rescue.py` | `position_validation_raw.csv`, `partial_rescue.csv` |
| Autism-model treatment series | `find_asd_treatments.py`, `fetch_asd_treatments.py`, `ndd_datasets.py` | `logs/asd_treatment_screen.*`, `asd_treatment_curation.csv` |
| Treatment experiments | `run_cohort_predict.py`, `run_cohort_calls.py`, `run_cohort_pooled.py` | `cohort_*.csv` |
| Replication of refractory lists | `run_replication.py` (SMA), `run_replication_asd.py` (autism models) | `replication.csv`, `replication_asd.csv` |
| Counts against counts per million | `run_normalisation_check.py` | `normalisation_check.csv` |
| Literature survey | `survey_mine.py`, `survey_geo.py`, `survey_code.py` | `v3_survey.csv`, `survey_coding.csv` |
| Controls with real treated groups | `run_real_controls.py` | `real_controls.csv`, `real_controls_auc.csv` |
| Published studies set against their floors | `run_table1_rereads.py` | `table1_rereads.csv`, `table1_nexmif*.csv` |
| Selection rules studies use | `run_selection_rules.py` | `selection_rules.csv` |
| Refractory lists: correction, power, false discovery | `run_refractory_tests.py` | `refractory_pairs.csv`, `refractory_fdp.csv` |
| Constructed experiments in mouse brain | `run_mouse_nulls.py` | `mouse_nulls.csv`, `p05_validation*.csv` |
| Trained models for the gene-level call | `run_ml_calls.py` | `ml_calls*.csv` |
| Learned and conformalised intervals; simulation posterior | `run_ml_intervals.py`, `run_posterior.py` | `ml_intervals*.csv`, `posterior_*.csv` |
| Bayes limit of a gene-level call; resolvable fraction | `theory.py`, `test_theory.py`, `run_bayes_limit.py`, `analyse_v3.resolvable` | `bayes_limit*.csv`, `v3_resolvable.csv` |
| Learning curve and transfer across conditions | `run_ml_transfer.py` | `ml_learning_curve.csv`, `ml_transfer.csv` |
| Deconvolution check in idiopathic autism | `run_shrinkage_check.py` | `shrinkage_check.csv` |
| Graded latent-variable model on labelled experiments | `ebrescue.fit_graded`, `test_ebrescue.py`, `run_graded_validation.py` | `graded_validation_raw.csv`, `graded_validation_calib.csv` |
| Selective reading (abstention rules, conformal intervals, risk-coverage) | `run_selective.py` | `selective_*.csv` |
| Count model and donor clustering | `run_stress.py` | `stress_*.csv` |
| The analysis repeated with PyDESeq2 | `run_deseq2.py` | `deseq2_*.csv` |
| Every quoted number | `analyse_v3.py` | `results/tables/v3_numbers.json` |
| Molecular Autism figures, tables, supplement | `figures_ml.py` (main figures), `figures_ma.py` (supplementary figures), `make_tables_v3.py --ma`, `make_supplementary_v3.py --ma`, `make_data_refs.py` | `paper/molecular_autism/` (Additional files 1-4) |
| Quick reproduction; planning page | `quick_headlines.py`, `notebooks/quick_headlines.ipynb`; `make_planner.py` | printed; `tool/planner.html` |

## The tool

`tool/` is an installable package, `rescuefloor`, built from the analysis
modules by `src/make_tool.py` so that it cannot drift from them;
`src/test_tool.py` checks that it reproduces the paper's floors.

```bash
pip install ./tool
rescuefloor counts.tsv --healthy WT1,WT2,WT3 --disease KO1,KO2,KO3
```

It reports, from the healthy and disease groups alone, the floor and ceiling
of each criterion, the separation attainable at that design, whether the band
is wide enough to read a share against at all, and the group size a target
separation would need. Given `--treated`, it also places the reported share
between its floor and ceiling. See `tool/README.md`.

## Reproducing

```bash
cd src
PY=/path/to/python RSCRIPT=/path/to/Rscript bash run_all_v3.sh
```

The script runs the validation suites, then every step above in order, then
builds the manuscript (`paper/molecular_autism/assemble_ma.py` checks the
journal's limits and that every citation and cross-reference resolves). Steps
that download from GEO, NCBI Gene, SFARI Gene, gnomAD or Europe PMC cache what
they fetch under `data/`.

## Notes on particular series

* GSE290979 (SMA organoids) disagrees with itself about which samples were
  treated; only its healthy and disease lines are used.
* GSE180630, GSE324679, GSE271893 and other screened series were excluded for
  the reasons listed in `results/tables/asd_treatment_curation.csv`.
* In GSE271821 (BTBR, astragaloside IV) the untreated BTBR group has five- to
  tenfold fewer mitochondrial transcripts than every other group, so its
  apparent rescue cannot be separated from processing differences.
* GSE260963's GEO record lists three contributors surname-first; the dataset
  reference corrects this (`make_data_refs.py`).
