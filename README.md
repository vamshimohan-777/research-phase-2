# Gene-level rescue in autism and related neurodevelopmental conditions

Code for *How many genes can a transcriptomic rescue experiment resolve?
Experiments with known outcomes in autism and related neurodevelopmental
conditions* (Puppala, Kasi, Tanuku, Kota, Annabathula; research article
prepared for Molecular Autism).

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

Rescue experiments sequence healthy, untreated and treated tissue and report
which disease genes a treatment returned toward normal. We built rescue
experiments whose answer is known, from real data: the treated group is drawn
from held-out healthy samples (complete rescue) or held-out untreated disease
samples (no rescue), with the same reference groups, so every gene is
labelled.

* **The construction holds.** Two halves of one group, compared with the test
  a study would use, give a gene at FDR < 0.05 in 10.7% of comparisons in the
  26 neurodevelopmental datasets; chance-sized hits (1-9 genes) are 2.7%, and
  the excess comes from 10 datasets with paired samples (line, batch,
  individual), none of idiopathic autism. Median inflation factor 0.98. Every
  result holds without the structured datasets. On the same splits in R,
  DESeq2 reports such genes in 51% of human and 84% of mouse comparisons,
  edgeR's quasi-likelihood test in 14% and 26%, voom in 9% and 30%,
  limma-trend in 11% and 30%.
* **Selection threshold and group size.** At FDR < 0.05 calls are almost
  perfect (AUC 0.98) but only 5 of 26 datasets give 30 genes; at p < 0.05
  (the most permissive rule in use) nearly all do, with median AUC 0.72,
  reliable (>= 0.80) in 8, none idiopathic. More units help genetic models
  (0.64 at two units, 0.79 at four, within the same datasets) but not
  idiopathic autism (0.45-0.61 up to six).
* **Why.** At three units per group, genes with true effects >= 1.75 residual
  SD are classified almost perfectly (AUC 0.99), genes selected by chance not
  at all (0.52); a weak signature fills the list with the latter. In
  idiopathic autism at most 0.15% of genes have an effect of one SD; the two
  largest open cohorts give no FDR gene at 2-9 units per group, and their
  p < 0.05 genes rarely replicate (2-10%) and are not enriched for the
  PsychENCODE autism genes. SFARI and constrained genes are no harder to
  resolve than other genes of the same expression.
* **Better statistics do not help.** Classifiers trained on about a million
  labelled genes (159 datasets, grouped cross-validation) gain a median of
  0.002-0.006 AUC; the likelihood ratio, the best any per-gene statistic can
  do, matches the rescue fraction to within 0.005.
* **Calibrated estimation helps, within limits.** An empirical-Bayes reading
  (`ebrescue.py`) estimates the share of genes rescued from all genes and
  gives refractory lists with a controlled error rate. In 2,720 experiments
  built from real data with a known fraction rescued, each gene either
  rescued or not, it errs less than the calibrated position (mean absolute
  error 0.24 against 0.37), but its validated 95% intervals are no narrower
  (median width 1.52 against 1.43). Where every gene is partly rescued (SEQC
  titration mixtures, true mean 0.78 and 0.35) it reports which state genes
  are nearer, not how far they moved (0.99 and 0.07), while the position
  tracks the truth (0.82 and 0.50). In simulation, a study-style refractory list at three units per group is
  79% genes that were in truth rescued when a tenth are refractory; the
  empirical-Bayes list holds this at 6-8% but is short or empty. Pooled over
  real-data experiments in which most genes were rescued, its lists are as
  often wrong as the study's (45% against 42%), and it misreads controls whose
  treated group is another clone or batch, which its estimate of extra
  treated-group variance flags (8-20 times the variance of the group mean,
  against at most 5 in the other 29 of 39 real controls).
* **Treatment experiments.** 33 experiments in autism models (24 GEO series)
  read against their own floors and ceilings and by the empirical-Bayes
  share; gene restoration in Dravet and Rett mice gives the clearest
  positive readings. Refractory lists overlap beyond effect size only when the
  same treatment is repeated.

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
| Count model and donor clustering | `run_stress.py` | `stress_*.csv` |
| The analysis repeated with PyDESeq2 | `run_deseq2.py` | `deseq2_*.csv` |
| Every quoted number | `analyse_v3.py` | `results/tables/v3_numbers.json` |
| Molecular Autism figures, tables, supplement | `figures_ma.py`, `make_tables_v3.py --ma`, `make_supplementary_v3.py --ma`, `make_data_refs.py` | `paper/molecular_autism/` (Additional files 1-4) |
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
