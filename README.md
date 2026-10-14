# Gene-level rescue in autism and related neurodevelopmental conditions

Code for *Transcriptomic rescue experiments in autism and related
neurodevelopmental conditions rarely identify which genes resist
treatment: a known-truth reanalysis of public datasets* (Puppala, Kasi,
Tanuku, Kota, Annabathula; research article prepared for Molecular Autism).

Licensed under the [MIT License](LICENSE). Everything runs on one machine with
Python and numpy / scipy / pandas / matplotlib / openpyxl. No R, no GPU, no
compiled dependency. All inputs are public and downloaded by the scripts.

## The findings

Rescue experiments sequence healthy, untreated and treated tissue and report
which disease genes a treatment returned toward normal. We built rescue
experiments whose answer is known, from real data: the treated group is drawn
from held-out healthy samples (complete rescue) or held-out untreated disease
samples (no rescue), with the same reference groups.

* Among the disease genes studies classify (p < 0.05), gene-level calls
  separate complete from absent rescue with a median AUC of 0.72 in 26
  neurodevelopmental datasets, but 0.57 in idiopathic autism. Against a
  pre-specified threshold of 0.80, calls are reliable in 8 of 26 datasets and
  16 of 33 treatment experiments, and in no idiopathic autism dataset.
* Depending on the criterion, an untreated group would be credited with
  rescuing 16-75% of disease genes (the floor); in idiopathic autism almost as
  many as a completely effective treatment (the ceiling).
* Floors, ceilings and resolution are predictable from the healthy and
  disease groups alone (r = 0.94 for resolution on samples not used for the
  prediction).
* The criterion and the design together account for 60% (95% CI 52-77%) of
  the variation in the shares the 33 treatment experiments report, before
  anything about the treatment is known.
* 40 control experiments with real, separately handled treated groups of
  known status: the reading finds complete rescue in 15 of 18 informative
  controls, and reports rescue that is not there only where the treated group
  is a separate clone. Gene by gene, separation falls about 0.3 of AUC short
  of what the design predicts whenever the treated group comes from a
  separate cohort, batch or clone.
* 33 treatment experiments in autism models (24 GEO series; 26 in mice, 7 in
  human cells): in 22 of the 26 mouse experiments fewer than 1% of genes
  passed FDR < 0.05. Against their own floors at 95% intervals, reported
  shares excluded no rescue in 9 experiments, fell short of complete rescue in
  5, were compatible with anything in 9, and carried too little information to
  place in 10. Five of the 9 are confounded by processing or single clonal
  lines; 4 from 2 series survive both.
* Of five published studies whose criteria the paper uses as examples, three
  deposited enough data to be placed against their own floors, and all three
  were compatible with no rescue.
* Trained models do not call rescue better than the published statistic. On
  1.2M labelled genes from 193 datasets, scored by grouped cross-validation,
  a gradient-boosted ensemble raised the median AUC from 0.775 to 0.782 and a
  neural network lowered it to 0.759; with labels shuffled the same pipeline
  scores 0.501. The limit is the design, not the estimator.
* Two attempts to improve the empirical intervals failed, informatively: a
  conformalised quantile model was valid but a quarter wider, and a
  simulation-based posterior covered the truth in 29% of validation
  experiments (73% after adding the measured prediction error), because the
  effect distribution is estimated from the same few units.
* Stress tests: a negative-binomial count model moves the two most-used
  floors by <0.02; donor clustering (ICC 0 to 0.8) raises the
  no-longer-significant floor from 48% to 53%, lowers separation from 0.81 to
  0.64, and nearly triples the FDR gene count.
* Refractory gene lists overlapped beyond what effect size predicts only when
  the same treatment was repeated, and after correcting across the six pairs
  only CDKL5 base editing in two batches of the same lines survives
  (p < 0.001). Where a tenth of genes are truly refractory, four in five genes
  on such a list are in truth rescued at three units per group.
* Series that deposited only normalised values: converting raw counts to
  counts per million changed calibrated positions little (r = 0.97, median
  absolute difference 0.016 over 26 experiments).

## Where each result comes from

| Result | Script | Output |
|---|---|---|
| NDD and general datasets | `build_ndd_corpus.py`, `ndd_curation.py`, `build_corpus.py` | `results/tables/ndd_corpus_curation.csv` |
| Null experiments, separation, call rates, prediction | `run_corpus.py` (uses `sham2.py`, `calls.py`, `deconv.py`) | `corpus_results.csv`, `ndd_corpus_results.csv` |
| Within-group structure check | `run_exchangeability.py` | `exchangeability.csv` |
| Separation among p<0.05 genes | `run_p05_auc.py` | `auc_p05.csv` |
| Prediction on independent samples, across data sizes | `run_independent_prediction.py`, `run_transfer.py` | `independent_prediction.csv`, `transfer.csv` |
| Design curves | `run_design_curve.py` | `design_curve*_raw.csv` |
| Calibration against known partial rescue | `run_position_validation.py`, `run_partial_rescue.py` | `position_validation_raw.csv`, `partial_rescue.csv` |
| Autism-model treatment series | `find_asd_treatments.py`, `fetch_asd_treatments.py`, `ndd_datasets.py` | `logs/asd_treatment_screen.*`, `asd_treatment_curation.csv` |
| Treatment experiments | `run_cohort_predict.py`, `run_cohort_calls.py`, `run_cohort_pooled.py` | `cohort_*.csv` |
| Replication of refractory lists | `run_replication.py` (SMA), `run_replication_asd.py` (autism models) | `replication.csv`, `replication_asd.csv` |
| Counts against counts per million | `run_normalisation_check.py` | `normalisation_check.csv` |
| Literature survey | `survey_mine.py`, `survey_geo.py` | `v3_survey.csv`, `survey_precision_check.csv` |
| Controls with real treated groups | `run_real_controls.py` | `real_controls.csv`, `real_controls_auc.csv` |
| Published studies re-read against their floors | `run_table1_rereads.py` | `table1_rereads.csv`, `table1_nexmif*.csv` |
| Selection rules studies use | `run_selection_rules.py` | `selection_rules.csv` |
| Coding of every surveyed paper | `survey_code.py` | `survey_coding.csv` |
| Refractory lists: correction, power, false discovery | `run_refractory_tests.py` | `refractory_pairs.csv`, `refractory_fdp.csv` |
| Constructed experiments in mouse brain; validation of the headline metric | `run_mouse_nulls.py` | `mouse_nulls.csv`, `p05_validation*.csv` |
| Trained models for the gene-level call | `run_ml_calls.py` | `ml_calls*.csv` |
| Learned and conformalised intervals | `run_ml_intervals.py` | `ml_intervals*.csv` |
| Simulation-based posterior | `run_posterior.py` | `posterior_*.csv` |
| Count model and donor clustering | `run_stress.py` | `stress_*.csv` |
| Every quoted number | `analyse_v3.py` | `results/tables/v3_numbers.json` |
| Molecular Autism figures, tables, supplement | `figures_ma.py`, `make_tables_v3.py --ma`, `make_supplementary_v3.py --ma`, `make_data_refs.py` | `paper/molecular_autism/` |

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
PY=/path/to/python bash run_all_v3.sh
```

The script runs the validation suites, then every step above in order, then
builds the manuscript (`paper/molecular_autism/assemble_ma.py` checks the
journal's limits and that every citation and cross-reference resolves). Steps
that download from GEO or Europe PMC cache what they fetch under `data/`.

## Notes on particular series

* GSE290979 (SMA organoids) disagrees with itself about which samples were
  treated; only its healthy and disease lines are used.
* GSE180630, GSE324679, GSE271893 and other screened series were excluded for
  the reasons listed in `results/tables/asd_treatment_curation.csv`.
* In GSE271821 (BTBR, astragaloside IV) the untreated BTBR group has five- to
  tenfold fewer mitochondrial transcripts than every other group, so its
  apparent rescue cannot be separated from processing differences.
