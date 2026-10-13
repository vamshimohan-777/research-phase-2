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
  neurodevelopmental datasets, but 0.57 in idiopathic autism. Reliable calls
  need genes passing FDR < 0.05, which no idiopathic autism dataset provides
  at typical sizes.
* Depending on the criterion, an untreated group would be credited with
  rescuing 16-75% of disease genes (the floor); in idiopathic autism almost as
  many as a completely effective treatment (the ceiling).
* Floors, ceilings and resolution are predictable from the healthy and
  disease groups alone (r = 0.94 for resolution on samples not used for the
  prediction).
* 33 treatment experiments in autism models (24 GEO series; 26 experiments in
  mice, 7 in human cells): in 22 of the 26 mouse experiments fewer than 1% of
  genes passed FDR < 0.05. Against their own floors, reported shares excluded
  no rescue in 10, fell short of complete rescue in 5, were compatible with
  anything from no to complete rescue in 15 and could not be placed in 3.
* Refractory gene lists overlapped beyond what effect size predicts only when
  the same treatment was repeated (MECP2-duplication antisense, p = 0.04;
  CDKL5 base editing in two batches of the same lines, p < 0.001), not between
  different treatments of the same model and tissue.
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
| Every quoted number | `analyse_v3.py` | `results/tables/v3_numbers.json` |
| Molecular Autism figures, tables, supplement | `figures_ma.py`, `make_tables_v3.py --ma`, `make_supplementary_v3.py --ma`, `make_data_refs.py` | `paper/molecular_autism/` |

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
