# Pre-registered analysis plan, version 10

**Study:** what transcriptomic rescue experiments in models of autism and related
neurodevelopmental disorders (NDDs) can show, and which genes resist treatment.
Public data only; no new samples.

**Registered:** 21 October 2026, by timestamped commit to
https://github.com/vamshimohan-777/research-phase-2. This happened before any of
the analyses below were run.

**Authors:** S. Puppala, K. V. Mohan, T. V. V. S. S. Tejesh, P. Kota,
A. Y. Dhanvanth. Drafted with an AI coding assistant (Claude, Anthropic); the
authors are responsible for its content.

Deviations from this plan will be logged, with date and reason, in
`prereg/deviations.md` and reported in the paper.

---

## 0. What had been seen before registration

**Seen.** All results of manuscript version 9 (commit 37c5d74):
- the labelled-experiment corpus of 26 NDD and 134 other human RNA-seq datasets;
- trained per-gene classifiers and the closed-form Bayes limit;
- the graded latent-variable model and its validation on 4,352 labelled experiments;
- the abstention rules (power rule: band < 0.25; fit rule: extra treated-group
  variance above the 99th percentile in exchangeable labelled experiments);
- readings of 39 real controls, the SEQC mixtures and 33 treatment experiments.

An internal review on 21 October 2026 also looked at:
- the GEO sample titles of 11 of the 26 NDD datasets (to judge the unit of
  replication);
- the error of the clipped calibrated position and of a constant 0.5 on the
  labelled experiments;
- paired tests of the version-9 classifiers against the rescue fraction;
- per-dataset AUCs below 0.5;
- the sample covariates of GSE102741;
- a Fisher test of the "causal-gene restoration" contrast in the version-9
  readings (5/8 vs 1/7, p = 0.12).

**Not yet done.**
- No gene-property feature table has been assembled.
- No model of gene-level rescue on gene properties has been fitted.
- No SHAP value has been computed.
- The expanded GEO screen has not been run.
- No large-cohort summary statistics have been downloaded.
- No unit-level or covariate-adjusted re-estimate has been computed.
- No FCR-adjusted interval has been computed.
- No fresh clone control has been built.

---

## 1. Questions and hypotheses

| ID | Question | Status |
|---|---|---|
| H1 | External gene properties predict, out of sample, how much of a gene's disease-associated expression change a treatment reverses in NDD treatment experiments, beyond each experiment's overall rescue and beyond noise-related gene features. | **Primary confirmatory** |
| H2 | Which groups of gene properties carry that prediction (architecture, constraint, autism genetics, regulatory targets, synaptic function, cell type), and in which direction. | Secondary; feature-level results exploratory unless they meet §5.3 |
| H3 | The difference in gene-level resolvability between genetic and idiopathic autism datasets shrinks when disease effects are estimated in independent biological units, with known covariates adjusted. | **Primary confirmatory** |
| H4 | Treatment experiments read with the frozen model and rules, with false-coverage-rate (FCR) control over all experiments read: how many exclude no rescue, and does causal-gene restoration differ from other treatments? | **Primary confirmatory** |
| H5 | Large covariate-adjusted cohorts of autism cortex give resolvable fractions comparable to the GEO idiopathic datasets; canonical autism co-expression modules are resolvable at smaller group sizes than single genes. | Secondary |
| H6 | The fit rule, frozen as in §3.1, abstains on fresh clone/batch controls built independently of version 9. | Secondary |

Directional expectations, all exploratory and stated before seeing any data:
- Long genes are rescued more completely by restoring MECP2 than by other
  treatments in MECP2 models (MeCP2 represses long genes; Gabel et al. 2015).
- Glia-specific genes are rescued less than neuron-specific genes by treatments
  that act on neurons.
- Genes with larger disease effects are rescued more completely by causal-gene
  restoration.

---

## 2. Data

### 2.1 Existing (version 9)

- The 26 NDD datasets (5 idiopathic autism, 21 genetic conditions) and 134
  other-condition datasets, using GEO's NCBI-generated human counts.
- The 33 NDD treatment experiments (24 series), the spinal muscular atrophy
  reference series, the topotecan negative-control series and the 39 real controls.
- SEQC mixtures (GSE47774).
- SFARI Gene, gnomAD v2.1.1 constraint and the PsychENCODE direction table.

### 2.2 New treatment experiments: GEO re-screen of all NDDs

**Search.** NCBI E-utilities over GEO series, all dates up to the screen date:
- organisms: *Homo sapiens*, *Mus musculus*, *Rattus norvegicus*;
- type: "expression profiling by high throughput sequencing".

The query combines condition terms with treatment terms.

Condition terms:
- DSM-5 neurodevelopmental disorders: autism, intellectual disability,
  developmental delay, ADHD, communication, learning and motor disorders.
- Syndromes and genes with NDD as a core feature, including Rett, MECP2
  duplication, fragile X, tuberous sclerosis, Angelman, Prader-Willi, Dup15q,
  Phelan-McDermid (SHANK3), Pitt-Hopkins (TCF4), Kleefstra (EHMT1), Kabuki,
  CDKL5, Dravet (SCN1A), SCN2A, SCN8A, STXBP1, KCNQ2, SYNGAP1, ARID1B, CHD8,
  CHD2, NRXN1, CNTNAP2, FOXG1, MEF2C, DYRK1A, ADNP, PTEN, NF1, NIPBL, CREBBP,
  RAI1, CASK, UBE3A, GRIN2B, Down syndrome, Williams, 22q11.2, 16p11.2.
- Environmental models: maternal immune activation, valproate.

Treatment terms: rescue, restore, reverse, treat, therapy, antisense
oligonucleotide, gene therapy, AAV, CRISPR or base editing, inhibitor, agonist,
drug, compound.

The exact query strings and dates go to `logs/` when the screen runs.

**Inclusion** (all required):
1. Bulk RNA-seq of brain tissue, or of neural cells derived from stem cells.
2. In one series: a healthy arm, an untreated disease arm and a treated disease
   arm.
3. At least 3 units per arm. A unit is an animal, or an independent line or
   clone. The unit type is recorded.
4. Gene-level counts deposited, raw or normalised; normalised counts are flagged.
5. The condition is an NDD, a syndrome with NDD as a core feature, or an
   established environmental NDD model.

**Exclusion:**
- single-cell only;
- treated arm not of the disease genotype;
- arms fully confounded with batch according to the metadata;
- counts unavailable.

As in version 9, each tissue, sex, time point or batch analysed separately is
one experiment. Every decision is logged in a flow table.

### 2.3 Gene properties

Mapped to each experiment's species through HGNC/NCBI orthologs. Groups are fixed
here; within each group, features are used where the public source exists, and
any source that cannot be obtained is recorded as a deviation.

| Group | Features |
|---|---|
| **G1 architecture** | genomic span; longest-transcript length; exon count; number of annotated transcripts; GC content (Ensembl/GENCODE annotation for the species) |
| **G2 constraint** | gnomAD v2.1.1 LOEUF and pLI; Gene2Phenotype (DDG2P) NDD gene, confirmed or probable; ClinGen haploinsufficiency score |
| **G3 autism genetics** | SFARI Gene score (1, 2, 3, none) and syndromic flag |
| **G4 regulatory targets** | FMRP CLIP targets (Darnell et al. 2011); CHD8 targets (published ChIP-seq/knockdown lists); MeCP2-repressed genes (Gabel et al. 2015) |
| **G5 synaptic** | SynGO annotation: any, presynaptic, postsynaptic |
| **G6 cell type** | fraction of expression in excitatory neurons, inhibitory neurons, astrocytes, oligodendrocytes, OPCs, microglia and vascular cells, plus overall level, from one public adult mouse brain single-cell atlas summarised by major class, applied to human genes through orthologs |
| **G7 nuisance and effect** (from the experiment itself) | mean log expression in the healthy arm; moderated residual SD; posterior mean of the disease effect magnitude; direction of the disease effect |
| **G8 experiment** | treatment class (causal-gene restoration, including ASO dosage normalisation, gene therapy, transgene excision or reactivation, and gene editing; other drug or biologic; environmental or other); species; in vivo vs in vitro; tissue class; disease group (autism-associated syndromic, environmental or idiopathic model, other NDD); band |

### 2.4 Large-cohort autism summary statistics (H5)

Gene-level case-control statistics with effect sizes and either standard errors
or test statistics, plus sample sizes:
- Gandal et al. 2022 (*Nature*; 11 cortical regions);
- Parikshak et al. 2016 (*Nature*; idiopathic autism and dup15q against controls,
  same tissue);
- Gandal et al. 2018 (*Science*; PsychENCODE).

Co-expression module memberships come from the same papers. Only data with
effect sizes or test statistics are used.

### 2.5 Mouse labelled corpus (secondary)

GEO series of mouse brain comparing NDD-gene mutants with wild type, at least 4
animals per group, with gene-level counts. Target: 30 to 60 series. Used for:
- mouse-specific calibration (sensitivity analysis);
- mouse planted-structure validation;
- an exploratory mouse resolvable fraction.

**Storage cap:** 15 GB for new downloads and intermediates. Raw reads are not
re-aligned.

---

## 3. Analyses

### 3.1 Corrections to version 9 (A1)

**(a) Classifiers vs the rescue fraction.** Per-dataset paired differences in
AUC (Wilcoxon signed-rank and sign tests over the 159 datasets), reported as the
median paired gain with a bootstrap 95% CI.

**(b) Experiment-level estimators,** compared on the same labelled experiments:
- graded model;
- two-state model;
- calibrated position, unclipped and clipped to [0, 1];
- constant 0.5.

Metrics are mean absolute error (MAE) and skill against the constant,
1 − MAE/MAE_const. Strata: mosaic vs graded, and band (< 0.15, 0.15–0.25,
0.25–0.4, 0.4–0.6, > 0.6).

**(c) Extra-variance grid.** Refine the grid to steps of 0.25 up to 10 and of 1
from 10 to 20. Recompute the fit-rule threshold by the version-9 rule (99th
percentile in exchangeable labelled experiments) before reading any real
experiment on the new grid. Report each reading's sensitivity to the 97.5th and
99.5th percentiles.

**(d) FCR-adjusted intervals** (Benjamini–Yekutieli 2005) at q = 0.05 over all
treatment experiments read. With R answered out of m read, the intervals have
level 1 − Rq/m. 99% intervals are also reported. Experiments of one series are
also summarised at series level.

**(e) Causal-gene restoration vs other treatments.** The class definitions in
§2.3 G8 are fixed now. Outcome: the FCR-adjusted interval excludes no rescue.
Tests:
- Fisher exact test at experiment level;
- a permutation test that permutes class labels at series level.

A meta-regression of the mean rescue fraction on class, with series random
effects, is secondary.

### 3.2 Unit of replication (A2; H3)

**Annotation.** Every sample of the 26 NDD datasets is annotated from GEO titles
and characteristics with individual, line, clone and differentiation or batch.
Unit type:
- independent individuals;
- independent lines from different individuals;
- independently derived isogenic clones;
- replicate cultures or differentiations of a single line or clone
  (pseudo-replicated).

**Analysis unit.** The individual for patient-derived material and tissue, or the
independently derived clone for isogenic designs. Libraries from the same unit
are averaged on the log scale before analysis.

**Re-estimation, per dataset.** Recompute the residual SD, the deconvolved effect
distribution and the resolvable fraction at 3, 6 and 12 units per group, using:
- averaged units;
- as a check, limma with `duplicateCorrelation` (unit as block).

Datasets with fewer than 3 independent units per group are reported as
"insufficient units".

**Test.** Idiopathic vs genetic datasets, comparing medians (Wilcoxon), restricted
to:
- datasets with at least 3 independent units per group;
- matched unit types (individuals vs individuals).

**Decision rule.** If, at 6 units per group, the median difference in resolvable
fraction between genetic and idiopathic datasets shrinks by more than half
relative to version 9, or the difference is no longer significant (p ≥ 0.05),
the paper reports the version-9 contrast as driven by design rather than by
condition.

### 3.3 Covariates and latent factors (A3; H3)

Applies to datasets whose GEO metadata give covariates (age, sex, RIN,
post-mortem interval, batch, brain bank).

**Method.**
- Fit gene-wise linear models on the reference arms only, with group plus
  covariates.
- Take the residual SD from that fit.
- Adjust treated samples with the coefficients estimated in the reference arms.
- Rebuild labelled experiments the same way, since held-out samples have known
  covariates.

Primary analysis: known covariates only. Sensitivity: plus 2 and plus 5 principal
components of the reference residuals after removing group means.

**Outcomes.** Per-dataset AUC (including whether the version-9 values below 0.5
persist), the resolvable fraction, and the floors.

### 3.4 Large cohorts and modules (A4, A5; H5)

**Effect sizes.** Standardised effect d = t·√(1/n₁ + 1/n₂), with known sampling
variance. Effect distributions are deconvolved by NPMLE with heteroscedastic
known variances, then give resolvable fractions at 3, 6, 12, 24 and 48 units.
Comparisons:
- with the GEO idiopathic estimates;
- dup15q vs idiopathic autism within Parikshak et al. 2016.

**Modules.**
- Canonical published autism modules, plus modules from hierarchical clustering
  of gene–gene correlation in the reference arms (at least 30 genes each).
- Module score: mean standardised expression.
- Module-level bound from the module's own effect and residual SD.
- Verification: labelled experiments that rescue whole modules (positive) or
  none (negative) must give an AUC matching the bound to within 0.05.

**Output.** The smallest group size at which each canonical module's rescue is
resolvable, for each cohort and dataset.

### 3.5 Primary ML: the gene biology of rescue (A6; H1, H2)

**Data units.** Gene g of experiment e of series s. Included:
- all treatment experiments read (version-9 set plus §2.2) that pass the fit rule;
- power-abstained experiments too, because their genes carry flat likelihoods
  and add no bias;
- excluded from the primary model: spinal muscular atrophy references and the
  topotecan control (the latter is kept as a negative check, §5.2).

**Per-gene likelihood.** As in version 9:
- x_g and y_g are the disease and treated contrasts in units of residual SD;
- the effect distribution G_e is estimated by NPMLE from x;
- noise is bivariate t with the moderated degrees of freedom;
- the extra variance τ_e is profiled as in §3.1(c).

The likelihood is tabulated at rescue fractions ρ from −1 to 2 in steps of 0.05.
Values outside [0, 1] allow overshoot and worsening. Because selection depends
only on x, L_g(ρ) ∝ p(y_g | x_g, ρ) is unaffected by gene selection.

**Model.**
- ρ_g = ρ₀_e + f(z_g, w_e), where ρ₀_e maximises Σ_g log L_g(ρ) for the
  experiment and f is a LightGBM ensemble (version 4.7.0).
- Custom objective: −Σ_g log L_g(ρ_g) + (λ/2) f².
- Gradient and Hessian come from cubic interpolation of log L_g over the grid.
- λ = 0.1. The Hessian is floored at λ.

**Hyperparameters.** Chosen by inner grouped cross-validation over series, on
held-out log-likelihood:
- num_leaves ∈ {7, 15, 31};
- min_data_in_leaf ∈ {200, 1000};
- learning rate 0.02, feature and bagging fractions 0.8;
- number of trees by early stopping, at most 2,000.

Sensitivity analyses:
- a two-state version (gene rescued with probability σ(f));
- answered experiments only;
- equal total weight per series;
- mouse only;
- excluding the experiments flagged as confounded;
- excluding the largest series.

**Evaluation of H1 (confirmatory).**
- Grouped K-fold cross-validation over series, K = min(10, number of series).
- Out-of-fold log-likelihood gain over ρ₀_e, summed over disease-affected genes
  (posterior P(|δ| ≥ 0.5 SD) ≥ 0.5).
- Three models are compared:
  - M0: intercept only;
  - Mn: features G7 and G8;
  - Mfull: features G1 to G8.
- Test statistic: Δ = gain(Mfull) − gain(Mn).
- Null: permute the G1–G6 feature vectors jointly across genes within each
  experiment, then refit and re-score; B = 200.
- **H1 is supported if** the observed Δ exceeds the 95th percentile of the null.

**SHAP (H2).**
- Interventional TreeSHAP on the margin f.
- Background: 1,000 genes sampled across experiments.
- Computed out of fold on disease-affected genes.
- Group importance: mean |Σ_{j∈group} SHAP_j|.
- **A group is declared predictive** if its importance exceeds its conditional
  permutation null (the group permuted within experiments, refit out of fold;
  B = 100), after Benjamini–Hochberg (BH) correction across G1–G6 at q = 0.05.
- **A feature-level claim needs all three of:**
  - its group is declared predictive;
  - its own permutation p < 0.05 after BH within the group;
  - the same sign of the Spearman correlation between feature value and SHAP
    value in at least two thirds of folds.
- Effect sizes: partial dependence in rescue-fraction units, with bootstrap
  over series (B = 200).
- Pre-specified interactions:
  - G1 × treatment class;
  - G6 × treatment class;
  - G1 × disease, within MECP2 models.

**Generalisation across NDDs.**
- Group importances and directions are refit separately in autism-associated and
  in other-NDD experiments.
- A feature–stratum interaction is tested by permutation.
- "Holds across NDDs" means each predictive group has the same direction in both
  strata, with interaction p ≥ 0.05.

### 3.6 Fresh clone controls (A7; H6)

Datasets whose sample titles carry clone or line identities: GSE142670,
GSE222259, GSE244091, GSE159859, GSE190053, GSE245515, and others found in §3.2.

**Construction.** The reference arms use one set of clones or lines. The treated
arm is held-out clones or lines of either:
- the healthy genotype (truth: complete rescue);
- the disease genotype (truth: no rescue).

They are read with the frozen model and the rule from §3.1(c).

**Version 9's claim is supported if** the fit rule abstains on at least 80% of
fresh clone controls and answered intervals cover the truth in at least 90%.
Otherwise it is withdrawn or qualified.

### 3.7 Graded truth with real noise (A8)

For datasets with integer counts, the treated arm is built by binomial thinning
(Gerard 2020):
- **up-regulated genes:** thin held-out disease samples toward the healthy mean
  by a fraction ρ_g of the log-scale effect;
- **down-regulated genes:** thin held-out healthy samples toward the disease mean
  by 1 − ρ_g.

This preserves real biological noise. Truths:
- a common ρ ∈ {0.25, 0.5, 0.75};
- heterogeneous ρ_g ~ Beta with mean 0.5;
- feature-dependent ρ_g (used in §5.1).

Graded-model and baseline estimators (§3.1b) are scored on these.

### 3.8 Design allocation (A9)

The closed form AUC* = Φ(|δ| / √(2(1/n_T + 1/(n_H + n_D)))) is reported with its
derivation. A simulation finds the practical optimum allocation of N = 9 to 24
units when δ must be estimated from the reference arms, with gene selection at
p < 0.05.

### 3.9 Expanded readings (A10)

All new treatment experiments are read with the frozen model, rules and FCR
intervals of §3.1. Each experiment gets a SHAP summary from §3.5.

---

## 4. Confirmatory tests and multiplicity

| Test | Correction |
|---|---|
| H1 | One-sided permutation test at α = 0.05 |
| H3 | Decision rule of §3.2 |
| H4 | FCR at q = 0.05, plus the restoration test of §3.1(e) at α = 0.05 |
| H2 group-level | BH across six groups at q = 0.05 |
| H2 feature-level | BH within groups |

Everything else is exploratory and labelled as such.

---

## 5. Validation of the machine learning

### 5.1 Planted structure (positive and null controls)

**Construction.** Labelled experiments from the human NDD corpus (and the mouse
corpus if built) with graded treated arms from §3.7. The true rescue is

ρ_g = ρ₀ + β·s(z_g),

where s is a standardised real gene property from one group at a time:
- G1 (genomic span);
- G6 (astrocyte specificity);
- G3 (SFARI score).

Mosaic versions use rescue probability σ(logit ρ₀ + β′s).

Settings:
- β ∈ {0, 0.1, 0.2, 0.3};
- ρ₀ ∈ {0.3, 0.6};
- 3, 4 or 6 units per group;
- 8 splits per dataset.

The full §3.5 pipeline is used, with B = 50 permutations.

**Reported:**
- detection rate of the planted group (power);
- false-detection rate of each other group (target ≤ 5%);
- bias of the estimated effect size.

β = 0 is the null calibration. Real-data results are interpreted against the
power at matching designs.

### 5.2 Nulls on real data

- The within-experiment feature permutations of §3.5.
- The topotecan negative-control experiment (drug target absent) must show no
  predictive group.
- SHAP magnitudes under the permutation null are reported alongside every
  importance.

---

## 6. Software, seeds and compute

- Python 3.14: NumPy, SciPy, pandas, scikit-learn 1.9, LightGBM 4.7.0, shap
  0.54.1.
- R 4.6.1: limma 3.68.5, edgeR 4.10.5, DESeq2 1.52.0.
- Base seed 20261012; analysis k uses 20261012 + k, recorded in the code.
- Every quoted number is written to a results record with its source table, as
  in version 9.

---

## 7. Known limitations at registration

- No treated animals or cells are generated.
- Graded truth is constructed.
- The gene-level target is estimated from small experiments, so the analysis is
  powered for group-level effects, not single genes (§5.1 quantifies this).
- Cell-type features come from a mouse atlas applied to human genes through
  orthology.
- Some gene-property sources may be unobtainable without registration; those are
  recorded as deviations, never replaced silently.
