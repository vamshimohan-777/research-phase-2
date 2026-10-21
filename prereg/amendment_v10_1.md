# Amendment 1 to the version 10 analysis plan

Registered on 22 October 2026, before any of the analyses it adds was run.
It amends `analysis_plan_v10.md` (commit ecf0214, 21 October 2026). Deviations
from that plan stay in `deviations.md`.

## 0. What had been seen when this was written

- **Fit rule.** It is not yet frozen on the refined τ grid; the labelled
  validation that sets it is still running.
- **Real experiments.** No likelihood table of a real treatment experiment
  has been built in version 10. No gene-level rescue estimate of a real
  experiment has been examined: not gene identities, not associations with
  gene properties, not patterns across experiments. Version 9 reported only
  experiment-level readings and refractory-list sizes.
- **Results already known** are those of `analysis_plan_v10.md` §§3.1(a),
  3.2–3.4 and 3.8:
  - the classifier paired tests;
  - the unit of replication, covariates and latent factors;
  - the large cohorts and modules;
  - the design allocation.
- **Data not yet obtained:** the mouse labelled corpus, the Gene Ontology
  annotations and the mixology titration (GSE64098).

## 1. Research questions

The study is reported as original research on neurodevelopmental conditions
(NDDs). The machine learning is the instrument; the findings are about the
conditions and their treatments. The hypotheses of the plan are unchanged and
are grouped under four questions:

| | Question | Analyses |
|---|---|---|
| RQ1 | How much of a condition's brain transcriptomic signature do treatments reverse? Do treatments that restore the causal gene reverse more than others? | H4 (§3.1d–e); N4a |
| RQ2 | Which genes resist rescue, and which gene properties predict resistance? | H1, H2 (§3.5); N1; N2; N4b–c |
| RQ3 | Is the gene biology of rescue shared across conditions and treatments? | generalisation (§3.5); N3 |
| RQ4 | What can current designs resolve? Is idiopathic autism intrinsically harder to read than its genetic forms? | H3, H5; Bayes limit; allocation; N5–N7 |

## 2. New analyses

### N1. Rescue gradients per experiment

**Model.** For each experiment used in H1, and each feature s in the list
below, fit

ρ_g = a_e + b_e·z_g

by maximum likelihood on the tabulated per-gene log-likelihoods.
- Genes: disease-affected, protein-coding, with the feature present.
- z_g is the feature standardised over those genes.
- The interpolation is that of the gene model.
- The standard error comes from the observed information.
- Experiments with fewer than 200 such genes are skipped for that feature.

**Features (one family of 12):**
- log_span (G1);
- LOEUF (G2);
- SFARI score (G3);
- FMRP target, MeCP2-repressed, CHD8 target (G4);
- SynGO any (G5);
- excitatory, inhibitory, astrocyte, oligodendrocyte and microglia
  specificity (G6).

**Pooling.** Random-effects meta-analysis (REML), with experiments of one
series first combined by inverse-variance weighting:
- overall;
- by treatment class (causal-gene restoration vs other);
- by disease group;
- by species.

Reported: the pooled b (change in rescue fraction per SD of the feature), its
95% CI, τ² and I². BH across the 12 features at q = 0.05 for the overall
pooled tests, which are exploratory.

**Confirmatory secondary test (the plan's §1 directional expectation).** In
MECP2-model experiments with causal-gene restoration, long genes are rescued
more completely:
- pooled b(log_span) > 0;
- one-sided, α = 0.05.

The MECP2 models are Mecp2 loss (Rett) and MECP2 duplication: AAV9 MECP2, the
MECP2 ASOs, and transgene excision.

**Exploratory directional tests:**
- glia-specific genes are rescued less than neuron-specific genes
  (pooled b for astrocyte, oligodendrocyte and microglia specificity vs
  excitatory and inhibitory);
- larger disease effects are rescued more completely by causal restoration
  (b for the posterior |δ|, G7).

**Sensitivity:** all experiments read, including those the fit rule
abstains on.

### N2. Consensus rescue-resistant genes

**Per gene and experiment.**
- ρ̂_ge is the maximum of its tabulated likelihood (parabolic refinement).
- Its standard error comes from the curvature there.
- Genes with a non-concave maximum or a maximum at the grid edge are
  dropped.
- d_ge = ρ̂_ge − ρ₀_e.
- Included: disease-affected, protein-coding genes with information ≥ 0.5.
- Mouse genes are mapped to human one-to-one orthologs.

**Per human gene.**
- Experiments of one series are combined first (inverse-variance weighting).
- Series are then pooled by random-effects meta-analysis (DerSimonian–Laird),
  for genes present in at least 3 series.
- d_g < 0 marks a gene rescued less than its experiments' overall rescue
  (resistant); d_g > 0 marks one rescued more (prone).
- BH across genes at q = 0.05.

**Null check.** The same pipeline with gene identities permuted within every
experiment should give no gene at q < 0.05.

**Characterisation.**
- G1–G6 properties of resistant and prone genes vs all tested genes:
  Wilcoxon or Fisher tests, BH within the family.
- Gene Ontology enrichment of each set: Fisher exact test against all tested
  genes, terms with 10–500 tested genes, BH within each ontology.
- All exploratory.

### N3. Rescue similarity across experiments

**Statistic.** For pairs of experiments from different series with at least
300 shared informative affected genes (after ortholog mapping): the weighted
correlation of d_ge, with weights 1/(SE² + SE'²).

**Tests.** Are pairs that share a treatment class, or a disease group, more
similar than other pairs?
- Statistic: difference in mean correlation.
- Null: experiment labels permuted across series, B = 10,000.

**Null check:** correlations after genes are permuted within experiments.

**Hierarchical clustering** of the correlation matrix, shown descriptively.
All exploratory.

### N4. Cell composition

**Deconvolution.**
- Applies to in vivo brain experiments only; adult cell classes do not
  describe cultured or progenitor cells.
- Reference: the six-class reference of G6 (Allen SMART-seq subclass means,
  §2.3 and deviation 2).
- Each sample is deconvolved by non-negative least squares on the 50 most
  specific genes of each class present in the experiment, on the linear
  scale of normalised counts.
- Proportions are normalised to sum to 1.

**(a) Composition rescue (exploratory).** For each class:
- the disease shift D − H;
- the treatment shift T − D;
- the composition rescue (D − T)/(D − H), when the disease shift exceeds
  twice its standard error.

**(b) Mediation check.**
- Statistic: across experiments, the Spearman correlation between the N1
  gradient for class-c specificity and the composition rescue of class c.
- Null: permutation of experiments.
- A strong positive correlation means cell-type rescue gradients reflect
  composition change.

**(c) Sensitivity of H1/H2.** The per-experiment composition shifts (disease
and treatment, six classes each) are added to G8, in Mn and in Mfull alike:
- H1 is re-tested with B = 100;
- G6's importance against its per-group null, B = 100.

### N5. Uncertainty and sensitivity of the resolvable fractions

For the 26 NDD datasets (library and unit analyses):
- **(a)** percentile bootstrap CIs, from samples resampled within groups
  (B = 200, the whole estimate recomputed each time);
- **(b)** a smooth unimodal prior: ashr's mixture of normals fitted to the
  same standardised effects with their known sampling variance, in place of
  the NPMLE;
- **(c)** the resolvability standard at AUC 0.75 and 0.85 as well as 0.80.

(b) and (c) also apply to the large cohorts. Reported: how the H3 and H5
conclusions change. Exploratory robustness.

### N6. Midpoint statistic against the rescue fraction

**Statistic.** In the labelled complete/absent pairs of version 9: the
midpoint statistic

m_g = sign(d − h)·((h + d)/2 − t)/σ̂,

the per-gene most powerful statistic of the three group means, against the
rescue fraction.

**Test:**
- paired AUC difference per dataset over the 159 datasets;
- median with a bootstrap CI;
- Wilcoxon and sign tests.

### N7. Beyond the per-gene limit with shared structure

In each planted corpus with β > 0 (§5.1):
- **Task.** Separate the affected genes in the top third of planted ρ_g from
  those in the bottom third.
- **Readers compared:**
  - (i) the gene's own maximum-likelihood ρ̂_g, a per-gene reader;
  - (ii) the model's out-of-fold ρ̂_g, which can pool shared structure.
- **Reported:** AUC of both against β. This shows how much shared structure
  a model needs to exceed what any per-gene reader can reach.

### N8. Mouse labelled corpus (plan §2.5, now specified)

**Screen.** GEO series that meet all of:
- Mus musculus;
- high-throughput sequencing;
- brain tissue (cortex, hippocampus, striatum, cerebellum or whole brain);
- mutant vs wild type for a gene or copy-number variant causing an NDD
  (SFARI score 1–2, the syndromic genes of §2.2, and CNV models);
- at least 4 animals per group;
- gene-level counts deposited.

Excluded: series used as treatment experiments, so that calibration data and
the readings they calibrate do not overlap. One contrast per series, tissue,
age and sex group. Target: 30–60 series.

**Uses (all pre-specified sensitivity analyses of H4, plus exploratory
estimates):**
- **(a)** a mouse fit-rule threshold: the 99th percentile of τ in
  exchangeable mouse labelled experiments, built as in §3.1(c);
- **(b)** a mouse interval pool for the mouse treatment experiments, giving
  their FCR intervals again;
- **(c)** mouse planted validation: null, and log_span with β = 0.2;
- **(d)** exploratory mouse resolvable fractions.

The human calibration stays primary. Agreement between the two is reported.

### N9. Mixology titration (GSE64098)

**Data.** Two lung adenocarcinoma cell lines and their 75:25, 50:50 and 25:75
mixtures, with replicates.

**Reading.** Read as the SEQC mixtures are (`run_seqc_mixtures.py`):
- one pure line is taken as healthy, the other as disease, and a mixture as
  treated;
- mixing shares are estimated from the data;
- gene-level truths follow from the expected profiles;
- the frozen model, rules and intervals are applied.

To avoid circularity, the truth uses replicates not used as reference arms.

**Reported:**
- MAE;
- coverage of the 95% and FCR intervals;
- how often each rule abstains.

### N10. Reporting intervals within [0, 1]

Intervals for a mean rescue fraction are reported intersected with [0, 1].
Decisions are unchanged: an interval excludes no rescue when its lower end
exceeds 0, and excludes complete rescue when its upper end is below 1.

## 3. Multiplicity

| Analysis | Status | Control |
|---|---|---|
| H1, H3, H4 | primary confirmatory (plan) | as in plan §4 |
| N1 MECP2 long-gene test | confirmatory secondary | one-sided α = 0.05 |
| N1 other features | exploratory | BH over 12 features |
| N2 genes; N2 enrichments | exploratory | BH over genes; BH within each family or ontology |
| N3, N4, N5, N6, N7, N9 | exploratory | stated in each |
| N8 | pre-specified sensitivity | none (agreement reported) |

## 4. Data added

These need download batches approved by the author before they are obtained.
- **N8:** GEO series matrices and submitter count files of the mouse corpus.
- **N2:** Ensembl BioMart Gene Ontology annotations, human and mouse.
- **N9:** GSE64098 count data.
