# Amendment 2 to the version 10 analysis plan

Registered on 22 October 2026, after the primary H1 and H2 results were seen
and before any of the analyses below was run. It adds robustness analyses
that those results made necessary. They are labelled post hoc throughout.

## 0. What had been seen

- **H1 holds.** Held-out gain Δ = 45.0 against a permutation 95th percentile
  of 23.5; p = 1/201.
- **H2: two groups are predictive** (q = 0.015 each):
  - gene architecture (G1);
  - cell type (G6).
- **The features carrying them** have these value–SHAP correlations:
  - GC content, positive: ρ = +0.61;
  - longest-transcript length, negative: −0.45;
  - genomic span, negative: −0.40;
  - inhibitory-neuron specificity, positive: +0.49.
- **Not yet run:** the follow-up analyses of the plan and of amendment 1.

## 1. Why

GC content and gene and transcript length are the best-known sources of
technical bias in RNA sequencing: library preparation, RNA quality and
fragment selection. A treated group that differs from its references in such
a bias would make GC-rich or long genes look more or less rescued. G1's
importance could then be technical rather than biological. Nothing in the
nuisance group G7 (expression, residual SD, effect size, direction) captures
GC or length.

## 2. Analyses (post hoc robustness)

### R1. Technical GC and length drift of each treated group

For each experiment used in H1:
- **Genes:** protein-coding genes not affected by disease (P(|δ| ≥ 0.5 SD)
  < 0.2).
- **Model:** the treated-minus-disease difference in mean log expression is
  regressed on standardised GC content and log transcript length.
- **Reported per experiment:** the slopes with their standard errors.

Under no technical drift both slopes are near zero.

### R2. H1 and H2 after removing within-sample GC and length trends

**Correction.** In each experiment, each sample's log expression minus the
gene's mean over all the experiment's samples is smoothed on GC content and
on log transcript length (additive bin means, 25 quantile bins each, two
passes), and the fitted trend is subtracted. This is within-sample
normalisation in the manner of EDASeq. It removes genome-wide GC and length
trends that differ between samples, whatever their source.

**Then:**
- the likelihood tables are rebuilt from the corrected data;
- H1 is re-tested;
- G1 and G6 are each tested against their own per-group null.

**Settings:**
- the primary model's most frequently chosen hyperparameters (as in
  deviation 17);
- B = 100 refits for H1 and 100 per group;
- one-sided α = 0.05 for H1 and for each of the two groups.

**Reading.** If G1 is predictive in the primary analysis but not after
correction, it is reported as consistent with technical GC or length bias.
If it survives, the association is not explained by sample-level GC or
length trends.

### R3. Gradients on GC content and transcript length

N1 (amendment 1) adds GC content and log longest-transcript length to its
features. They are reported separately from the pre-registered family of 12,
with their own BH correction, overall and in the MECP2 subset.

### R4. Do GC gradients track technical drift?

Statistic: across experiments, the Spearman correlation between each
experiment's GC rescue gradient (R3) and its technical GC drift (R1), with a
permutation P. The same for length.

## 3. Status

| Analysis | Status | Correction |
|---|---|---|
| R1–R4 | post hoc robustness | none, or as stated |

The pre-registered conclusions (H1 holds; G1 and G6 predictive) are reported
as registered. R1–R4 qualify their interpretation and do not replace them.
