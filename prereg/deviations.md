# Deviations from the pre-registered analysis plan (v10)

Each entry gives the date, the section of `analysis_plan_v10.md` concerned, what
changed and why. Entries are added before the affected analysis is reported.

## 21 October 2026, before any affected analysis was run

1. **§2.3 G4, FMRP targets.** The plan named the Darnell et al. 2011 FMRP CLIP
   targets. The original supplementary table is a legacy Excel (.xls) file,
   which the approved software cannot read. We use the same Darnell 2011 list
   as mapped to mouse genes in Gabel et al. 2015, Supplementary Table 3
   (column `FMRP_targets_Darnell_et_al`). Gabel's table also supplies the
   pre-registered MeCP2-repressed genes. Human genes take the flag through
   one-to-one orthologs.

2. **§2.3 G6, cell types.** The adult mouse atlas used (Allen Institute, cortex
   and hippocampus, SMART-seq; Yao et al. 2021) has no separate
   oligodendrocyte-precursor subclass. OPCs therefore fall under
   oligodendrocytes, giving six classes:
   - excitatory neurons;
   - inhibitory neurons;
   - astrocytes;
   - oligodendrocyte lineage;
   - microglia (Micro-PVM);
   - vascular cells (endothelial, SMC-pericyte, VLMC).

3. **§2.4, Gandal et al. 2018 (PsychENCODE).** Its gene-level supplementary
   tables are not deposited in PubMed Central, and the journal site blocks
   scripted access. Its autism samples are largely those of Parikshak et al.
   2016, which is used, so it is not pursued.

4. **§2.4, Gandal et al. 2022.** Supplementary Data 3 reports log fold changes
   and FDR-adjusted P values only, with no standard errors or raw P values.
   - Raw P values are recovered approximately by inverting the
     Benjamini–Hochberg adjustment, which is exact outside its plateaus, and
     the cohort is analysed as secondary.
   - Parikshak et al. 2016 Supplementary Table 2 reports raw P values for
     autism and dup15q against controls, plus standard errors, and is the
     primary large cohort.

5. **§2.3 G2, Gene2Phenotype.** The current Gene2Phenotype release uses the
   confidence categories definitive, strong, moderate, limited, disputed and
   refuted. The plan's "confirmed or probable" is mapped to definitive, strong
   or moderate.

6. **§3.3, latent factors in labelled experiments.** In rebuilt labelled
   experiments the covariates are fitted on the reference halves only. In the
   largest post-mortem dataset that leaves 6 residual degrees of freedom, so 5
   components are not estimable there. Labelled-experiment AUCs use known
   covariates with and without 2 components. The full-dataset resolvable
   fractions use 0, 2 and 5 components as planned.

7. **§3.5, training rows.** For computation, the boosting objective is fitted
   on genes whose tabulated log-likelihood varies by at least 0.1 across the
   rescue-fraction grid. Genes below that carry essentially no information
   and contribute near-zero gradient. Evaluation, on disease-affected genes,
   is unchanged.

8. **§3.5, SHAP group tests.** In the H2 test, a group's importance is
   computed the same way for the real model and for every permutation refit:
   - interventional TreeSHAP;
   - 200 background genes;
   - the same seed-fixed subset of 5,000 held-out disease-affected genes.

   Computing it on all genes with 1,000 background genes inside 1,200 refits is
   computationally infeasible. Reported SHAP values and dependence plots use
   the planned settings (1,000 background genes, all held-out affected
   genes).

9. **§3.5, permutation refits.** Each permutation refit reuses the
   hyperparameters that nested inner cross-validation chose, fold by fold, on
   the real data. They are not re-tuned per permutation.

10. **§3.5 and §4, H2 permutation count.** With B = 100 refits per group, the
    smallest attainable permutation P value is 1/101 ≈ 0.0099. Under
    Benjamini–Hochberg across six groups at q = 0.05, a group that is the only
    predictive one must reach P ≤ 0.05/6 ≈ 0.0083. A lone predictive group
    could therefore never be declared. The group tests use B = 200 refits per
    group (smallest P 1/201 ≈ 0.005). This was decided from the arithmetic of
    the test, before any real-data model was fitted.

11. **§3.5, genes entering the model.** The model uses protein-coding genes
    that map to the species' feature table. In the expressed genes of a typical
    dataset, about 8% do not map to the feature table and 6% are non-coding
    (GSE159392: 1,304 unmapped and 917 non-coding of 15,401).
    - The gene properties of G2–G6 are undefined for nearly all of these genes.
    - Their missing values would therefore stand in for gene class (coding or
      not, annotated or not). Any importance they carried would be credited to
      whichever group's missing values encode it.

    Among protein-coding genes, feature coverage in the human table is:
    - LOEUF 91%;
    - FMRP and MeCP2 targets 61%;
    - cell type 66%;
    - the binary flags of G2, G3 and G5, 100%.

    The remaining missing values are left to LightGBM's missing-value
    handling. Decided before any real-data model was fitted.

12. **§3.5, training and evaluation rows (supersedes the threshold of entry
    7).** Rows are genes whose tabulated log-likelihood varies by at least 0.5
    across the rescue-fraction grid (likelihood ratio ≥ 1.65 between the best
    and worst ρ in [−1, 2]), not 0.1. This applies to the real experiments,
    every permutation refit and the planted validation alike.

    Timing on a 136-experiment planted corpus made this necessary:
    - one round costs about 1.2 s at 0.8 million rows;
    - the pre-registered refits (H1 B = 200; H2 200 per group, entry 10;
      validation B = 50) would take several days of compute at the 0.1
      threshold.

    The excluded rows are nearly uninformative. Each could add at most 0.5 to
    the held-out gain, and real fit and null use the same rows. Decided
    before any real-data model was fitted.

13. **§5.1, the planted validation design.** Changed for compute; every change
    was decided before any planted model was fitted.

    **Settings.** Graded unless noted; m = 3 units per arm; 8 splits of the 17
    human datasets with at least 6 samples per group.
    - Null (β = 0), ρ₀ = 0.6.
    - Genomic span, β ∈ {0.1, 0.2, 0.3}, ρ₀ = 0.6.
    - Astrocyte specificity and SFARI score, β = 0.2, ρ₀ = 0.6.
    - Genomic span, β = 0.2, ρ₀ = 0.3.
    - Mosaic: null, and genomic span with β = 0.2 (β′ = 4β).
    - m = 4 (10 datasets): genomic span, β = 0.2.

    **Dropped.** m = 6: only 3 datasets, 2 of them post-mortem, are too few
    series for grouped cross-validation. Also dropped: the other ρ₀ = 0.3
    combinations.

    **Fitting and testing.**
    - Hyperparameters fixed (num_leaves 15, min_data_in_leaf 200) instead of
      nested cross-validation.
    - K = 5 folds over datasets.
    - H1 test with B = 50 on the full corpus of each setting.
    - Per-group nulls as in the real H2 test, B = 20 per group, for the null
      and genomic span β = 0.2. The smallest P, 1/21, is below 0.05, so the
      false-detection rate of each group is estimated at α = 0.05 without
      multiplicity correction. For the other settings, group importances are
      compared with the joint-permutation refits.

    **Matched size.** "Detection rate" is estimated from four replicates of
    the real study's size, made from disjoint pairs of splits (17 × 2
    experiments), with B = 20. This applies to the null and to genomic span
    with β = 0.1 and 0.2. Replicates share samples, so these rates are
    approximate.

    **Fit rule.** Planted experiments that the frozen fit rule abstains on are
    left out, as real ones are.

14. **§2.2, one more treatment experiment.** GSE271893 has primary cortical
    neurons from Mecp2-knockout and wild-type mice, untreated or treated with
    trehalose.
    - It was found by the screen for the mouse labelled corpus (amendment 1,
      N8). The §2.2 queries had not retrieved it.
    - It meets the §2.2 criteria: healthy, untreated-disease and
      treated-disease groups of at least three units each; bulk RNA-seq;
      gene-level counts.
    - It is added to the treatment experiments as pharmacological and
      in vitro. This was decided before any of its data were read.
    - The treated wild-type arm is not used.

15. **Amendment 1, N8: the mouse labelled corpus as built.** Decided before
    any mouse labelled experiment was read.

    **Screen.** 540 series identified. Removed: 109 with fewer than 8
    samples, and 20 used as treatment experiments. That leaves 411 screened,
    of which 109 have two groups of at least 4 animals and count files.

    **Kept: 35 series, 73 contrasts.** The other 74 are excluded with reasons
    in `results/tables/v10_mouse_curation.csv`, mostly:
    - single-cell, sorted, TRAP or pulldown samples;
    - non-brain tissue or non-NDD models;
    - only RPKM, FPKM, fold changes or variance-stabilised values;
    - sample columns that cannot be matched to genotypes.

    **Contrasts.**
    - One per series, tissue, age and sex.
    - Sexes are pooled where a sex has fewer than 4 animals per group.
    - At most 4 per series, the largest first.
    - Heterozygous mutants where the condition is haploinsufficiency;
      homozygous arms are not used.
    - Libraries of one animal are summed.
    - DESeq-normalised counts are rounded to integers.

    **Labelled experiments.** For compute, 4 splits per contrast (not 8) and
    six treated arms:
    - mosaic with π ∈ {0, 0.5, 1};
    - graded with ρ ∈ {0.25, 0.5, 0.75}, built as in version 9.

    That is about 1,750 experiments. Halves have m = ⌊min(n_H, n_D)/2⌋ ≥ 2
    animals, matching the mouse treatment experiments (2–6 per arm).
    Exchangeability uses the version-9 rule with 20 splits of each group.

16. **§3.5, two settings the plan leaves open.** Both are fixed for every fit:
    the real models, every permutation and bootstrap refit, the sensitivity
    analyses and the planted validation.
    - Early-stopping patience: 50 rounds.
    - Histogram bins per feature: 63 (LightGBM's default is 255).

    With learning rate 0.02 and at most 2,000 trees, both settings roughly
    halve the cost of a refit. Real and null fits use the same settings, so
    the permutation tests stay exact. Decided before any real-data or
    planted model was fitted.

17. **§3.5, sensitivity analyses, and the planted and stratum refits.** These
    fits use fixed hyperparameters: the setting the primary model's nested
    cross-validation chose most often across its folds (num_leaves,
    min_data_in_leaf). No nested search is run per variant.
    - This applies to the six sensitivity analyses, the composition
      sensitivity analysis and the autism / other-NDD stratum refits.
    - The planted validation uses fixed values, as entry 13 states.
    - Each variant's permutation null uses the same fixed values, so its
      test is unchanged.
    - The primary analysis keeps the nested search.

    Decided before any real-data model was fitted.

18. **§3.5, one experiment without gene identities.** The count table of
    syngap1_ttk21 (GSE252400) labels genes with RefSeq accessions whose
    leading zeros were stripped (NM_10008 for NM_010008). No approved
    download maps RefSeq accessions, and no gene maps to the feature tables.
    - It is read at experiment level (H4) as planned.
    - It contributes no rows to the gene-level analyses (H1, H2, N1–N4).
    - Its band is 0.05, so its gene likelihoods would be nearly flat in any
      case.
