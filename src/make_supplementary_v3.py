"""Supplementary tables and figures, generated from the result tables.

    python make_supplementary_v3.py       ->  paper/nargab/supplementary.tex
    python make_supplementary_v3.py --ma  ->  paper/molecular_autism/
                                              additional_file_1.tex (tables
                                              S1-S28, figures S1-S5) and
                                              additional_file_3.xlsx (the
                                              same tables, same numbers, and
                                              the per-experiment records)

The supplementary methods and results are a separate document
(paper/molecular_autism/additional_file_2.tex, built by assemble_ma.py).

Tables:
  S1  curation of the 66 neurodevelopmental series that met the design rule
  S2  the null construction on synthetic data with known effects
  S3  main results with and without datasets whose arms contain structure
  S4  pooled estimands on null experiments: bias and interval coverage
  S5  the 134 other two-group datasets
  S6  every share, floor, ceiling and calibrated position in the cohort
  S7  manual check of 30 randomly drawn survey detections
  S8  per-dataset results for the 26 neurodevelopmental datasets
"""
from __future__ import annotations

import html
import json
import re
import sys

import numpy as np
import pandas as pd

from config import LOGS, ROOT, TABDIR

OUT = ROOT / "paper" / "nargab" / "supplementary.tex"
RULES = ("direction", "ratio", "venn", "reversal")

# names used in the paper for the four criteria, the cohort and the estimands
RULE_NAME = {"direction": "moved toward healthy",
             "ratio": "half or more recovered",
             "venn": "no longer significant",
             "reversal": "significant reversal"}
GATE_NAME = {"p05": "$p<0.05$", "fdr05": "FDR $<0.05$"}
STUDY_NAME = {"fxs_ra": "Fragile X, retinoic acid",
              "dravet_cx": r"Dravet cortex, \textit{Scn1a}",
              "dravet_hip": r"Dravet hippocampus, \textit{Scn1a}",
              "top1_topotecan": r"\textit{Top1} loss, topotecan",
              "sma_nusinersen": "SMA cord, nusinersen",
              "sma_ms023": "SMA cord, MS023",
              "sma_cdna": r"SMA cord, \textit{Smn1} cDNA",
              "sma_hiti": "SMA cord, HITI editing",
              "sma_harmine": "SMA muscle, harmine",
              "sma_organoid": "SMA organoids",
              "rtt_aav_cx": r"Rett cortex, AAV9 \textit{MECP2}",
              "rtt_aav_hip": r"Rett hippocampus, AAV9 \textit{MECP2}",
              "rtt_ngf": "Rett cortex, NGF",
              "dup_aso": r"\textit{MECP2} duplication, ASO",
              "shank3_unc": r"\textit{Shank3} PFC, UNC0642",
              "shank3_cbd": r"\textit{Shank3} hippocampus, cannabidiol",
              "fxs_cbd": "Fragile X hippocampus, cannabidiol",
              "fxs_nutlin": "Fragile X hippocampus, Nutlin-3",
              "fxs_il17": "Fragile X cerebellum, poly(I:C)",
              "fxs_rimonabant": "Fragile X synaptoneurosomes, rimonabant",
              "syngap1_ttk21": r"\textit{Syngap1} hippocampus, CSP-TTK21",
              "arid1b_fluox": r"\textit{Arid1b} brain, fluoxetine",
              "ds_lam_cx": "Down syndrome cortex, lamivudine",
              "ds_lam_hip": "Down syndrome hippocampus, lamivudine",
              "btbr_asiv": "BTBR PFC, astragaloside IV",
              "mia_plx_hpc_f": "MIA hippocampus F, PLX5622",
              "mia_plx_hpc_m": "MIA hippocampus M, PLX5622",
              "mia_plx_pfc_f": "MIA PFC F, PLX5622",
              "mia_plx_pfc_m": "MIA PFC M, PLX5622",
              "vpa_notch": r"Valproate forebrain, \textit{Notch1/2} deletion",
              "dup_rescue": r"\textit{MECP2} duplication, transgene excision",
              "dup_aso4": r"\textit{MECP2} duplication, ASO 4 weeks",
              "dup_aso8": r"\textit{MECP2} duplication, ASO 8 weeks",
              "rtt_t158m_e2ko": r"Rett T158M neurons, \textit{MECP2} exon 2 deletion",
              "cdkl5_abe1": r"\textit{CDKL5} neurons, base editing, batch 1",
              "cdkl5_abe2": r"\textit{CDKL5} neurons, base editing, batch 2",
              "tsc2_eft508": r"\textit{TSC2} progenitors, eFT-508",
              "tsc1_rapa": r"\textit{TSC1} progenitors, rapamycin",
              "kdm5c_wnt16": r"\textit{KDM5C} neurons, Wnt inhibition, day 16",
              "kdm5c_wnt32": r"\textit{KDM5C} neurons, Wnt inhibition, day 32"}
ESTIMAND_NAME = {"slope_naive": "slope, naive",
                 "slope_corrected": "slope, corrected",
                 "pi_naive": r"$\pi$, naive", "pi_mom": r"$\pi$, moments",
                 "pi_npmle": r"$\pi$, deconvolution"}


FIGS_S = {
    "S1": r"\textbf{Rescue calls over all genes, and statistics that do not "
          r"divide.} \textbf{a} Separation of completely rescued from "
          r"unrescued genes (AUC) by the rescue fraction over all genes "
          r"against the strength of the disease signature (median true effect "
          r"after deconvolution); dashed line, rolling median of the ceiling "
          r"with the true group means known. \textbf{b} AUC over all genes of "
          r"the rescue fraction, an empirical-Bayes shrunken ratio, the signed "
          r"and standardised treatment effect, a nearest-group rule and the "
          r"ceiling, in neurodevelopmental (orange) and replication (grey) "
          r"datasets; boxes show quartiles, whiskers 1.5 interquartile ranges.",
    "S2": r"\textbf{Prediction from the healthy and disease groups.} "
          r"\textbf{a} Rank correlation with the observed AUC of the predicted "
          r"AUC and of three simpler indicators, with 95\% bootstrap "
          r"intervals. \textbf{b} Floors (circles) and ceilings (triangles) "
          r"of the four criteria predicted from the healthy and disease groups "
          r"against those observed in the null experiments; line, identity. "
          r"\textbf{c} In 12 datasets with at least 12 units per group, the "
          r"AUC of a planned three-per-group experiment predicted from "
          r"subsamples of 4 to 16 units per group (lines) and observed in "
          r"three-per-group null experiments of the full dataset (dashes). "
          r"\textbf{d} Disease genes at FDR $<0.05$ in the same subsamples.",
    "S3": r"\textbf{Replication of refractory lists in spinal muscular "
          r"atrophy.} \textbf{a} Agreement between three independent "
          r"experiments (nusinersen and \textit{Smn1} cDNA in spinal cord, "
          r"harmine in skeletal muscle) in the disease effect (grey) and in "
          r"rescue beyond what the disease effect predicts (blue), with the "
          r"95th percentile of a permutation null (dashes). \textbf{b} Overlap "
          r"of refractory lists against the overlap expected from effect size, "
          r"with permutation $p$ values not adjusted for multiple comparisons.",
    "S4": r"\textbf{Floors by design, and the designs of published rescue "
          r"claims.} \textbf{a} Median floors (solid) and ceilings (dotted) of "
          r"the four criteria in experiments simulated from the 26 "
          r"neurodevelopmental effect distributions, by units per group "
          r"(disease genes at $p<0.05$). \textbf{b} Units per group in "
          r"published transcriptomic rescue claims (all conditions, not only "
          r"autism), from the cited GEO series where resolvable or otherwise "
          r"from the text.",
    "S5": r"\textbf{The analysis repeated with DESeq2.} Each point is one "
          r"dataset, averaged over the same three splits scored by both "
          r"pipelines; neurodevelopmental datasets (orange) and mouse "
          r"autism-model series (dark red). \textbf{a} Genes passing FDR "
          r"$<0.05$ in the disease contrast of the constructed experiments. "
          r"\textbf{b} Separation among disease genes at $p<0.05$. "
          r"\textbf{c} Floor of the no-longer-significant criterion. "
          r"\textbf{d} Share of genes reaching $p<0.05$ when two halves of "
          r"the same disease group are compared, where 5\% is expected; "
          r"line, identity.",
    "S6": r"\textbf{How the datasets and treatment series were found.} The "
          r"three searches of the Gene Expression Omnibus, with their dates, "
          r"what each step kept and what it excluded, and why.",
    "S7": r"\textbf{The within-group check.} Two random halves of one group, "
          r"where nothing differs, compared as a study would compare two "
          r"groups (40 splits per group). \textbf{a} Share of comparisons "
          r"with at least one gene at FDR $<0.05$, per dataset "
          r"(neurodevelopmental, orange; replication, grey; bars, means), "
          r"with the variance taken from the reference halves of a "
          r"constructed experiment instead of the halves compared, from the "
          r"two halves compared, with a mean-variance trend, and with halves "
          r"balanced for sex; dashed line, 5\%. \textbf{b} The same split "
          r"into comparisons with one to nine such genes (light), as chance "
          r"produces, and with ten or more (dark). \textbf{c} Genomic "
          r"inflation factor per dataset. \textbf{d} The same check with "
          r"DESeq2, edgeR's quasi-likelihood test, voom and limma-trend in R "
          r"and the moderated $t$ test, on the same eight splits per group, "
          r"in the 26 neurodevelopmental datasets and ten mouse series.",
    "S8": r"\textbf{Selection threshold.} \textbf{a} Separation of "
          r"completely rescued from unrescued genes (AUC) by the rescue "
          r"fraction, among genes selected at each threshold, in the 26 "
          r"neurodevelopmental datasets at their largest size; shown where "
          r"most splits gave at least 30 genes (number of datasets in "
          r"brackets); bars, medians; triangles, idiopathic autism; dashed "
          r"line, the pre-specified 0.80. \textbf{b} Median floor of each "
          r"published criterion by selection threshold, among datasets with "
          r"at least 30 selected genes. lfsr, local false sign rate (ashr).",
}


def plain_title(s, n=80):
    """Titles from Europe PMC carry HTML entities and tags; shorten them."""
    s = re.sub(r"<[^>]+>", "", html.unescape(html.unescape(str(s))))
    return esc(s[:n].rstrip()) + (r"\ldots" if len(s) > n else "")


def esc(s):
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("~", r"\~{}"),
                 ("^", r"\^{}"), ("{", r"\{"), ("}", r"\}")):
        s = s.replace(a, b)
    # GEO text is sometimes mis-decoded (micro sign as 'Î¼'); restore it
    for bad in ('Î¼', 'µ', 'μ'):
        s = s.replace(bad, r'$\mu$')
    return s.encode('ascii', 'ignore').decode('ascii')


def fmt(v, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}".replace(",", r"\,")
    if isinstance(v, float):
        return f"{v:.{d}f}"
    return esc(v)


def longtable(caption, cols, spec, rows, label, size=r"\scriptsize"):
    head = " & ".join(rf"\textbf{{{c}}}" for c in cols) + r" \\"
    # paragraph columns set ragged right, not justified
    spec = spec.replace("p{", r">{\raggedright\arraybackslash}p{")
    out = [rf"{{{size}", rf"\begin{{longtable}}{{{spec}}}",
           rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", head,
           r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule",
           r"\endhead", r"\bottomrule", r"\endlastfoot"]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\end{longtable}}", ""]
    return "\n".join(out)


# ------------------------------------------------------- S29 to S37
def _pct(v, d=0):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return f"{100 * v:.{d}f}"


def revision_tables(N):
    """Tables S29-S37: the within-group check, count models, thresholds and
    group sizes, the empirical-Bayes reading, the planning table, autism
    genes, the largest idiopathic cohorts, the readings of real treated
    groups and the SEQC titration mixtures. Each is skipped if its result
    table is missing."""
    parts = []
    # S29 within-group check, per neurodevelopmental dataset
    f = TABDIR / "v3_null_calibration.csv"
    if f.exists():
        t = pd.read_csv(f)
        t = t[t["set"] == "ndd"].sort_values(["category", "gse"])
        rows = [[esc(r.gse), esc(r.category), f"{int(r.k)}",
                 _pct(r.any_fdr), _pct(r.ge10), f"{r.lam:.2f}",
                 "yes" if r.structured else "no"] for r in t.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S29.} The within-group check in the 26 "
            r"neurodevelopmental datasets: two random halves of one group "
            r"compared by the moderated $t$ test with the variance of the two "
            r"halves (40 splits per group; the larger of the two groups' "
            r"values). Units per half; share of comparisons with at least one "
            r"gene at FDR $<0.05$ and with ten or more (\%); median genomic "
            r"inflation factor; and whether the dataset counts as structured "
            r"(more than 5\% of comparisons with ten or more such genes).",
            ["Dataset", "Category", "Units", "Any FDR (\\%)",
             "10 or more (\\%)", "$\\lambda$", "Structured"], "llrrrrl", rows,
            "tab:S29", size=r"\small"))
    # S30 count models on the same splits
    f = TABDIR / "v3_count_checks.csv"
    if f.exists():
        t = pd.read_csv(f)
        name = {"DESeq2": "DESeq2", "edgeR_QL": "edgeR quasi-likelihood",
                "voom": "voom", "limma_trend": "limma-trend",
                "modt": "moderated $t$", "modt_trend": "moderated $t$, trend"}
        rows = []
        for r in t.itertuples():
            k = f"countcheck_{r.species}_{r.method}_hd_datasets_30"
            rows.append([esc(r.species), name.get(r.method, esc(r.method)),
                         f"{int(r.comparisons)}", _pct(r.any_fdr),
                         _pct(r.ge10), _pct(r.p05, 1), f"{r.lam:.2f}",
                         fmt(N.get(k))])
        parts.append(longtable(
            r"\textbf{Table S30.} Two halves of one group, and the disease "
            r"contrasts of constructed experiments, analysed by five tests on "
            r"the same splits (26 human datasets, ten mouse series; eight "
            r"splits per group and eight constructed experiments each). "
            r"Within-group comparisons: share with at least one gene at FDR "
            r"$<0.05$ and with ten or more (\%), median share of genes at "
            r"$p<0.05$ (\%) and median inflation factor. Last column: datasets "
            r"whose disease contrast gave at least 30 genes at FDR $<0.05$ in "
            r"most splits.",
            ["Species", "Test", "Comparisons", "Any FDR", "10 or more",
             "$p<0.05$", "$\\lambda$", "Datasets with 30"], "llrrrrrr",
            rows, "tab:S30", size=r"\small"))
    # S31 thresholds and group sizes
    labs = [("max", "largest"), ("m2", "2"), ("m3", "3"), ("m4", "4"),
            ("m5", "5"), ("m6", "6")]
    gates = [("p05", "$p<0.05$"), ("lfsr10", "lfsr $<0.10$"),
             ("q20", "FDR $<0.20$"), ("q10", "FDR $<0.10$"),
             ("q05", "FDR $<0.05$")]
    rows = []
    for lab, ltxt in labs:
        for gate, gtxt in gates:
            k = f"thr_ndd_{lab}_{gate}"
            if f"{k}_datasets" not in N:
                continue
            rows.append([ltxt, gtxt, fmt(N[f"{k}_datasets"]),
                         fmt(N[f"{k}_with30"]),
                         fmt(N.get(f"{k}_n_genes_median"), 0),
                         fmt(N.get(f"{k}_auc_median"), 2),
                         fmt(N.get(f"{k}_reliable"))] +
                        [_pct(N.get(f"{k}_floor_{r}")) for r in RULES] +
                        [_pct(N.get(f"{k}_ceil_{r}")) for r in RULES])
    if rows:
        parts.append(longtable(
            r"\textbf{Table S31.} Constructed experiments of the 26 "
            r"neurodevelopmental datasets by units per group (each dataset's "
            r"largest, or fixed at two to six where it fits) and selection "
            r"threshold. Datasets; datasets with at least 30 selected genes in "
            r"most splits; median genes selected; median separation (AUC) and "
            r"datasets reaching 0.80 among those with 30 genes; floors (F1 to "
            r"F4) and ceilings (C1 to C4), in \%, of the four criteria in the "
            r"order moved toward healthy, half recovered, no longer "
            r"significant, significant reversal. Six splits per dataset (three "
            r"for the replication datasets) rather than the fifteen of the "
            r"main analysis, so values at a dataset's largest size differ "
            r"slightly from those of Table S8.",
            ["Units", "Threshold", "Datasets", "With 30", "Genes", "AUC",
             "$\\ge$0.80", "F1", "F2", "F3", "F4", "C1", "C2", "C3", "C4"],
            "llrrrrrrrrrrrrr", rows, "tab:S31", size=r"\scriptsize"))
    # S32 the empirical-Bayes share against the calibrated position
    f = TABDIR / "v3_eb_precision.csv"
    if f.exists():
        t = pd.read_csv(f)
        rows = [[f"{r.lo:g}--{r.hi:g}", f"{int(r.n)}", f"{r.sd_pos:.2f}",
                 f"{r.sd_ebk:.2f}", f"{r.mae_pos:.2f}", f"{r.mae_ebk:.2f}"]
                for r in t.itertuples()]
        cov = (f" Leaving one dataset out, 95\\% intervals covered the truth "
               f"in {_pct(N.get('ebval_err_ebk_coverage95'))}\\% of experiments "
               f"for the empirical-Bayes share (median width "
               f"{fmt(N.get('ebval_err_ebk_width95_median'), 2)}) and "
               f"{_pct(N.get('ebval_err_pos_coverage95'))}\\% for the position "
               f"(median width {fmt(N.get('ebval_err_pos_width95_median'), 2)}).")
        parts.append(longtable(
            r"\textbf{Table S32.} Error of the calibrated position and of the "
            r"empirical-Bayes share in experiments with a known fraction of "
            r"genes rescued (0 to 1), by band between floor and ceiling: "
            r"number of experiments, standard deviation and mean absolute "
            r"value of the error." + cov,
            ["Band", "Experiments", "SD, position", "SD, EB",
             "MAE, position", "MAE, EB"], "lrrrrr", rows, "tab:S32",
            size=r"\small"))
    # S33 the planning table
    f = TABDIR / "v3_design_table.csv"
    if f.exists():
        t = pd.read_csv(f)
        t = t[t["category"] == "all"]
        rows = [[f"{int(r.n)}", _pct(r.prevalence), _pct(r.p05_rescued),
                 _pct(r.fdr_rescued), f"{int(r.fdr_lists)}",
                 _pct(r.eb_rescued), f"{int(r.eb_lists)}",
                 _pct(r.g_rescued), f"{int(r.g_lists)}",
                 fmt(float(r.g_list_n), 0)] for r in t.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S33.} Refractory lists in experiments simulated "
            r"from the 26 neurodevelopmental effect distributions, with a known "
            r"share of truly refractory genes: the share of each list that was "
            r"in truth rescued (\%, median over signatures) for the list a "
            r"study would report (rescue fraction below 0.5 among disease "
            r"genes at $p<0.05$, or at FDR $<0.05$) and for the lists of the "
            r"two-state and the graded latent-variable model, each with an "
            r"expected false discovery proportion of 10\%; the number of "
            r"signatures giving a list of at least ten genes; and the median "
            r"size of the graded model's list.",
            ["Units", "Refractory (\\%)", "$p<0.05$ list", "FDR list",
             "Signatures", "Two-state", "Signatures", "Graded",
             "Signatures", "Graded size"],
            "rrrrrrrrrr", rows, "tab:S33", size=r"\small"))
    # S34 autism risk genes and constrained genes
    f = TABDIR / "gene_sets.csv"
    if f.exists():
        t = pd.read_csv(f).sort_values(["category", "gse"])
        rows = [[esc(r.gse), esc(r.category), _pct(r.all_p_big, 1),
                 _pct(r.sfari1_p_big, 1), _pct(r.sfari_any_p_big, 1),
                 _pct(r.constrained_p_big, 1),
                 f"{r.sfari_any_resid_sd_diff:+.3f}",
                 f"{r.constrained_resid_sd_diff:+.3f}"]
                for r in t.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S34.} Genes with a disease effect of at least one "
            r"residual standard deviation (posterior mean probability, \%) "
            r"among all genes, SFARI genes of score 1 and of any score, and "
            r"genes under strong constraint (LOEUF $<0.35$); and the "
            r"difference in residual standard deviation ($\log_2$ scale) "
            r"between SFARI or constrained genes and genes of the same "
            r"expression decile.",
            ["Dataset", "Category", "All", "SFARI 1", "SFARI", "Constrained",
             "SD, SFARI", "SD, constrained"], "llrrrrrr", rows, "tab:S34",
            size=r"\small"))
    # S35 the largest idiopathic autism cohorts
    f = TABDIR / "asd_large.csv"
    if f.exists():
        t = pd.read_csv(f)
        med = t.groupby(["gse", "m"]).median(numeric_only=True).reset_index()
        rows = []
        for r in med.itertuples():
            pe = getattr(r, "p05_psychencode", np.nan)
            rows.append([esc(r.gse), f"{int(r.m)}", fmt(r.p05_n, 0),
                         fmt(r.fdr05_n, 0), _pct(r.p05_same_sign),
                         _pct(r.p05_replicated), _pct(pe),
                         fmt(r.p05_auc, 2), fmt(r.pred_auc_p05, 2),
                         _pct(r.p05_floor_direction), _pct(r.p05_floor_venn)])
        parts.append(longtable(
            r"\textbf{Table S35.} Constructed experiments in the two largest "
            r"open idiopathic autism datasets (GSE102741, prefrontal cortex, 39 "
            r"controls and 13 autism; GSE211154, Purkinje neurons, 19 and 20), "
            r"median over ten splits per size: genes at $p<0.05$ and at FDR "
            r"$<0.05$; share of the $p<0.05$ genes whose effect in all "
            r"remaining samples points the same way (50\% by chance) and that "
            r"reaches $p<0.05$ there; share among the genes PsychENCODE called "
            r"changed in autism cortex in the same direction (7\% of all genes "
            r"are such genes); separation observed and predicted from the "
            r"reference groups; and two floors (\%).",
            ["Dataset", "Units", "$p<0.05$", "FDR", "Same sign", "Replicated",
             "PsychENCODE", "AUC", "Predicted", "Floor, moved",
             "Floor, n.s."], "lrrrrrrrrrr", rows, "tab:S35",
            size=r"\scriptsize"))
    # S36 empirical-Bayes readings of real treated groups
    f = TABDIR / "v3_eb_readings.csv"
    if f.exists():
        t = pd.read_csv(f)
        kind_lab = {"positive": "complete", "negative": "none",
                    "treatment": "treatment"}
        rows = []
        for r in t.itertuples():
            lo, hi = getattr(r, "eb_lo95", np.nan), getattr(r, "eb_hi95",
                                                              np.nan)
            iv = (f"{max(lo, -9.99):.2f} to {min(hi, 9.99):.2f}"
                  if np.isfinite(lo) else "--")
            rows.append([esc(r.key), kind_lab.get(r.kind, esc(r.kind)),
                         f"{int(r.n_H)}/{int(r.n_D)}/{int(r.n_T)}",
                         f"{r.pi_ebk:.2f}", iv, f"{r.tau_ebk:.1f}",
                         f"{int(r.ebk_list_n)}", fmt(r.position, 2),
                         fmt(r.band, 2)])
        parts.append(longtable(
            r"\textbf{Table S36.} The empirical-Bayes reading of every real "
            r"control (truth: complete or no rescue) and treatment experiment: "
            r"units per group (healthy/disease/treated); estimated share of "
            r"genes rescued, with extra treated-group variance profiled, and "
            r"its 95\% interval from validation experiments of the same band; "
            r"the extra variance of the treated group (in units of the "
            r"variance of its mean; large values mean the treated group "
            r"differs from both reference groups for reasons other than "
            r"rescue); the size of the refractory list at an expected false "
            r"discovery proportion of 10\%; and, for comparison, the "
            r"calibrated position and its band.",
            ["Experiment", "Truth", "Units", "Share", "95\\% interval",
             "Extra variance", "Refractory list", "Position", "Band"],
            "llrrrrrrr", rows, "tab:S36", size=r"\scriptsize"))
    # S37 graded rescue of known extent: the SEQC titration mixtures
    f = TABDIR / "v3_seqc_mixtures.csv"
    if f.exists():
        t = pd.read_csv(f)
        plat = {"ILM": "Illumina", "LIF": "SOLiD"}
        rows = [[esc(r.mixture), plat.get(r.platform, esc(r.platform)),
                 f"{int(r.n)}", f"{int(r.experiments)}",
                 f"{r.truth_mean:.2f}", _pct(r.truth_half),
                 f"{r.position:.2f}", _pct(r.pos_cover), f"{r.pi_ebk:.2f}",
                 _pct(r.ebk_cover), _pct(r.flag), f"{int(r.ebk_lists)}",
                 _pct(r.ebk_list_wrong, 1), _pct(r.naive_list_wrong, 1)]
                for r in t.itertuples()]
        mix = (f" A share of {fmt(N.get('seqc_phi_C_median'), 2)} of mixture "
               f"C's reads came from A (nominal 0.75) and "
               f"{fmt(N.get('seqc_phi_D_median'), 2)} of D's (0.25): A carries "
               f"{fmt(N.get('seqc_mrna_ratio_C_median'), 2)} (from C) and "
               f"{fmt(N.get('seqc_mrna_ratio_D_median'), 2)} (from D) times "
               f"as much mRNA per unit of total RNA as B.")
        parts.append(longtable(
            r"\textbf{Table S37.} The SEQC titration mixtures read as rescue "
            r"experiments: healthy group, Universal Human Reference RNA (A); "
            r"disease group, Human Brain Reference RNA (B); treated group, "
            r"mixture C (3 parts A to 1 of B) or D (1 to 3), so that every "
            r"gene is partly rescued by an amount known from the design "
            r"(Section S11). Units per group (three to five libraries from "
            r"one site, or six from two sites, three each); experiments; "
            r"truth: mean rescue fraction of genes with a disease effect of at "
            r"least one residual standard deviation, and the share of them "
            r"that recovered at least half of it (\%); median calibrated "
            r"position and empirical-Bayes share (extra treated-group variance "
            r"profiled), each with the share of experiments whose 95\% "
            r"interval, from validation experiments of the same band, covered "
            r"the mean rescue fraction (\%); experiments with an extra "
            r"variance of at least 8 (\%); experiments with an "
            r"empirical-Bayes refractory list; and, for that list and the list "
            r"a study would report (rescue fraction below 0.5 among disease "
            r"genes at $p<0.05$), the share of all listed genes that in truth "
            r"recovered at least half (\%)." + mix,
            ["Mixture", "Platform", "Units", "Experiments", "Truth",
             "Half (\\%)", "Position", "Covered (\\%)", "EB share",
             "Covered (\\%)", "Extra variance (\\%)", "EB lists",
             "EB list wrong (\\%)", "Study list wrong (\\%)"],
            "llrrrrrrrrrrrr", rows, "tab:S37", size=r"\scriptsize"))
    return parts


# ------------------------------------------------------- S38 to S44
def ml_tables(N):
    """Tables S38-S44 of the machine-learning revision: the Bayes limit, the
    learning diagnostics, the resolvable fraction, the deconvolution check,
    the graded model's validation, selective reading and per-gene
    calibration. Each is skipped if its result table is missing."""
    parts = []
    # S38 the Bayes limit by effect class
    f = TABDIR / "v3_bayes_bins.csv"
    if f.exists():
        t = pd.read_csv(f)
        lab = {0.0: "below 0.25", 0.25: "0.25 to 0.75", 0.75: "0.75 to 1.25",
               1.25: "1.25 to 1.75", 1.75: "1.75 or more"}
        rows = [[f"{int(r.n)}", lab.get(r.bin_lo, f"{r.bin_lo:g}"),
                 f"{r.mean_abs_delta:.2f}", f"{r.bound:.3f}",
                 f"{r.oracle:.3f}", f"{r.ratio:.3f}"]
                for r in t.itertuples()]
        extra = (f" Across the {N.get('bayes_datasets', 159)} datasets "
                 "(medians over datasets, disease genes at $p<0.05$, at the "
                 "design of the classifier comparison): rescue fraction "
                 f"{fmt(N.get('bayes_rho_median'), 3)} observed and "
                 f"{fmt(N.get('bayes_ratio_sim_median'), 3)} simulated; "
                 "boosted trees "
                 f"{fmt(N.get('bayes_boosted_trees_median'), 3)}; the most "
                 "powerful test with each gene's effect known "
                 f"{fmt(N.get('bayes_oracle_median'), 3)}; observed against "
                 "simulated rescue fraction $r="
                 f"{fmt(N.get('bayes_obs_vs_sim_r'), 2)}$.")
        parts.append(longtable(
            r"\textbf{Table S38.} The Bayes limit of a gene-level call by true "
            r"effect, in experiments simulated from the effect distributions "
            r"of the 159 datasets of the classifier comparison, among disease "
            r"genes at $p<0.05$ (medians over datasets): units per group; "
            r"class of true absolute effect (residual standard deviations) "
            r"and its mean; the closed form $\Phi(|\delta|\sqrt{n/3})$ "
            r"averaged over the genes of the class; the AUC of the most "
            r"powerful test with each gene's effect known; and the AUC of the "
            r"rescue fraction (Section S12)." + extra,
            ["Units", "True effect", "Mean", "Closed form", "Best test",
             "Rescue fraction"], "rlrrrr", rows, "tab:S38",
            size=r"\small"))
    # S39 learning diagnostics: transfer and learning curve
    f1, f2 = TABDIR / "ml_transfer.csv", TABDIR / "ml_learning_curve.csv"
    if f1.exists() and f2.exists():
        t = pd.read_csv(f2)
        s = t.groupby("n_train")[["auc_median", "rho_median",
                                  "gain_median"]].median().reset_index()
        rows = [[f"{int(r.n_train)}", f"{r.auc_median:.3f}",
                 f"{r.rho_median:.3f}", f"{r.gain_median:+.3f}"]
                for r in s.itertuples()]
        extra = (" Transfer: boosted trees trained only on the 134 datasets "
                 "of other conditions scored the neurodevelopmental datasets "
                 f"at a median AUC of {fmt(N.get('mltransfer_other_median'), 3)}"
                 ", and trained on the other neurodevelopmental datasets at "
                 f"{fmt(N.get('mltransfer_ndd_median'), 3)} (rescue fraction "
                 f"{fmt(N.get('mltransfer_rho_median'), 3)}).")
        parts.append(longtable(
            r"\textbf{Table S39.} Learning curve of the gene-level classifier: "
            r"boosted trees trained on a given number of datasets and scored "
            r"on 30 held-out datasets, five repeats with different held-out "
            r"and training sets (medians over repeats of the median over "
            r"held-out datasets): AUC of the model, of the rescue fraction on "
            r"the same genes, and the gain." + extra,
            ["Training datasets", "Boosted trees", "Rescue fraction", "Gain"],
            "rrrr", rows, "tab:S39", size=r"\small"))
    # S40 the resolvable fraction by dataset and units per group
    f = TABDIR / "v3_resolvable.csv"
    if f.exists():
        t = pd.read_csv(f)
        w = t.pivot_table(index=["category", "gse"], columns="n",
                          values="resolvable").reset_index()
        sizes = [3, 4, 6, 8, 12, 24, 48]
        rows = [[esc(r["gse"]), esc(r["category"])] +
                [_pct(r[m], 1) for m in sizes] for _, r in w.iterrows()]
        parts.append(longtable(
            r"\textbf{Table S40.} The resolvable fraction of each "
            r"neurodevelopmental dataset: the share of genes (\%) whose true "
            r"effect, under the distribution deconvolved from all of the "
            r"dataset's samples, is large enough for the most powerful test "
            r"to call their rescue with an AUC of at least 0.80, by units per "
            r"group ($|\delta|\ge0.84\sqrt{3/n}$; Section S12).",
            ["Dataset", "Category"] + [f"{m}" for m in sizes],
            "ll" + "r" * len(sizes), rows, "tab:S40", size=r"\small"))
    # S41 the deconvolution check in idiopathic autism
    f = TABDIR / "v3_shrinkage.csv"
    if f.exists():
        t = pd.read_csv(f)
        rows = [[esc(r.gse), f"{r.spike_size:g}", _pct(r.spike, 1),
                 _pct(r.true_ge1, 2), _pct(r.est_ge1, 2), _pct(r.true_r12, 1),
                 _pct(r.est_r12, 1)] for r in t.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S41.} Would deconvolution have found large effects "
            r"in idiopathic autism? Data simulated with each idiopathic "
            r"dataset's group sizes, variance prior and estimated effect "
            r"distribution, with a known share of genes given an effect of 1 "
            r"or 1.5 residual standard deviations (half up, half down); the "
            r"distribution re-estimated from the simulated effects exactly as "
            r"from the real ones (means of three simulations): true and "
            r"estimated share of genes with an effect of at least one "
            r"residual standard deviation, and true and estimated resolvable "
            r"fraction at twelve units per group (\%).",
            ["Dataset", "Spike (SD)", "Spiked (\\%)", "True $\\ge$1",
             "Estimated $\\ge$1", "True, 12", "Estimated, 12"], "lrrrrrr",
            rows, "tab:S41", size=r"\small"))
    # S42 the graded model against the two-state model and the position
    f = TABDIR / "v3_graded_validation.csv"
    if f.exists():
        t = pd.read_csv(f)
        rows = [[esc(r.kind), f"{r.truth:g}", f"{int(r.n)}",
                 fmt(r.graded_median, 2), fmt(r.graded_mae, 2),
                 fmt(r.twostate_median, 2), fmt(r.twostate_mae, 2),
                 fmt(r.position_median, 2), fmt(r.position_mae, 2),
                 fmt(r.tau_flag, 3)] for r in t.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S42.} The graded latent-variable model in labelled "
            r"experiments from the held-out halves of 68 datasets: mosaic "
            r"rescue (each gene rescued or not, a share $\pi$ rescued) and "
            r"graded rescue (every gene recovering the fraction $\rho$). "
            r"Experiments; median estimate and mean absolute error of the "
            r"mean rescue fraction (graded model), of the rescued share "
            r"(two-state model) and of the calibrated position of the "
            r"published shares, each against the truth; and the share of "
            r"experiments whose extra treated-group variance exceeded the fit "
            r"rule's threshold.",
            ["Rescue", "Truth", "Experiments", "Graded", "MAE", "Two-state",
             "MAE", "Position", "MAE", "Flagged"], "lrrrrrrrrr", rows,
            "tab:S42", size=r"\small"))
    # S43 selective reading
    f = TABDIR / "selective_summary.csv"
    if f.exists():
        t = pd.read_csv(f)
        t = t[t["scope"].isin(["all", "answered", "abstained"])]
        rows = [[esc(r.set), esc(r.estimator), esc(r.scope), f"{int(r.n)}",
                 _pct(r.share), _pct(r.coverage), fmt(r.mae, 3),
                 fmt(r.width, 2)] for r in t.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S43.} Selective reading. For each set of "
            r"experiments with a known truth and each estimator: experiments "
            r"with an interval; their share; coverage of the 95\% "
            r"band-conditional conformal interval (\%); mean absolute error; "
            r"and median interval width, for all experiments, those answered "
            r"(both the power and the fit rule passed; intervals calibrated on "
            r"answered validation experiments) and those abstained. Validation "
            r"experiments leave one dataset out.",
            ["Set", "Estimator", "Scope", "n", "Share (\\%)",
             "Coverage (\\%)", "MAE", "Width"], "lllrrrrr", rows, "tab:S43",
            size=r"\scriptsize"))
    # S44 per-gene calibration
    f = TABDIR / "selective_calibration.csv"
    if f.exists():
        t = pd.read_csv(f)
        rows = [[esc(r.model), f"{r.bin / 10:.1f} to {(r.bin + 1) / 10:.1f}",
                 f"{int(r.n)}", f"{r.mean_p:.3f}", f"{r.obs:.3f}"]
                for r in t.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S44.} Calibration of the per-gene probability of "
            r"recovering at least half of the disease effect, pooled over the "
            r"mosaic labelled experiments with a share between 0 and 1 "
            r"(disease genes at $p<0.05$): model; bin of the predicted "
            r"probability; genes; mean predicted probability; observed share "
            r"rescued. Expected calibration error: graded model "
            f"{fmt(N.get('calib_ece_graded'), 3)}, two-state model "
            f"{fmt(N.get('calib_ece_two_state'), 3)}.",
            ["Model", "Predicted", "Genes", "Mean predicted", "Observed"],
            "llrrr", rows, "tab:S44", size=r"\small"))
    return parts


# ------------------------------------------------------------------ S2
def synthetic_check():
    """The null construction on data with known effects (as test_sham2)."""
    from sham2 import STATS, oracle_auc, run_series

    def synth(G, n, dz, rng):
        H = rng.normal(0, 1, (G, n))
        D = rng.normal(0, 1, (G, n)) + dz[:, None]
        cols = [f"h{i}" for i in range(n)] + [f"d{i}" for i in range(n)]
        st = pd.DataFrame({"arm": ["H"] * n + ["D"] * n}, index=cols)
        return pd.DataFrame(np.hstack([H, D]), columns=cols), st

    rng = np.random.default_rng(11)
    rows = []
    for name, dz, seed in (
            ("no disease effect", np.zeros(6000), 1),
            ("every gene 3 SD", np.full(6000, 3.0), 2),
            ("heavy-tailed effects", np.abs(rng.standard_t(4, 6000)) * 0.8,
             3)):
        lx, st = synth(6000, 8, dz, rng)
        res = run_series(lx, st, n_splits=10, seed=seed)
        a = res[res["gene_set"] == "all"].groupby("stat")["auc"].mean()
        row = {"scenario": name}
        row.update({s: float(a.get(s, np.nan)) for s in STATS})
        row["ceiling"] = (oracle_auc(dz, m=4) if dz.any() else 0.5)
        rows.append(row)
    return pd.DataFrame(rows)


MA_TITLE = (r"Machine learning from experiments with known outcomes for "
            r"reading transcriptomic rescue in autism and related "
            r"neurodevelopmental conditions")
NARGAB_TITLE = (r"Transcriptomic rescue experiments in neurodevelopmental "
                r"disorders cannot yet identify which genes resist therapy")


def main(ma=False):
    N = {k: v["value"] for k, v in
         json.loads((TABDIR / "v3_numbers.json").read_text()).items()}
    sheets = {}
    parts = [r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=16mm,landscape]{geometry}
\usepackage{booktabs,longtable,graphicx,array}
\usepackage{lmodern}
\usepackage[T1]{fontenc}
\usepackage{caption}
\captionsetup{labelformat=empty,justification=raggedright,singlelinecheck=false}
\setlength{\parindent}{0pt}
\pagestyle{plain}
\begin{document}
\begin{center}
{\Large\textbf{HEADING}}\\[2mm]
{\large TITLE}\\[3mm]
\end{center}
Every table is generated from the analysis output by
\texttt{src/make\_supplementary\_v3.py}; the scripts that produce the
underlying files, and a record of every number quoted in the main text with
its source table, are in the software repository.
\vspace{3mm}
""".replace("HEADING", "Additional file 1: Supplementary tables and "
            "figures" if ma
            else "Supplementary Data").replace(
                "TITLE", MA_TITLE if ma else NARGAB_TITLE)]

    # S1 curation
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    rows = [[esc(r.gse), esc(r.decision), esc(r.disorder), esc(r.model),
             esc(str(r.contrast)[:48]), f"{int(r.n_H)}/{int(r.n_D)}",
             esc(r.reason)] for r in cur.itertuples()]
    parts.append(longtable(
        r"\textbf{Table S1.} The 66 human series returned by the "
        r"neurodevelopmental-disorder query that met the automatic design "
        r"rule, with the manual curation decision. Kept series have a "
        r"contrast that is a neurodevelopmental disorder, or a causal gene or "
        r"copy-number variant, in human neural cells or tissue or in the "
        r"pluripotent cells used to model them.",
        ["Series", "Decision", "Disorder", "Model", "Contrast", "$n_H/n_D$",
         "Reason or note"],
        "lllp{3.6cm}p{4.2cm}lp{6.2cm}", rows, "tab:S1"))

    # S2 synthetic
    syn = synthetic_check()
    syn.to_csv(TABDIR / "synthetic_null_check.csv", index=False)
    cols = ["ratio", "eb_ratio", "signed_tau", "z_tau", "nearest_arm",
            "ceiling"]
    rows = [[esc(r["scenario"])] + [fmt(r[c]) for c in cols]
            for _, r in syn.iterrows()]
    parts.append(longtable(
        r"\textbf{Table S2.} The symmetric null construction on synthetic "
        r"data (6\,000 genes, 8 units per arm, so 4 per null arm; 10 random "
        r"splits). With no disease effect every statistic sits at 0.5. With "
        r"an identical large effect in every gene the rescue fraction and the "
        r"statistics that do not divide separate completely, whereas the "
        r"shrunk fraction does not, because a prior fitted to identical "
        r"effects pulls every gene to the same value. No statistic exceeds "
        r"the ceiling computed with the true means.",
        ["Scenario", "Rescue fraction", "Shrunk fraction",
         "Treatment effect", "Standardised effect", "Nearest arm",
         "Ceiling"], "lrrrrrr", rows, "tab:S2"))

    # S3 sensitivity
    rows = [
        ["Datasets", fmt(N["all_series"]), fmt(N["qc_series"])],
        ["of which neurodevelopmental", fmt(N["ndd_kept"]),
         fmt(N["qc_ndd_series"])],
        ["Median AUC, rescue fraction, all genes",
         fmt(N["all_auc_ratio_median"]), fmt(N["qc_all_auc_ratio_median"])],
        ["Median AUC, neurodevelopmental", fmt(N["ndd_auc_ratio_median"]),
         fmt(N["qc_ndd_auc_ratio_median"])],
        ["Predicted vs observed AUC, Pearson r",
         fmt(N["all_pred_ratio_r"][0]), fmt(N["qc_pred_ratio_r"])],
        ["Predicted vs observed AUC, mean absolute error",
         fmt(N["all_pred_ratio_mae"]), fmt(N["qc_pred_ratio_mae"])],
        ["Range of AUC over FDR-passing genes",
         f"{N['all_gated_auc_range'][0]:.3f}--{N['all_gated_auc_range'][1]:.3f}",
         f"{N['qc_gated_auc_range'][0]:.3f}--{N['qc_gated_auc_range'][1]:.3f}"],
    ] + [[f"Median floor, {RULE_NAME[r]}, neurodevelopmental",
          fmt(N[f"ndd_cr_p05_{r}_floor_med"]),
          fmt(N[f"qc_ndd_cr_p05_{r}_floor_med"])]
         for r in ("direction", "ratio", "venn", "reversal")]
    parts.append(longtable(
        r"\textbf{Table S3.} Main results with all datasets and without the "
        f"{N['structured_flagged']} datasets "
        r"in which random halves of the same arm differed at $p<0.05$ for "
        r"more than 10\% of genes, indicating structure within an arm. "
        + (("Datasets with inverted separation over FDR-passing genes ("
            + ", ".join(N["gated_inverted_series"]) + ") are "
            + ("all among the excluded." if N["gated_inverted_structured"]
               else "not all among the excluded."))
           if N["gated_inverted_series"] else
           r"No dataset whose FDR-passing genes were reported (at least 30 "
           r"in most splits) showed inverted separation."),
        ["Quantity", "All datasets", "Excluding structured"], "lrr", rows,
        "tab:S3", size=r"\small"))

    # S4 pooled estimands
    rows = []
    for tag, lab in (("ndd", "neurodevelopmental"), ("corpus", "other")):
        f = TABDIR / f"pooled_validation_{tag}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        for _, r in t.iterrows():
            rows.append([lab, esc(r["truth"]),
                         ESTIMAND_NAME.get(r["estimand"], esc(r["estimand"])),
                         fmt(float(r["true_value"]), 1),
                         fmt(float(r["mean_estimate"])), fmt(float(r["bias"])),
                         fmt(float(r["coverage_95"]), 2), fmt(int(r["n"]))])
    parts.append(longtable(
        r"\textbf{Table S4.} Pooled estimands on null experiments with at "
        r"least three units per arm and at least 100 genes passing the "
        r"disease filter (" + f"{N['pooled_ndd_series']} neurodevelopmental "
        f"and {N['pooled_corpus_series']} other datasets" + r"). Slopes: "
        r"one minus the slope of the residual on the disease effect, naive and "
        r"corrected for the shared arm and for noise in the disease effect. "
        r"$\pi$: fraction of genes whose residual lies within one residual SD "
        r"of zero, naive, by moment correction and by deconvolution. "
        r"Coverage of 95\% intervals from resampling units within arms.",
        ["Datasets", "Truth", "Estimand", "True value", "Mean estimate",
         "Bias", "Coverage", "Experiments"], "lllrrrrr", rows, "tab:S4",
        size=r"\small"))

    # S5 other datasets
    # a level may be the literal word "None" (unstimulated cells); keep it
    flow = pd.read_csv(LOGS / "corpus_flow.csv", keep_default_na=False,
                       na_values=[""])
    flow = flow[flow["status"] == "included"]
    res = pd.read_csv(TABDIR / "corpus_results.csv")
    keep = set(cur.loc[cur["decision"] == "include", "gse"])
    shared = set()
    for s in cur.loc[cur["decision"] == "include",
                     "shares_samples_with_general_corpus"].dropna():
        shared |= {x for x in str(s).split(",") if x}
    res = res[(res["status"] == "ok") & ~res["gse"].isin(keep | shared)]
    t = flow.merge(res[["gse", "n_DE", "emp_ratio", "pred_ratio"]], on="gse")
    rows = [[esc(r.gse), esc(r.kind), esc(str(r.field)[:22]),
             esc(str(r.control)[:30]), esc(str(r.case)[:34]),
             f"{int(r.n_H)}/{int(r.n_D)}", fmt(int(r.n_DE)),
             fmt(float(r.emp_ratio)), fmt(float(r.pred_ratio))]
            for r in t.sort_values("gse").itertuples()]
    parts.append(longtable(
        rf"\textbf{{Table S5.}} The {len(t)} other two-group human datasets. "
        r"Disease genes: FDR $<0.05$ in the full dataset. AUC: separation by "
        r"the rescue fraction over all genes in the null experiments, observed "
        r"and predicted from the healthy and disease arms alone.",
        ["Series", "Contrast kind", "Field", "Control level",
         "Other level", "$n_H/n_D$", "Disease genes", "AUC observed",
         "AUC predicted"], "lllp{4cm}p{4.6cm}rrrr", rows, "tab:S5"))

    # S6 cohort shares
    c = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    rows = [[STUDY_NAME.get(r.study, esc(r.study)),
             GATE_NAME.get(r.gate, esc(r.gate)), RULE_NAME.get(r.rule, r.rule),
             fmt(r.n_gated, 0) if pd.notna(r.n_gated) else "--",
             fmt(r.floor), fmt(r.observed), fmt(r.ceiling), fmt(r.position)]
            for r in c.itertuples()]
    parts.append(longtable(
        r"\textbf{Table S6.} Every share in the cohort: disease genes selected "
        r"at $p<0.05$ or FDR $<0.05$; floor and ceiling predicted "
        r"from the healthy and disease arms at the study's design; observed "
        r"share with the real therapy; calibrated position where the band "
        r"exceeds 0.05.",
        ["Study", "Selection", "Rule", "Disease genes", "Floor", "Observed",
         "Ceiling", "Position"], "lllrrrrr", rows, "tab:S6"))

    # S7 survey check
    chk = pd.read_csv(TABDIR / "survey_precision_check.csv")
    rows = [[esc(r.pmcid), plain_title(r.title), esc(r.genuine_claim),
             esc(r.note)] for r in chk.itertuples()]
    parts.append(longtable(
        r"\textbf{Table S7.} Thirty papers drawn at random from the 149 in "
        r"which the rules detected a quantitative gene-level rescue claim, "
        r"each read in full.",
        ["PMCID", "Title", "Genuine claim", "Note"],
        "lp{9cm}lp{8cm}", rows, "tab:S7"))

    # S8 NDD datasets
    nd = pd.read_csv(TABDIR / "v3_ndd_corpus.csv").merge(
        cur[["gse", "category"]], on="gse", how="left")
    rows = [[esc(r.gse), esc(r.category), esc(r.disorder), esc(r.model),
             f"{int(r.n_H)}/{int(r.n_D)}", fmt(int(r.m)), fmt(int(r.n_DE)),
             fmt(float(r.G_median_abs_mu), 2), fmt(float(r.emp_ratio)),
             fmt(float(r.pred_ratio)), fmt(float(r.oracle))]
            for r in nd.sort_values(["category", "disorder"]).itertuples()]
    parts.append(longtable(
        r"\textbf{Table S8.} The 26 neurodevelopmental datasets. $m$: units "
        r"per arm in the null experiments. Median $|\mu|$: median true "
        r"standardised disease effect after deconvolution. AUC: separation by "
        r"the rescue fraction over all genes, observed, predicted and the "
        r"ceiling with true means known.",
        ["Series", "Category", "Disorder", "Model", "$n_H/n_D$", "$m$",
         "Disease genes", r"Median $|\mu|$", "AUC observed",
         "AUC predicted", "Ceiling"],
        "llp{3.4cm}p{3.6cm}rrrrrrr", rows, "tab:S8"))

    # S9 graded versus mixture rescue (simulation)
    pr = pd.read_csv(TABDIR / "partial_rescue.csv")
    rules = ("direction", "ratio", "venn", "reversal")
    eb = "pi_ebk" in pr.columns
    gr = "rho_bar" in pr.columns
    rows = [[esc(r.model), fmt(float(r.rho), 2)] +
            [fmt(float(getattr(r, f"{x}_pos")), 3) for x in rules] +
            [fmt(float(N[f"partial_{r.model}_rho{float(r.rho):g}_mean"]), 3)]
            + ([fmt(float(r.pi_ebk), 3)] if eb else [])
            + ([fmt(float(r.rho_bar), 3)] if gr else [])
            for r in pr.itertuples()]
    parts.append(longtable(
        r"\textbf{Table S9.} Median calibrated position over the 26 "
        r"neurodevelopmental effect distributions at four units per arm, "
        r"by criterion, when a fraction of genes is completely rescued and the "
        r"rest not at all (mixture) or when every gene recovers the same "
        r"fraction of its disease effect (graded). Average: the median over "
        r"distributions of the position averaged over the four criteria, as "
        r"used for the treatment experiments; it differs slightly from the "
        r"mean of the four medians."
        + (r" EB share: the median empirical-Bayes share of genes rescued in "
           r"the same simulated experiments (two-state model, extra "
           r"treated-group variance profiled; Section S11)." if eb else "")
        + (r" Graded: the median mean rescue fraction of the graded "
           r"latent-variable model (Section S13)." if gr else ""),
        ["Model", "True fraction", "Moved toward healthy",
         "Half or more recovered", "No longer significant",
         "Significant reversal", "Average"] + (["EB share"] if eb else [])
        + (["Graded"] if gr else []),
        "lrrrrrr" + ("r" if eb else "") + ("r" if gr else ""), rows,
        "tab:S9", size=r"\small"))

    # S10 prediction on disjoint samples
    ip = pd.read_csv(TABDIR / "independent_prediction.csv")
    set_name = {"ndd": "neurodevelopmental", "general": "replication"}
    rows = [[esc(r.gse), set_name.get(r.set, esc(r.set)), fmt(int(r.m)),
             fmt(float(r.pred)), fmt(float(r.emp))] for r in ip.itertuples()]
    parts.append(longtable(
        r"\textbf{Table S10.} Prediction tested on samples it was not derived "
        r"from: in each of 34 datasets with at least eight units per arm, the "
        r"effect distribution was estimated from one random half of the "
        r"samples and the null experiments were built from the other half "
        r"(eight partitions, averaged). $m$: units per arm in the null "
        r"experiments.",
        ["Series", "Set", "$m$", "Predicted AUC", "Observed AUC"],
        "llrrr", rows, "tab:S10", size=r"\small"))

    if ma:
        # S11 treatment series screened for the cohort
        tc = pd.read_csv(TABDIR / "asd_treatment_curation.csv")
        rows = [[esc(r.gse), esc(r.model), esc(r.intervention),
                 esc(r.decision), esc(r.reason)] for r in tc.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S11.} Treatment series in models of "
            r"autism-associated conditions screened for the cohort: GEO "
            r"series with a healthy, an untreated and a treated group of at "
            r"least three independent animals or lines each and deposited "
            r"counts were included (\texttt{src/find\_asd\_treatments.py}).",
            ["Series", "Model", "Intervention", "Decision", "Reason or note"],
            "lp{5cm}p{4.6cm}lp{8.4cm}", rows, "tab:S11"))

        # S12 replication of refractory lists between independent experiments
        def perm_p(v, n=1000):
            return f"$<${1 / n:g}" if float(v) == 0 else fmt(float(v), 2)

        rows = []
        sma = pd.read_csv(TABDIR / "replication.csv")
        for r in sma.itertuples():
            rows.append(["SMA", esc(r.pair), "FDR $<0.05$",
                         fmt(int(r.genes_disease_in_both)),
                         fmt(float(r.disease_signature_spearman)),
                         f"{r.excess_residual_spearman:.3f} ({r.excess_null_95pct:.3f})",
                         f"{r.refractory_jaccard:.3f} ({r.jaccard_null_mean:.3f})",
                         perm_p(r.jaccard_excess_p)])
        asd = pd.read_csv(TABDIR / "replication_asd.csv")
        for r in asd.itertuples():
            rows.append(["autism model", esc(r.pair), "$p<0.05$",
                         fmt(int(r.genes_disease_in_both)),
                         fmt(float(r.disease_signature_spearman)),
                         f"{r.excess_residual_spearman:.3f} ({r.excess_null_95pct:.3f})",
                         f"{r.refractory_jaccard:.3f} ({r.jaccard_null_mean:.3f})",
                         perm_p(r.jaccard_excess_p)])
        parts.append(longtable(
            r"\textbf{Table S12.} Agreement between independent treatment "
            r"experiments in the same model and tissue. Disease effect: "
            r"Spearman correlation of the disease effect over shared genes "
            r"(positive control). Rescue beyond effect: Spearman correlation "
            r"of rescue after removing what the disease effect predicts, over "
            r"genes selected in both series, with the 95th percentile of its "
            r"permutation null in parentheses. Refractory lists: Jaccard "
            r"overlap of genes with rescue fraction below 0.5, with the "
            r"overlap expected from effect size in parentheses and a "
            r"permutation $p$ value (not adjusted for the nine comparisons).",
            ["Disorder", "Pair", "Disease genes", "Genes in both",
             "Disease effect", "Rescue beyond effect", "Refractory lists",
             "$p$"], "lp{6.4cm}lrrrrr", rows, "tab:S12", size=r"\small"))

        # S13 counts against counts per million
        nc = pd.read_csv(TABDIR / "normalisation_check.csv")
        rows = [[STUDY_NAME.get(r.study, esc(r.study)),
                 fmt(100 * r.fdr_counts, 1), fmt(100 * r.fdr_cpm, 1),
                 fmt(r.auc_p05_counts), fmt(r.auc_p05_cpm),
                 fmt(r.floor_venn_counts), fmt(r.floor_venn_cpm),
                 fmt(r.position_counts, 2), fmt(r.position_cpm, 2)]
                for r in nc.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S13.} Each treatment experiment with raw counts "
            r"analysed from its counts and from the same counts converted to "
            r"counts per million, as for the series that deposited only "
            r"normalised values (simulations of 20\,000 genes). FDR genes: "
            r"percentage at FDR $<0.05$; AUC among disease genes at $p<0.05$; "
            r"floor of the no-longer-significant criterion; calibrated "
            r"position averaged over criteria.",
            ["Experiment", "FDR, counts", "FDR, CPM", "AUC, counts",
             "AUC, CPM", "Floor, counts", "Floor, CPM", "Position, counts",
             "Position, CPM"], "p{5.2cm}rrrrrrrr", rows, "tab:S13",
            size=r"\small"))

        # S14 floors and ceilings under the selection rules studies use
        sr = pd.read_csv(TABDIR / "v3_selection_rules.csv")
        SRNAME = {"p05": r"$p<0.05$",
                  "p05_fc15": r"$p<0.05$, $\ge 1.5$-fold",
                  "p05_fc2": r"$p<0.05$, $\ge 2$-fold",
                  "fdr05": r"FDR $<0.05$",
                  "fdr05_fc15": r"FDR $<0.05$, $\ge 1.5$-fold",
                  "fdr10": r"FDR $<0.10$"}
        order = ["p05", "p05_fc15", "p05_fc2", "fdr05", "fdr05_fc15", "fdr10"]
        sr = sr.set_index("rule").loc[[r for r in order if r in
                                       set(sr["rule"])]].reset_index()
        rows = [[SRNAME.get(r.rule, esc(r.rule)), f"{int(r.datasets)}",
                 f"{r.genes_median:.0f}",
                 fmt(100 * r.direction_floor, 0), fmt(100 * r.ratio_floor, 0),
                 fmt(100 * r.venn_floor, 0), fmt(100 * r.reversal_floor, 0),
                 fmt(100 * r.direction_ceil, 0), fmt(100 * r.venn_ceil, 0),
                 fmt(r.auc_median)] for r in sr.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S14.} Floors, ceilings and separation under the "
            r"gene-selection rules used in the literature, in the constructed "
            r"experiments of the 26 neurodevelopmental datasets, over the "
            r"datasets in which the rule selected at least 30 genes. Floors "
            r"and ceilings are median percentages of selected genes called "
            r"rescued when the treated group is untreated or healthy; AUC is "
            r"the median separation of the two among the selected genes.",
            ["Selection rule", "Datasets", "Genes", "Floor, dir.",
             "Floor, half", "Floor, n.s.", "Floor, rev.", "Ceil., dir.",
             "Ceil., n.s.", "AUC"], "lrrrrrrrrr", rows, "tab:S14",
            size=r"\small"))

        # S15 coverage of the calibrated-position intervals
        cv = pd.read_csv(TABDIR / "v3_interval_coverage.csv")
        rows = [[esc(r.bin), f"{int(r.n)}", f"{int(r.datasets)}",
                 fmt(100 * r.cover90, 1), fmt(100 * r.cover95, 1),
                 fmt(100 * r.cover99, 1), fmt(r.width95, 2)]
                for r in cv.itertuples()]
        rows.append([r"\textbf{all}", f"{int(cv['n'].sum())}",
                     f"{int(N['coverage_lodo_datasets'])}",
                     fmt(100 * N["coverage_lodo_90"], 1),
                     fmt(100 * N["coverage_lodo_95"], 1),
                     fmt(100 * N["coverage_lodo_99"], 1), "--"])
        parts.append(longtable(
            r"\textbf{Table S15.} Coverage of the empirical intervals for the "
            r"calibrated position, measured by leaving out one dataset at a "
            r"time: every validation experiment of a dataset is scored against "
            r"an interval built only from the errors of the other datasets. "
            r"Rows are bands between floor and ceiling. Width is the median "
            r"width of the 95\% interval, on the scale from no (0) to complete "
            r"(1) rescue.",
            ["Band", "Experiments", "Datasets", "90\\%", "95\\%", "99\\%",
             "Width, 95\\%"], "lrrrrrr", rows, "tab:S15", size=r"\small"))

        # S16 the real-data control experiments
        from analyse_v3 import EXCLUDED_CONTROLS
        rc = pd.read_csv(TABDIR / "real_controls.csv")
        rows = [[esc(r.description), esc(r.series),
                 ("excluded" if r.key in EXCLUDED_CONTROLS else
                  "complete" if r.kind == "positive" else "none"),
                 f"{int(r.n_H)}/{int(r.n_D)}/{int(r.n_T)}",
                 f"{int(r.n_p05)}",
                 fmt(r.band, 2),
                 "--" if pd.isna(r.position) else fmt(r.position, 2),
                 "--" if pd.isna(r.lo95) else
                 f"{fmt(max(r.lo95, 0.0), 2)}, {fmt(min(r.hi95, 1.0), 2)}"]
                for r in rc.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S16.} The 39 control experiments whose treated "
            r"group is a real, separately handled group of known status, and "
            r"one excluded (wild-type neurons given topotecan, which inhibits "
            r"the product of that series' disease gene and so reproduces part "
            r"of the condition; Additional file~2, Section~S8). "
            r"Truth: whether every disease gene is corrected (complete) or "
            r"none is (none). Reference groups, analysis and intervals are "
            r"those of the treatment experiments; the interval is truncated "
            r"to the 0--1 range it estimates, and no position is given where "
            r"the band between floor and ceiling was below 0.05.",
            ["Control group", "Series", "Truth", "$n_H/n_D/n_T$",
             "Disease genes", "Band", "Position", "95\\% interval"],
            "p{5.0cm}llrrrrl", rows, "tab:S16", size=r"\small"))

        # S17, S18: the cohort tables (generated by make_tables_v3.py --ma)
        ct = ROOT / "paper" / "molecular_autism" / "supp_table_cohort.tex"
        if ct.exists():
            parts.append(r"\clearpage")
            parts.append(ct.read_text(encoding="utf-8"))

        # S19 the hand check of the survey coding
        sc = pd.read_csv(TABDIR / "survey_code_check.csv")

        def yn(v):
            return "--" if pd.isna(v) else ("yes" if bool(v) else "no")
        rows = [[esc(r.pmcid), yn(r.selection_ok), yn(r.fc_ok),
                 esc(r.criterion_manual),
                 esc("" if pd.isna(r.note) else str(r.note)[:90])]
                for r in sc.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S19.} Forty-five surveyed papers whose "
            r"automatically coded selection rule and rescue criterion were "
            r"checked by hand against the full text (Additional file 2, "
            r"Section S6). Threshold and fold change: whether the coded "
            r"selection threshold and fold-change cut-off were correct (--, "
            r"not checked). Criterion: the criterion read by hand. This check "
            r"of the coding is distinct from the check of detection "
            r"precision in Table S7.",
            ["PMCID", "Threshold", "Fold change", "Criterion", "Note"],
            "lllp{4.2cm}p{11cm}", rows, "tab:S19", size=r"\small"))

        # S20 dataset reconciliation
        fl = pd.read_csv(TABDIR / "v3_dataset_flow.csv")
        rows = [[esc(r.stage), f"{int(r.datasets)}", esc(r.note)]
                for r in fl.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S20.} How every count of datasets in the paper "
            r"follows from one curated set of 160 human series. The "
            r"treatment experiments, the mouse constructed experiments and "
            r"the real-data controls are separate collections, counted "
            r"separately.",
            ["Analysis", "Datasets", "Note"], "lrp{14cm}", rows, "tab:S20",
            size=r"\small"))

        # S21 trained classifiers, by dataset
        ml = pd.read_csv(TABDIR / "ml_calls_by_dataset.csv")
        nd_ids = set(cur.loc[cur["decision"] == "include", "gse"])
        rows = [[esc(r.gse),
                 "neurodevelopmental" if r.gse in nd_ids else "replication",
                 fmt(r.rho), fmt(r.logistic), fmt(getattr(r, "_4")),
                 fmt(getattr(r, "_5"))]
                for r in ml.sort_values("gse").itertuples()]
        parts.append(longtable(
            r"\textbf{Table S21.} Trained classifiers against the rescue "
            r"fraction, by dataset: area under the curve separating the same "
            r"disease genes ($p<0.05$) between the complete-rescue and "
            r"no-rescue experiments, each model scored on datasets it was "
            r"not trained on (grouped ten-fold cross-validation over "
            r"datasets). With labels shuffled within each dataset the "
            r"pipeline scored a median of " +
            f"{N['mlcalls_permuted_median']:.3f}.",
            ["Series", "Set", "Rescue fraction", "Logistic",
             "Boosted trees", "Neural network"], "llrrrr", rows, "tab:S21",
            size=r"\small"))

        # S22 DESeq2 against the moderated t test, constructed experiments
        dsr = []
        for tag, lab in (("human", "human"), ("mouse", "mouse")):
            f = TABDIR / f"v3_deseq2_{tag}.csv"
            if f.exists():
                dsr.append(pd.read_csv(f).assign(species=lab))
        if dsr:
            ds = pd.concat(dsr, ignore_index=True)

            def pair(r, a, b, d=2, pct=False):
                x, y = getattr(r, a), getattr(r, b)
                if pct:
                    x, y = 100 * x, 100 * y
                f_ = (lambda v: "--" if pd.isna(v) else f"{v:.{d}f}")
                return f"{f_(x)} / {f_(y)}"
            rows = [[STUDY_NAME.get(r.dataset, esc(r.dataset)), r.species,
                     f"{int(round(r.m))}",
                     pair(r, "t_n_fdr05", "deseq2_n_fdr05", 0),
                     pair(r, "t_auc_p05", "deseq2_auc_p05"),
                     pair(r, "t_auc_fdr05", "deseq2_auc_fdr05"),
                     pair(r, "t_p05_direction_n", "deseq2_p05_direction_n"),
                     pair(r, "t_p05_venn_n", "deseq2_p05_venn_n"),
                     pair(r, "t_null_dd_p05", "deseq2_null_dd_p05", 1, True)]
                    for r in ds.itertuples()]
            parts.append(longtable(
                r"\textbf{Table S22.} The constructed experiments scored by "
                r"the moderated $t$ test and by DESeq2 on the same splits and "
                r"genes (three splits per dataset; moderated $t$ / DESeq2). "
                r"FDR genes: genes passing FDR $<0.05$ in the disease "
                r"contrast. AUC: separation of the rescue fraction between the "
                r"complete-rescue and no-rescue experiments among disease "
                r"genes at $p<0.05$ or FDR $<0.05$ (--, fewer than 30 genes). "
                r"Floors: share of disease genes at $p<0.05$ called moved "
                r"toward healthy or no longer significant when the treated "
                r"group is untreated. Null: percentage of all genes at "
                r"$p<0.05$ when two halves of the disease group are compared, "
                r"where 5\% is expected.",
                ["Dataset", "Species", "$m$", "FDR genes", "AUC, $p<0.05$",
                 "AUC, FDR", "Floor, moved", "Floor, n.s.", "Null, \\%"],
                "p{4.4cm}lrlllllr", rows, "tab:S22", size=r"\footnotesize"))

        # S23 DESeq2 in the treatment experiments
        f = TABDIR / "v3_deseq2_cohort.csv"
        if f.exists():
            dc = pd.read_csv(f)
            rows = []
            for r in dc.itertuples():
                row = [STUDY_NAME.get(r.study, esc(r.study)),
                       f"{100 * r.t_frac_fdr:.1f} / "
                       f"{100 * r.deseq2_frac_fdr:.1f}"]
                for rule in ("direction", "ratio", "venn", "reversal"):
                    a = getattr(r, f"t_p05_{rule}")
                    b = getattr(r, f"deseq2_p05_{rule}")
                    row.append("--" if pd.isna(a) or pd.isna(b) else
                               f"{a:.2f} / {b:.2f}")
                rows.append(row)
            parts.append(longtable(
                r"\textbf{Table S23.} The treatment experiments that deposited "
                r"raw counts, analysed by the moderated $t$ test and by DESeq2 "
                r"(moderated $t$ / DESeq2). FDR genes: percentage of genes "
                r"passing FDR $<0.05$ between the untreated and healthy groups. "
                r"Shares: disease genes ($p<0.05$) called rescued by the real "
                r"treatment under each criterion.",
                ["Experiment", "FDR genes, \\%", "Moved toward",
                 "Half recovered", "No longer sig.", "Sig. reversal"],
                "p{6.4cm}lllll", rows, "tab:S23", size=r"\small"))

        # S24 the cohort read with an FDR rule
        f = TABDIR / "v3_cohort_fdr_rule.csv"
        if f.exists():
            fr = pd.read_csv(f)
            fr = fr[fr["n_fdr05"] >= 30]
            rows = [[STUDY_NAME.get(r.study, esc(r.study)),
                     fmt(int(r.n_fdr05)),
                     f"{r.floor_p05:.2f}, {r.ceiling_p05:.2f}",
                     f"{r.floor_fdr05:.2f}, {r.ceiling_fdr05:.2f}",
                     fmt(r.position_p05, 2), fmt(r.position_fdr05, 2)]
                    for r in fr.itertuples()]
            parts.append(longtable(
                r"\textbf{Table S24.} Treatment experiments in which at least "
                r"30 genes passed FDR $<0.05$, read with disease genes "
                r"selected at $p<0.05$ (as in the main text) and at FDR "
                r"$<0.05$. Floor and ceiling averaged over the four criteria; "
                r"position likewise. The validation intervals were built at "
                r"$p<0.05$, so only positions are given for the FDR rule.",
                ["Experiment", "FDR genes", "Floor, ceiling ($p<0.05$)",
                 "Floor, ceiling (FDR)", "Position ($p<0.05$)",
                 "Position (FDR)"], "p{6.4cm}rllrr", rows, "tab:S24",
                size=r"\small"))

        # S25 the constructed experiments in mouse brain
        mn = pd.read_csv(TABDIR / "mouse_nulls.csv")
        rows = [[STUDY_NAME.get(r.study, esc(r.study)), esc(r.series),
                 f"{int(r.m)}", fmt(r.auc_p05), fmt(r.pred_auc_p05),
                 f"{100 * r.p05_direction_n:.0f}",
                 f"{100 * r.p05_ratio_n:.0f}",
                 f"{100 * r.p05_venn_n:.0f}",
                 f"{100 * r.p05_reversal_n:.0f}"]
                for r in mn.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S25.} Constructed experiments inside the mouse "
            r"treatment series (healthy and untreated groups split in half, "
            r"15 splits). AUC among disease genes at $p<0.05$, observed and "
            r"predicted from the healthy and disease groups alone; floors (\%) "
            r"of the four criteria.",
            ["Series", "GEO", "$m$", "AUC", "AUC, predicted",
             "Floor, moved", "Floor, half", "Floor, n.s.", "Floor, rev."],
            "p{5.8cm}lrrrrrrr", rows, "tab:S25", size=r"\small"))

        # S26 the published studies re-read against their own floors
        t1 = pd.read_csv(TABDIR / "table1_rereads.csv")
        rows = [[esc(r.arm), f"{int(r.n_p05)}",
                 fmt(r.obs_p05_direction, 2), fmt(r.obs_p05_ratio, 2),
                 fmt(r.obs_p05_venn, 2), fmt(r.obs_p05_reversal, 2),
                 fmt(r.emp_pos_p05_mean, 2)]
                for r in t1.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S26.} \textit{MECP2} duplication syndrome neurons "
            r"(antisense oligonucleotide study, Zenodo 11637510) re-read "
            r"against the floor and ceiling measured by its own untreated "
            r"patient and control lines, all against the scramble-treated "
            r"lines. Shares of disease genes ($p<0.05$) called rescued by each "
            r"criterion; position averaged over the criteria (0, the patient "
            r"lines without oligonucleotide; 1, the control lines without "
            r"oligonucleotide). The \textit{Syngap1} and \textit{MECP2} T158M "
            r"studies are in Tables S17 and S18; the \textit{Nexmif} design is "
            r"in Additional file 2, Section S5.",
            ["Arm", "Disease genes", "Moved toward", "Half recovered",
             "No longer sig.", "Sig. reversal", "Position"],
            "p{5cm}rrrrrr", rows, "tab:S26", size=r"\small"))

        # S27 refractory lists: correction, power
        rp = pd.read_csv(TABDIR / "refractory_pairs.csv")
        rows = [[esc(r.pair), "same" if r.same_treatment else "different",
                 f"{int(r.shared_disease_genes)}",
                 f"{int(r.refractory_a)}/{int(r.refractory_b)}",
                 f"{r.jaccard:.2f} ({r.null_mean:.2f})", f"{r.z:.2f}",
                 f"{r.p:.3f}", f"{r.p_holm:.3f}",
                 f"{r.min_detectable_core:.2f}"]
                for r in rp.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S27.} Refractory-list overlap in the six pairs of "
            r"autism-model experiments: Jaccard overlap with the overlap "
            r"expected from effect size in parentheses, its standardised "
            r"excess ($z$), the permutation $p$ value and its Holm adjustment "
            r"over the six pairs, and the smallest shared refractory core "
            r"(as a fraction of the smaller list) detectable with 80\% power.",
            ["Pair", "Treatment", "Shared genes", "Refractory", "Jaccard",
             "$z$", "$p$", "Holm $p$", "Detectable core"],
            "p{6cm}lrrlrrrr", rows, "tab:S27", size=r"\small"))

        # S28 how much of a refractory list is in truth rescued
        fd = pd.read_csv(TABDIR / "v3_refractory_fdp.csv")
        rows = [[GATE_NAME.get(r.gate, esc(r.gate)), f"{int(r.n)}",
                 f"{r.prevalence:.1f}", f"{r.fdp:.2f}",
                 f"{r.sensitivity:.2f}"] for r in fd.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S28.} Simulated refractory lists (rescue fraction "
            r"below 0.5) when a known fraction of disease genes is truly "
            r"refractory and the rest completely rescued, from the 26 "
            r"neurodevelopmental effect distributions: false-discovery "
            r"proportion (share of the list in truth rescued) and "
            r"sensitivity, by selection rule and units per group.",
            ["Selection", "Units per group", "Refractory fraction",
             "False-discovery proportion", "Sensitivity"], "lrrrr", rows,
            "tab:S28", size=r"\small"))

        parts.extend(revision_tables(N))
        parts.extend(ml_tables(N))

        # supplementary figures
        for k, cap in FIGS_S.items():
            parts.append(r"\clearpage" "\n" r"\begin{center}" "\n"
                         rf"\includegraphics[width=17cm]{{Fig/Fig{k}.pdf}}"
                         "\n" r"\end{center}" "\n"
                         rf"\noindent\textbf{{Figure {k}.}} {cap}" "\n")

    parts.append(r"\end{document}")
    text = "\n".join(parts)
    out = OUT
    if ma:
        for a, b in (("per null arm", "per null group"),
                     ("per arm", "per group"), ("same arm", "same group"),
                     ("an arm", "a group"), ("Nearest arm", "Nearest group"),
                     ("shared arm", "shared group"),
                     ("within arms", "within groups"),
                     ("disease arms", "disease groups"),
                     ("each arm", "each group"), ("-healthy arm",
                                                  "-healthy group")):
            text = text.replace(a, b)
        out = ROOT / "paper" / "molecular_autism" / "additional_file_1.tex"
        sheets = {
            "S1 curation": cur,
            "S2 synthetic null": syn,
            "S3 sensitivity": pd.DataFrame(
                [dict(quantity=k, value=json.dumps(N[k])) for k in N
                 if k.startswith(("qc_", "structured_", "gated_inverted",
                                  "nosignal_"))]),
            "S4 pooled": pd.concat(
                [pd.read_csv(TABDIR / f"pooled_validation_{s}.csv")
                 .assign(datasets=lab) for s, lab in
                 (("ndd", "neurodevelopmental"), ("corpus", "replication"))]),
            "S5 replication sets": t,
            "S6 cohort shares": c,
            "S7 survey check": chk,
            "S8 NDD datasets": nd,
            "S9 graded rescue": pr,
            "S10 disjoint samples": ip,
            "S11 treatment screening": pd.read_csv(
                TABDIR / "asd_treatment_curation.csv"),
            "S12 replication": pd.concat(
                [pd.read_csv(TABDIR / "replication.csv").assign(set="SMA"),
                 pd.read_csv(TABDIR / "replication_asd.csv")
                 .assign(set="autism model")]),
            "S13 counts vs CPM": pd.read_csv(
                TABDIR / "normalisation_check.csv"),
            "S14 selection rules": pd.read_csv(
                TABDIR / "selection_rules.csv"),
            "S15 interval coverage": pd.read_csv(
                TABDIR / "v3_interval_coverage.csv"),
            "S16 real controls": pd.read_csv(TABDIR / "real_controls.csv"),
            "S17-S18 cohort": pd.read_csv(TABDIR / "cohort_predicted.csv"),
            "S19 survey coding check": sc,
            "S20 dataset flow": pd.read_csv(TABDIR / "v3_dataset_flow.csv"),
            "S21 trained classifiers": pd.read_csv(
                TABDIR / "ml_calls_by_dataset.csv"),
            "S25 mouse constructed": pd.read_csv(TABDIR / "mouse_nulls.csv"),
            "S26 published re-reads": pd.read_csv(
                TABDIR / "table1_rereads.csv"),
            "S27 refractory pairs": pd.read_csv(
                TABDIR / "refractory_pairs.csv"),
            "S28 refractory FDP": pd.read_csv(
                TABDIR / "v3_refractory_fdp.csv"),
            **{name: pd.read_csv(TABDIR / fn) for name, fn in (
                ("S29 within-group check", "v3_null_calibration.csv"),
                ("S30 count models", "v3_count_checks.csv"),
                ("S31 thresholds and sizes", "v3_thresholds.csv"),
                ("S32 EB precision", "v3_eb_precision.csv"),
                ("S33 planning table", "v3_design_table.csv"),
                ("S34 autism genes", "gene_sets.csv"),
                ("S35 largest ASD cohorts", "asd_large.csv"),
                ("S36 EB readings", "v3_eb_readings.csv"),
                ("S37 SEQC mixtures", "v3_seqc_mixtures.csv"),
                ("S38 Bayes limit", "v3_bayes_bins.csv"),
                ("S39 learning curve", "ml_learning_curve.csv"),
                ("S39 transfer", "ml_transfer.csv"),
                ("S40 resolvable fraction", "v3_resolvable.csv"),
                ("S41 deconvolution check", "v3_shrinkage.csv"),
                ("S42 graded model", "v3_graded_validation.csv"),
                ("S43 selective reading", "selective_summary.csv"),
                ("S44 per-gene calibration", "selective_calibration.csv"),
                ("Data SEQC experiments", "v3_seqc_experiments.csv"),
                ("Data SEQC mixing", "seqc_mixing.csv"),
                ("Data Bayes limit", "bayes_limit.csv"),
                ("Data graded labelled", "graded_validation_raw.csv"),
                ("Data selective labelled", "selective_validation.csv"),
                ("Data selective real", "selective_real.csv"),
                ("Data selective SEQC", "selective_seqc.csv"))
               if (TABDIR / fn).exists()},
            # per-experiment records behind the tables and Additional file 2
            "Data cohort readings": pd.read_csv(
                TABDIR / "v3_cohort_robustness.csv"),
            "Data control separation": pd.read_csv(
                TABDIR / "real_controls_auc.csv"),
            "Data survey coding": pd.read_csv(TABDIR / "survey_coding.csv"),
            "Data classifiers by split": pd.read_csv(
                TABDIR / "ml_calls.csv"),
            "Data learned intervals": pd.read_csv(
                TABDIR / "ml_intervals.csv"),
            "Data posterior": pd.read_csv(
                TABDIR / "posterior_validation.csv"),
            "Data own NB model": pd.read_csv(TABDIR / "stress_counts.csv"),
            "Data donor clustering": pd.read_csv(
                TABDIR / "stress_donor.csv"),
        }
        for name, fname in (("S22 DESeq2 constructed", None),
                            ("S23 DESeq2 cohort", "v3_deseq2_cohort.csv"),
                            ("S24 cohort FDR rule",
                             "v3_cohort_fdr_rule.csv"),
                            ("Data DESeq2 human splits", "deseq2_human.csv"),
                            ("Data DESeq2 mouse splits", "deseq2_mouse.csv")):
            if fname is None:
                fs = [TABDIR / f"v3_deseq2_{t}.csv" for t in ("human",
                                                              "mouse")]
                if any(f_.exists() for f_ in fs):
                    sheets[name] = pd.concat(
                        [pd.read_csv(f_).assign(species=t) for f_, t in
                         zip(fs, ("human", "mouse")) if f_.exists()])
            elif (TABDIR / fname).exists():
                sheets[name] = pd.read_csv(TABDIR / fname)
        xl = ROOT / "paper" / "molecular_autism" / "additional_file_3.xlsx"
        with pd.ExcelWriter(xl) as w:
            for name, df in sheets.items():
                df.to_excel(w, sheet_name=name[:31], index=False)
        print(f"written -> {xl}")
    out.write_text(text, encoding="utf-8")
    print(f"written -> {out}")
    print(syn.round(3).to_string(index=False))


if __name__ == "__main__":
    main(ma="--ma" in sys.argv)
