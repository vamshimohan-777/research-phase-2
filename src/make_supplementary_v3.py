"""Supplementary Data for the manuscript, generated from the result tables.

    python make_supplementary_v3.py  ->  paper/nargab/supplementary.tex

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


MA_TITLE = (r"Transcriptomic rescue experiments in autism and related "
            r"neurodevelopmental conditions cannot yet identify which genes "
            r"resist treatment: a known-truth reanalysis of public datasets")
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
""".replace("HEADING", "Additional file 1: Supplementary tables" if ma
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
        r"more than 10\% of genes, indicating structure within an arm. The "
        r"four datasets with inverted separation over FDR-passing genes ("
        + ", ".join(N["gated_inverted_series"]) +
        r") are all among the excluded.",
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
    rows = [[esc(r.model), fmt(float(r.rho), 2)] +
            [fmt(float(getattr(r, f"{x}_pos")), 3) for x in rules] +
            [fmt(float(N[f"partial_{r.model}_rho{float(r.rho):g}_mean"]), 3)]
            for r in pr.itertuples()]
    parts.append(longtable(
        r"\textbf{Table S9.} Median calibrated position over the 26 "
        r"neurodevelopmental effect distributions at four units per arm, "
        r"by criterion, when a fraction of genes is completely rescued and the "
        r"rest not at all (mixture) or when every gene recovers the same "
        r"fraction of its disease effect (graded). Average: the median over "
        r"distributions of the position averaged over the four criteria, as "
        r"used for the treatment experiments; it differs slightly from the "
        r"mean of the four medians.",
        ["Model", "True fraction", "Moved toward healthy",
         "Half or more recovered", "No longer significant",
         "Significant reversal", "Average"], "lrrrrrr", rows, "tab:S9",
        size=r"\small"))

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
        rc = pd.read_csv(TABDIR / "real_controls.csv")
        rows = [[esc(r.description), esc(r.series),
                 "complete" if r.kind == "positive" else "none",
                 f"{int(r.n_H)}/{int(r.n_D)}/{int(r.n_T)}",
                 f"{int(r.n_p05)}",
                 fmt(r.band, 2),
                 "--" if pd.isna(r.position) else fmt(r.position, 2),
                 "--" if pd.isna(r.lo95) else
                 f"{fmt(max(r.lo95, 0.0), 2)}, {fmt(min(r.hi95, 1.0), 2)}"]
                for r in rc.itertuples()]
        parts.append(longtable(
            r"\textbf{Table S16.} The 40 control experiments whose treated "
            r"group is a real, separately handled group of known status. "
            r"Truth: whether every disease gene is corrected (complete) or "
            r"none is (none). Reference groups, analysis and intervals are "
            r"those of the treatment experiments; the interval is truncated "
            r"to the 0--1 range it estimates, and no position is given where "
            r"the band between floor and ceiling was below 0.05.",
            ["Control group", "Series", "Truth", "$n_H/n_D/n_T$",
             "Disease genes", "Band", "Position", "95\\% interval"],
            "p{5.0cm}llrrrrl", rows, "tab:S16", size=r"\small"))

        # narrative moved out of the main text, kept with its tables
        supp_text = ROOT / "paper" / "molecular_autism" / "ma_supp_text.tex"
        if supp_text.exists():
            parts.append(supp_text.read_text(encoding="utf-8"))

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
            "S23 trained models": pd.read_csv(
                TABDIR / "ml_calls_by_dataset.csv"),
            "S24 learned intervals": pd.read_csv(TABDIR / "ml_intervals.csv"),
            "S25 posterior": pd.read_csv(
                TABDIR / "posterior_validation.csv"),
            "S26 count model": pd.read_csv(TABDIR / "stress_counts.csv"),
            "S27 donor clustering": pd.read_csv(TABDIR / "stress_donor.csv"),
            "S28 mouse nulls": pd.read_csv(TABDIR / "mouse_nulls.csv"),
            "S29 dataset flow": pd.read_csv(TABDIR / "v3_dataset_flow.csv"),
            "S17 control separation": pd.read_csv(
                TABDIR / "real_controls_auc.csv"),
            "S18 survey coding": pd.read_csv(TABDIR / "survey_coding.csv"),
            "S19 refractory pairs": pd.read_csv(
                TABDIR / "refractory_pairs.csv"),
            "S20 refractory FDP": pd.read_csv(
                TABDIR / "v3_refractory_fdp.csv"),
            "S21 cohort readings": pd.read_csv(
                TABDIR / "v3_cohort_robustness.csv"),
            "S22 published re-reads": pd.read_csv(
                TABDIR / "table1_rereads.csv"),
        }
        xl = ROOT / "paper" / "molecular_autism" / "additional_file_2.xlsx"
        with pd.ExcelWriter(xl) as w:
            for name, df in sheets.items():
                df.to_excel(w, sheet_name=name[:31], index=False)
        print(f"written -> {xl}")
    out.write_text(text, encoding="utf-8")
    print(f"written -> {out}")
    print(syn.round(3).to_string(index=False))


if __name__ == "__main__":
    main(ma="--ma" in sys.argv)
