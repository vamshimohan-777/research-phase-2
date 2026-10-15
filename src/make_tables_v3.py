"""Write the cohort table of the manuscript from the result tables.

Generated rather than typed, so every entry matches cohort_predicted.csv,
v3_cohort_positions.csv and cohort_pooled.csv exactly.

    python make_tables_v3.py        ->  paper/nargab/_table_cohort.tex
    python make_tables_v3.py --ma   ->  paper/molecular_autism/supp_table_cohort.tex

For Molecular Autism the two cohort tables are Additional file 1, Tables
S17 and S18 (the main text shows the same experiments as Figure 5); they
carry the share of genes passing FDR < 0.05 under both the moderated t test
and DESeq2 where raw counts were deposited.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from config import ROOT, TABDIR

ROWS = [
    ("fxs_ra", "GSE201672", "Fragile X, brain", "retinoic acid"),
    ("dravet_cx", "GSE171191", "Dravet, cortex", r"\textit{Scn1a} reactivation"),
    ("dravet_hip", "GSE171191", "Dravet, hippocampus",
     r"\textit{Scn1a} reactivation"),
    ("top1_topotecan", "GSE79951", r"\textit{Top1} knockout, neurons",
     "topotecan (negative control)"),
    ("sma_nusinersen", "GSE206400", "SMA, spinal cord", "nusinersen"),
    ("sma_ms023", "GSE206400", "SMA, spinal cord", "MS023"),
    ("sma_cdna", "GSE207181", "SMA, spinal cord", r"\textit{Smn1} cDNA"),
    ("sma_hiti", "GSE207181", "SMA, spinal cord", "genome editing (HITI)"),
    ("sma_harmine", "GSE150510", "SMA, skeletal muscle", "harmine"),
    ("sma_organoid", "GSE290979", "SMA, human organoids",
     "antisense morpholino"),
]

HEAD = r"""\begin{table*}[t]
\centering
\caption{\textbf{Treatment experiments in neurodevelopmental and
neuromuscular disease models.} $n_H$, $n_D$, $n_T$: animals (patient lines
for the organoid series) in the healthy, disease and treated arms. FDR
genes: share of genes differing between disease and healthy at false
discovery rate $<0.05$. AUC: predicted separation of completely rescued from
unrescued genes by the rescue fraction over all genes at the study's design,
with the ceiling for known means in parentheses. Position: the reported
shares placed between their predicted floor (0) and ceiling (1), averaged
over the four criteria, with a 95\% interval from validation experiments of
similar band width. Slope: corrected pooled slope, computable where at least
100 genes pass the disease filter; its resampling interval is not shown
because it undercovers at these sizes. The organoid series was analysed for
resolution only, because its treated-arm annotations conflict in GEO.}
\label{tab:cohort}
\footnotesize
\resizebox{\textwidth}{!}{%
\begin{tabular}{llllrrrr}
\toprule
\textbf{Series} & \textbf{Disorder, tissue} & \textbf{Intervention} &
$n_H/n_D/n_T$ & \textbf{FDR genes} & \textbf{AUC} & \textbf{Position} &
\textbf{Slope} \\
\midrule
"""

TAIL = r"""\bottomrule
\end{tabular}}
\end{table*}
"""

# Molecular Autism: the autism-model experiments, grouped; the SMA reference
# experiments are in Additional file 1. Too wide for the 13 cm text block, so
# the table is set landscape.
MA_GROUPS = [
    ("Autism-associated syndromes", [
        ("rtt_aav_cx", "GSE300534", r"Rett (\textit{Mecp2}-null), cortex",
         r"AAV9 \textit{MECP2} gene therapy"),
        ("rtt_aav_hip", "GSE300534", r"Rett (\textit{Mecp2}-null), hippoc.",
         r"AAV9 \textit{MECP2} gene therapy"),
        ("rtt_ngf", "GSE260963", r"Rett (\textit{Mecp2}-null), cortex",
         "recombinant NGF"),
        ("dup_rescue", "GSE71229", r"\textit{MECP2} duplication, hippocampus",
         "transgene excision"),
        ("dup_aso4", "GSE71233", r"\textit{MECP2} duplication, hippocampus",
         r"\textit{MECP2} ASO, 4 weeks"),
        ("dup_aso8", "GSE71234", r"\textit{MECP2} duplication, hippocampus",
         r"\textit{MECP2} ASO, 8 weeks"),
        ("dup_aso", "GSE151222", r"\textit{MECP2} dup. (humanised), hippoc.",
         r"\textit{MECP2} ASO, 2 weeks"),
        ("shank3_unc", "GSE155291", r"\textit{Shank3} deficiency, PFC",
         "UNC0642"),
        ("shank3_cbd", "GSE295664", r"\textit{Shank3} knockout, hippocampus",
         "cannabidiol"),
        ("fxs_ra", "GSE201672", "Fragile X, brain", "retinoic acid"),
        ("fxs_cbd", "GSE295664", "Fragile X, hippocampus", "cannabidiol"),
        ("fxs_nutlin", "GSE198403", "Fragile X, hippocampus", "Nutlin-3"),
        ("fxs_il17", "GSE287731", "Fragile X, cerebellum",
         "IL-17A induction"),
        ("fxs_rimonabant", "GSE285032", "Fragile X, synaptoneurosomes",
         "rimonabant"),
        ("dravet_cx", "GSE171191", "Dravet, cortex",
         r"\textit{Scn1a} reactivation"),
        ("dravet_hip", "GSE171191", "Dravet, hippocampus",
         r"\textit{Scn1a} reactivation"),
        ("syngap1_ttk21", "GSE252400", r"\textit{Syngap1}$^{+/-}$, hippocampus",
         "CSP-TTK21"),
        ("arid1b_fluox", "GSE189653", r"\textit{Arid1b}$^{+/-}$, whole brain",
         "early fluoxetine"),
    ]),
    ("Idiopathic and environmental models", [
        ("btbr_asiv", "GSE271821", "BTBR, PFC", "astragaloside IV"),
        ("mia_plx_hpc_f", "GSE307181", "MIA, hippocampus, female",
         "PLX5622"),
        ("mia_plx_hpc_m", "GSE307181", "MIA, hippocampus, male", "PLX5622"),
        ("mia_plx_pfc_f", "GSE307181", "MIA, PFC, female", "PLX5622"),
        ("mia_plx_pfc_m", "GSE307181", "MIA, PFC, male", "PLX5622"),
        ("vpa_notch", "GSE293296", "prenatal valproate, forebrain",
         r"\textit{Notch1/2} deletion"),
    ]),
    ("Related neurodevelopmental condition", [
        ("ds_lam_cx", "GSE252135", "Down syndrome (Ts65Dn), cortex",
         "lamivudine"),
        ("ds_lam_hip", "GSE252135", "Down syndrome (Ts65Dn), hippoc.",
         "lamivudine"),
    ]),
    ("Negative control", [
        ("top1_topotecan", "GSE79951", r"\textit{Top1} loss, neurons",
         "topotecan"),
    ]),
]

MA_GROUPS_HUMAN = [
    ("Autism-associated syndromes, human cells", [
        ("rtt_t158m_e2ko", "GSE268177", r"Rett (\textit{MECP2} T158M), neurons",
         r"\textit{MECP2} exon 2 deletion"),
        ("cdkl5_abe1", "GSE325168", r"\textit{CDKL5} R550*, neurons, batch 1",
         "adenine base editing"),
        ("cdkl5_abe2", "GSE325168", r"\textit{CDKL5} R550*, neurons, batch 2",
         "adenine base editing"),
        ("tsc2_eft508", "GSE277844", r"\textit{TSC2}-null, neural progenitors",
         "eFT-508"),
        ("tsc1_rapa", "GSE239412", r"\textit{TSC1}-null, neural progenitors",
         "rapamycin"),
        ("kdm5c_wnt16", "GSE211063", r"\textit{KDM5C} mutant, neurons, day 16",
         "Wnt inhibition"),
        ("kdm5c_wnt32", "GSE211063", r"\textit{KDM5C} mutant, neurons, day 32",
         "Wnt inhibition"),
    ]),
]

MA_HEAD = r"""\begin{longtable}{p{5.6cm}p{4.2cm}lrrrrll}
\caption{CAPTION}\label{LABEL}\\
\toprule
 & & & & FDR genes & AUC, disease & Floor, & Position & \\
Model, tissue & Intervention & Series & $n_H/n_D/n_T$ & t / DESeq2 &
(all) genes & ceiling & (95\% interval) & Reading \\
\midrule
\endhead
"""

MA_TAIL = r"""\bottomrule
\end{longtable}
\vspace{-2mm}
{\footnotesize FOOT}
\vspace{4mm}
"""

MA_FOOT_COMMON = (
    r"FDR genes: percentage of genes differing between untreated and "
    r"healthy at a false discovery rate below 0.05, by the moderated $t$ test "
    r"used throughout and by DESeq2 where raw counts were deposited (--, "
    r"normalised values only). AUC: predicted area under the receiver "
    r"operating characteristic curve for separating rescued from unrescued "
    r"genes at the study's design, among disease genes at $p<0.05$ and over "
    r"all genes. Position: reported shares placed between floor (0) and "
    r"ceiling (1), averaged over the four criteria, with a 95\% interval from "
    r"validation experiments, truncated to the 0--1 range it estimates; --, "
    r"band between floor and ceiling below 0.05. Floor, ceiling: share of "
    r"disease genes an untreated and a completely rescued group would be "
    r"credited with, averaged over the four criteria. Reading: excludes no "
    r"rescue, excludes complete rescue, neither, or uninformative where the "
    r"band is below 0.25. $\dagger$, the comparison is confounded by the "
    r"processing of one group or by the use of single clonal lines.")

MA_TABLES = [
    (r"\textbf{Table S17.} Treatment experiments in mouse models of "
     r"autism-associated conditions, read against their own floors and "
     r"ceilings (the rows of Figure 5).",
     "tab:S17", MA_GROUPS,
     r"$n_H/n_D/n_T$: animals in the healthy, untreated and treated groups. "
     + MA_FOOT_COMMON +
     r" SMA reference experiments: Table S6. ASO, "
     r"antisense oligonucleotide; CSP-TTK21, p300/CBP activator; IL-17A, "
     r"interleukin 17A induced by poly(I:C); MIA, maternal immune activation; "
     r"NGF, nerve growth factor; PFC, prefrontal cortex; PLX5622, CSF1R "
     r"inhibitor; rimonabant, CB1 antagonist; UNC0642, EHMT1/2 inhibitor."),
    (r"\textbf{Table S18.} Treatment experiments in human cell models of "
     r"autism-associated conditions.", "tab:S18", MA_GROUPS_HUMAN,
     r"$n_H/n_D/n_T$: replicate cultures of the isogenic control, the mutant "
     r"and the treated or corrected mutant line. " + MA_FOOT_COMMON +
     r" eFT-508, MNK1/2 inhibitor."),
]


def num(v, signed=True):
    s = f"{v:.2f}"
    return f"${s}$" if (signed and v < 0) else s


def rows(names=None):
    p = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index("study")
    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv").set_index("study")
    lines = []
    for key, gse, dis, iv in ROWS:
        if names:
            dis = names.get(dis, dis)
        r = p.loc[key]
        n = f"{int(r['n_H'])}/{int(r['n_D'])}/{int(r['n_T'])}"
        fdr = f"{100 * r['obs_frac_gated']:.1f}\\%"
        auc = f"{r['auc_ratio']:.2f} ({r['auc_oracle']:.2f})"
        if key in pos.index:
            q = pos.loc[key]
            position = (f"{num(q['position'])} ({num(q['lo'])}, "
                        f"{num(q['hi'])})")
            slope = (f"{q['slope_corrected']:.2f}"
                     if pd.notna(q.get("slope_corrected")) else "--")
        else:
            position, slope = "--", "--"
        if key == "sma_organoid":
            lines.append(r"\midrule")
        lines.append(f"{gse} & {dis} & {iv} & {n} & {fdr} & {auc} & "
                     f"{position} & {slope} \\\\")
    return "\n".join(lines)


def main():
    out = HEAD + rows() + "\n" + TAIL
    f = ROOT / "paper" / "nargab" / "_table_cohort.tex"
    f.write_text(out, encoding="utf-8")
    print(f"written -> {f}")


READING = {"excludes no rescue": "excludes none",
           "excludes complete": "excludes complete",
           "excludes both": "excludes both", "neither": "neither",
           "uninformative": "uninformative", "no position": ""}


def rows_ma(groups):
    from analyse_v3 import CONFOUNDED, RULES
    p = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index("study")
    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv").set_index("study")
    rb = pd.read_csv(TABDIR / "v3_cohort_robustness.csv")
    cat = rb[rb["level"] == 0.95].set_index("study")["category"].to_dict()
    cc = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    cc = cc[cc["gate"] == "p05"]
    floors = cc.groupby("study")["floor"].mean()
    ceils = cc.groupby("study")["ceiling"].mean()
    f_ds = TABDIR / "deseq2_cohort.csv"
    ds = (pd.read_csv(f_ds).set_index("study") if f_ds.exists()
          else pd.DataFrame())
    lines = []
    for g, (head, items) in enumerate(groups):
        if g:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\textit{{{head}}}}} \\")
        for key, gse, model, iv in items:
            r = p.loc[key]
            n = f"{int(r['n_H'])}/{int(r['n_D'])}/{int(r['n_T'])}"
            fdr = f"{100 * r['obs_frac_gated']:.1f}"
            if key in ds.index:
                frac = ds.loc[key, "deseq2_n_fdr05"] / ds.loc[key, "n_genes"]
                fdr += f" / {100 * frac:.1f}"
            else:
                fdr += " / --"
            auc = f"{r['auc_ratio_p05']:.2f} ({r['auc_ratio']:.2f})"
            q = pos.loc[key] if key in pos.index else None
            if q is not None and pd.notna(q["position"]):
                lo, hi = max(q["lo"], 0.0), min(q["hi"], 1.0)
                position = (f"{float(np.clip(q['position'], 0, 1)):.2f} "
                            f"({lo:.2f}, {hi:.2f})")
                band = f"{floors.loc[key]:.2f}, {ceils.loc[key]:.2f}"
            else:                       # band between floor and ceiling < 0.05
                position, band = "--", "--"
            read = READING.get(cat.get(key, ""), "")
            if key in CONFOUNDED:
                read += r"$\dagger$"
            lines.append(f"{model} & {iv} & {gse} & {n} & {fdr} & {auc} & "
                         f"{band} & {position} & {read} \\\\")
    return "\n".join(lines)


def main_ma():
    out = ""
    for caption, label, groups, foot in MA_TABLES:
        out += (MA_HEAD.replace("CAPTION", caption).replace("LABEL", label)
                + rows_ma(groups) + "\n" + MA_TAIL.replace("FOOT", foot) + "\n")
    f = ROOT / "paper" / "molecular_autism" / "supp_table_cohort.tex"
    f.write_text(out, encoding="utf-8")
    print(f"written -> {f}")


if __name__ == "__main__":
    main_ma() if "--ma" in sys.argv else main()
