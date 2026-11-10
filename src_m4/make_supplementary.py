"""Generate the Supplementary Data document from the result tables.

Emits paper/nargab/supplementary.tex, which compiles to a standalone PDF.
Every table is written from the CSVs produced by the analysis scripts, so the
supplement cannot drift from the results.
"""
from __future__ import annotations

import pandas as pd

from config import ROOT, TABDIR

OUT = ROOT / "paper" / "nargab" / "supplementary.tex"


def esc(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def tabular(df: pd.DataFrame, align=None, fmt="{:.3f}", maxw=None) -> str:
    df = df.copy()
    if maxw:
        df.columns = [c if len(str(c)) <= maxw else str(c)[:maxw] + "."
                      for c in df.columns]
    align = align or ("l" + "r" * (df.shape[1] - 1))
    rows = [r"\begin{tabular}{" + align + "}", r"\toprule",
            " & ".join(r"\textbf{" + esc(c) + "}" for c in df.columns)
            + r" \\", r"\midrule"]
    # columns whose finite values are all whole numbers print without decimals
    whole = set()
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(v) and (v == v.round()).all():
            whole.add(c)

    for _, r in df.iterrows():
        cells = []
        for c, v in zip(df.columns, r):
            if isinstance(v, float):
                if pd.isna(v):
                    cells.append("--")
                elif c in whole:
                    cells.append(f"{int(round(v)):,}")
                else:
                    cells.append(fmt.format(v))
            elif isinstance(v, (int,)):
                cells.append(f"{v:,}")
            else:
                cells.append(esc(v))
        rows.append(" & ".join(cells) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    # never let a wide table run off the page
    return (r"\resizebox{\textwidth}{!}{%" + "\n" + "\n".join(rows)
            + "\n}")


def table_block(num, title, body, note=""):
    s = ["\\begin{table*}[htbp]", "\\centering",
         f"\\caption{{\\textbf{{Table S{num}.}} {title}}}",
         f"\\label{{tabS{num}}}", "\\footnotesize", body]
    if note:
        s.append(f"\n\\par\\medskip\\footnotesize {note}")
    s.append("\\end{table*}")
    return "\n".join(s)


def main():
    blocks = []

    # S1 benchmark at the real design
    env = pd.read_csv(TABDIR / "benchmark_real_design_envelope.csv")
    env.columns = [c.replace("_", " ") for c in env.columns]
    blocks.append(table_block(
        1, "Benchmark at the GSE290979 design, envelope ground truth. "
           "Mean over 10 simulated experiments of 20\\,000 genes.",
        tabular(env, maxw=14),
        "Call rate is one minus the abstention rate. "
        "``prec restored'' is the proportion of Restored calls that are "
        "correct; a dash indicates a classifier that never certifies "
        "restoration at this design."))

    rho = pd.read_csv(TABDIR / "benchmark_real_design_rho-bin.csv")
    rho.columns = [c.replace("_", " ") for c in rho.columns]
    blocks.append(table_block(
        2, "Benchmark at the GSE290979 design, percent-normalisation "
           "($\\rho$-bin) ground truth.",
        tabular(rho, maxw=14),
        "Each classifier is here judged on the taxonomy it targets."))

    # S3 selection rules
    sel = pd.read_csv(TABDIR / "selection_rule_effect.csv")
    sel = sel.rename(columns={sel.columns[0]: "rule"})
    sel.columns = [c.replace("_", " ") for c in sel.columns]
    blocks.append(table_block(
        3, "Effect of the disease-gene selection rule on both directed "
           "errors.",
        tabular(sel),
        "``false rescue 50'' is the fraction of genes with no treatment "
        "response reported as at least 50\\% normalised; ``missed rescue'' "
        "is the fraction of fully normalised genes reported as less than "
        "50\\% rescued. Strict gating suppresses the first but not the "
        "second."))

    # S4 design resolution
    res = pd.read_csv(TABDIR / "design_resolution.csv")
    res.columns = [c.replace("_", " ") for c in res.columns]
    blocks.append(table_block(
        4, "Design resolution: the narrowest certifiable envelope, in units "
           "of the healthy between-donor standard deviation.",
        tabular(res),
        "``floor k'' is the bound no effect size can beat. "
        "``frac certifiable at k1'' is the proportion of genes that could be "
        "certified as normalised at a one-standard-deviation envelope."))

    # S5 audit
    aud = pd.read_csv(TABDIR / "published_rescue_audit.csv")
    keep = [c for c in aud.columns
            if c in ("study", "n_H", "n_D", "n_T", "threshold",
                     "corr_delta_tau", "resolution_floor_sd")
            or c.startswith("FNR@")]
    aud = aud[keep]
    aud.columns = [c.replace("_", " ").replace("FNR@d=", "FNR d=")
                   for c in aud.columns]
    blocks.append(table_block(
        5, "Re-audit of published rescue claims.",
        tabular(aud, maxw=16),
        "FNR $d$ is the probability that a gene is called normalised when "
        "the therapy did nothing, conditional on passing the disease filter, "
        "for a true disease effect of $d$ between-unit standard deviations. "
        "Dashes indicate a study that reports no sample size for its "
        "sequencing experiment."))

    # S6 scalability
    sg = pd.read_csv(TABDIR / "scalability_genes.csv")
    sg.columns = [c.replace("_", " ") for c in sg.columns]
    blocks.append(table_block(
        6, "Runtime and peak memory against the number of genes, on one "
           "desktop core.",
        tabular(sg),
        "Runtime is linear in the number of genes (log--log slope 0.939). "
        "Genes are independent, so the computation partitions across cores "
        "or nodes without communication."))

    ss = pd.read_csv(TABDIR / "scalability_samples.csv")
    ss.columns = [c.replace("_", " ") for c in ss.columns]
    blocks.append(table_block(
        7, "Runtime and peak memory against the number of libraries, at "
           "20\\,000 genes.",
        tabular(ss)))

    # S8 the NDD cohort, full detail
    coh = pd.read_csv(TABDIR / "ndd_cohort.csv")
    keep = ["study", "accession", "disorder", "intervention", "tier",
            "n_H", "n_D", "n_T", "n_genes", "n_DE_fdr05",
            "median_delta_over_sigma", "corr_delta_tau",
            "resolution_floor_sd", "median_m_min_sd", "fnr_at_1sd"]
    c1 = coh[keep].copy()
    c1.columns = [c.replace("_", " ") for c in c1.columns]
    blocks.append(table_block(
        8, "The neurodevelopmental rescue cohort: design, disease effect "
           "size and what each design can resolve.",
        tabular(c1, maxw=18),
        "``fnr at 1sd'' is the probability a gene is called normalised when "
        "the therapy did nothing, at a true disease effect of one "
        "between-unit standard deviation. No study certifies any gene at a "
        "one-standard-deviation envelope."))

    c2 = coh[["study"] + [c for c in coh.columns
                          if c.endswith(("_Restored", "_Refractory"))]].copy()
    c2.columns = [c.replace("_", " ") for c in c2.columns]
    blocks.append(table_block(
        9, "Genes assigned to Restored and Refractory by each of the five "
           "measures, applied to identical data in each study.",
        tabular(c2, maxw=18),
        "The spread between measures within a single study reaches three "
        "orders of magnitude."))

    # S11-S13 real-data nulls, separation and the pooled estimand
    sh = pd.read_csv(TABDIR / "sham_nulls.csv")
    a = sh[sh["mode"] == "complete"].drop(columns=["mode"])
    a.columns = [c.replace("_", " ") for c in a.columns]
    blocks.append(table_block(
        11, "Real-data null: sham COMPLETE rescue. The treated arm is drawn "
            "from the healthy samples, so every gene is truly fully rescued.",
        tabular(a, maxw=16),
        "``ratio err'' is the fraction reported as less than half rescued; "
        "``ratio err upper'' the fraction reported as more than 150\% "
        "rescued. The remaining columns are the fraction of genes each "
        "measure wrongly calls Refractory. Forty random splits per series."))

    b = sh[sh["mode"] == "none"].drop(columns=["mode", "ratio_err_upper"])
    b.columns = [c.replace("_", " ") for c in b.columns]
    blocks.append(table_block(
        12, "Real-data null: sham rescue. The treated arm is drawn from the "
            "untreated disease samples, so the true rescue is exactly zero.",
        tabular(b, maxw=16),
        "``ratio err'' is the fraction reported as at least half rescued. "
        "The remaining columns are the fraction of genes each measure "
        "wrongly calls Restored."))

    se = pd.read_csv(TABDIR / "rho_separation.csv")
    se.columns = [c.replace("_", " ") for c in se.columns]
    blocks.append(table_block(
        13, "Separation between completely rescued and unrescued genes "
            "achieved by the reported rescue fraction, on real data.",
        tabular(se, maxw=20),
        "An area under the curve of 0.5 means the reported value carries no "
        "information about whether the gene was rescued."))

    mg = pd.read_csv(TABDIR / "margins_and_pi.csv")
    cols = ["study", "floor_k"] + [f"certifiable_k{k}" for k in
                                   (1.0, 1.5, 2.0, 3.0)] +            [f"restored_k{k}" for k in (1.0, 1.5, 2.0, 3.0)]
    m1 = mg[[c for c in cols if c in mg.columns]].copy()
    m1.columns = [c.replace("_", " ") for c in m1.columns]
    blocks.append(table_block(
        14, "Margin sweep: genes the design could certify, and genes that "
            "actually pass, at four envelope widths.",
        tabular(m1, maxw=16),
        "``certifiable'' is the fraction for which the design could ever "
        "certify normalisation; ``restored'' is the number that actually "
        "pass, which additionally requires an established disease effect."))

    cols = ["study", "n_gated"] + sum(
        [[f"pi_naive_k{k}", f"pi_corrected_k{k}", f"pi_lo_k{k}",
          f"pi_hi_k{k}"] for k in (1.0, 2.0)], [])
    m2 = mg[[c for c in cols if c in mg.columns]].copy()
    m2.columns = [c.replace("_", " ") for c in m2.columns]
    blocks.append(table_block(
        15, "The pooled estimand: estimated fraction of disease-altered "
            "genes whose residual lies inside the margin.",
        tabular(m2, maxw=16),
        "``pi naive'' is the fraction of observed residuals inside the "
        "margin; ``pi corrected'' applies the moment correction for "
        "measurement noise; the interval is a gene-level bootstrap."))

    dr = pd.read_csv(TABDIR / "direction_two_sided.csv")
    dr.columns = [c.replace("_", " ") for c in dr.columns]
    blocks.append(table_block(
        16, "Both tails of the error for a truly fully rescued gene, by "
            "gene-selection rule (simulator, GSE290979 design).",
        tabular(dr, maxw=16),
        "``below half'' is the probability of being reported as less than "
        "half rescued; ``above 1p5'' of being reported as more than 150\% "
        "rescued. The asymmetry appears only under selection."))

    # S17-S18 the validity threshold
    vl = pd.read_csv(TABDIR / "validity.csv")
    vl.columns = [c.replace("_", " ") for c in vl.columns]
    blocks.append(table_block(
        17, "Real-data null experiments across seven independent series: "
            "disease-signature strength and the separation achieved.",
        tabular(vl, maxw=18),
        "``auc all'' is computed over all genes; ``auc gated'' over genes "
        "passing the disease filter in the same data. A dash means too few "
        "genes survived the filter for the quantity to exist."))

    gt = pd.read_csv(TABDIR / "separation_gated.csv")
    gp = gt.pivot_table(index="study", columns="gate",
                        values="auc").reset_index()
    gp.columns = [str(c).replace("_", " ") for c in gp.columns]
    blocks.append(table_block(
        18, "Separation achieved under each gene-selection rule, for the "
            "rescue series large enough to support the null construction.",
        tabular(gp, maxw=22),
        "Gating on an established disease effect raises the separation "
        "sharply where the disease signature is strong and barely at all "
        "where it is weak."))

    # S10 the label conflict
    ev = pd.read_csv(TABDIR / "label_conflict_evidence.csv")
    ev = ev[ev["label_conflict"]][
        ["sample", "gsm", "donor", "treatment_from_title",
         "treatment_from_library", "SMN2t_log2cpm"]]
    ev.columns = ["sample", "GSM", "line", "treatment (title)",
                  "treatment (library name)", "SMN2 exon-7 log2 CPM"]
    blocks.append(table_block(
        10, "The 16 GSE290979 samples whose treatment annotation conflicts "
            "between the sample title and the library name.",
        tabular(ev),
        "The arm-by-donor layout is identical under both labellings, so no "
        "design-balance check detects the transposition. SMN2 exon-7 counts "
        "support the library-name assignment."))

    tex = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=18mm,landscape]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{lmodern}
\usepackage[T1]{fontenc}
\usepackage{caption}
\captionsetup{labelformat=empty,justification=raggedright,singlelinecheck=false}
\setlength{\parindent}{0pt}
\pagestyle{plain}

\begin{document}

\begin{center}
{\Large\textbf{Supplementary Data}}\\[2mm]
{\large Measuring how completely a therapy restores gene expression:\\
why rescue fractions mislead, and an equivalence-based alternative}\\[3mm]
\end{center}

Every table below is generated directly from the analysis output by
\texttt{src/make\_supplementary.py}, so it cannot drift from the results
reported in the main text. The scripts that produce the underlying
comma-separated files, and a machine-readable record of every number quoted
in the main text together with the script that produced it, are in the
software repository.

\vspace{4mm}

""" + "\n\n\\clearpage\n\n".join(blocks) + "\n\n\\end{document}\n"

    OUT.write_text(tex, encoding="utf-8")
    print(f"{len(blocks)} supplementary tables -> {OUT}")


if __name__ == "__main__":
    main()
