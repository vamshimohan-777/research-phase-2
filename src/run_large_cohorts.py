"""Resolvable fractions from large covariate-adjusted cohorts of autism
cortex, and genetic (dup15q) against idiopathic autism in the same tissue
and pipeline (analysis plan v10, section 3.4; H5).

  Parikshak et al. 2016 (primary): cortex, autism and dup15q against
      controls, gene-level log fold changes and raw P values from a linear
      mixed model with covariates (Supplementary Table 2a); individuals per
      group from Supplementary Table 1a.
  Gandal et al. 2022 (secondary): whole cortex and 11 regions, autism and
      dup15q against controls; only log fold changes and FDR-adjusted P
      values are published, so P values are recovered approximately by
      inverting the Benjamini-Hochberg adjustment (deviation 4).

For every contrast the standardised effect of a gene is d = t sqrt(1/n1 +
1/n2), with t from the two-sided P value and the sign of the fold change,
and n1, n2 the individuals compared; its sampling variance is 1/n1 + 1/n2.
The effect distribution is deconvolved by NPMLE with that known variance and
the resolvable fraction (theory.resolvable_fraction) is reported at 3 to 48
units per group. Because each individual contributes up to two cortical
samples, d is also computed with samples in place of individuals (a lower
bound on d).

    python run_large_cohorts.py  ->  results/tables/v10_large_cohorts.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_RAW, TABDIR
from deconv import npmle
from theory import resolvable_fraction

V10 = DATA_RAW / "v10"
NS = (3, 6, 12, 24, 48)


def t_from_p(p, fc):
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    return np.sign(np.asarray(fc, float)) * stats.norm.isf(p / 2.0)


def bh_inverse(q):
    """Approximate raw P values from BH-adjusted ones: p_(i) = q_(i) i / m in
    the order of q, made monotone. Exact where the adjustment has no
    plateau; within a plateau the P values are spread evenly."""
    q = np.asarray(q, float)
    ok = np.isfinite(q)
    p = np.full_like(q, np.nan)
    idx = np.where(ok)[0]
    order = idx[np.argsort(q[idx], kind="mergesort")]
    m = len(order)
    raw = np.clip(q[order] * np.arange(1, m + 1) / m, 1e-300, 1.0)
    p[order] = np.maximum.accumulate(raw)
    return p


def summarise(d, v, **key):
    d = d[np.isfinite(d)]
    grid, w = npmle(d, v)
    row = dict(**key, n_genes=int(len(d)), v=float(v),
               median_abs_d=float(np.median(np.abs(d))))
    for n in NS:
        row[f"res{n}"] = resolvable_fraction(grid, w, n)
    return row


def parikshak():
    meta = pd.read_excel(V10 / "parikshak2016" /
                         "41586_2016_BFnature20612_MOESM113_ESM.xlsx",
                         sheet_name="TableS1a")
    tab = pd.read_excel(V10 / "parikshak2016" /
                        "41586_2016_BFnature20612_MOESM114_ESM.xlsx",
                        sheet_name="TableS2a", header=1)
    rows = []
    for label, col_use, fc, pv in (
            ("ASD", "ASD.vs.CTL..CTX", "log2(FC) ASD vs CTL",
             "P value, ASD vs CTL"),
            ("dup15q", "dup15q.vs.CTL..CTX", "log2(FC) dup15q vs CTL",
             "P value, dup15q vs CTL")):
        used = meta[meta[col_use].astype(str).str.upper().isin(
            ["1", "TRUE", "YES", "Y"])]
        is_case = (used["Detailed.Diagnosis"].astype(str)
                   .str.contains("15q", case=False)
                   if label == "dup15q" else used["ASD.CTL"] == "ASD")
        ctl = used["ASD.CTL"] == "CTL"
        n_case_i = used.loc[is_case, "BrainID"].nunique()
        n_ctl_i = used.loc[ctl, "BrainID"].nunique()
        n_case_s, n_ctl_s = int(is_case.sum()), int(ctl.sum())
        t = t_from_p(tab[pv], tab[fc])
        for unit, (a, b) in (("individuals", (n_case_i, n_ctl_i)),
                             ("samples", (n_case_s, n_ctl_s))):
            v = 1.0 / a + 1.0 / b
            rows.append(summarise(t * np.sqrt(v), v, cohort="Parikshak 2016",
                                  tissue="cortex (BA9, BA41-42-22)",
                                  contrast=label, units=unit, n_case=a,
                                  n_ctl=b, p_source="raw"))
    return rows


def gandal():
    meta = pd.read_excel(V10 / "gandal2022" / "41586_2022_5377_MOESM3_ESM.xlsx",
                         sheet_name="datMeta_datSeq")
    tab = pd.read_excel(V10 / "gandal2022" / "41586_2022_5377_MOESM5_ESM.xlsx",
                        sheet_name="DEGene_Statistics")
    regions = sorted(meta["region"].unique())
    rows = []
    for label, diag in (("ASD", "ASD"), ("dup15q", "Dup15q")):
        for reg in ["WholeCortex"] + regions:
            if reg == "WholeCortex":
                fc = f"WholeCortex_{label}_logFC"
                fdr = f"WholeCortex_{label}_FDR"
                sub = meta
            else:
                tag = reg.replace("-", "_")
                fc, fdr = f"{label}_{tag}_logFC", f"{label}_{tag}_FDR"
                sub = meta[meta["region"] == reg]
            if fc not in tab.columns:
                continue
            a = sub.loc[sub["Diagnosis"] == diag, "subject"].nunique()
            b = sub.loc[sub["Diagnosis"] == "CTL", "subject"].nunique()
            p = bh_inverse(pd.to_numeric(tab[fdr], errors="coerce"))
            t = t_from_p(p, pd.to_numeric(tab[fc], errors="coerce"))
            v = 1.0 / a + 1.0 / b
            rows.append(summarise(t * np.sqrt(v), v, cohort="Gandal 2022",
                                  tissue=reg, contrast=label,
                                  units="individuals", n_case=a, n_ctl=b,
                                  p_source="BH-inverted"))
    return rows


if __name__ == "__main__":
    out = pd.DataFrame(parikshak() + gandal())
    out.to_csv(TABDIR / "v10_large_cohorts.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["cohort", "tissue", "contrast", "units", "n_case", "n_ctl",
            "median_abs_d"] + [f"res{n}" for n in NS]
    print(out[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
