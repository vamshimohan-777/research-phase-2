"""Floors, ceilings and resolution under the selection rules studies use.

The headline floors select disease genes at p < 0.05. Published studies
also select at a false discovery rate and add fold-change cut-offs. For the
26 neurodevelopmental datasets, the null experiments of run_corpus.py
(complete and absent rescue sharing the same reference halves, 15 splits)
are rescored with each rule:

  p05          p < 0.05
  p05_fc15     p < 0.05 and at least 1.5-fold
  p05_fc2      p < 0.05 and at least 2-fold
  fdr05        FDR < 0.05
  fdr05_fc15   FDR < 0.05 and at least 1.5-fold
  fdr10        FDR < 0.10

For every rule: genes selected (median over splits), the share each
criterion calls rescued under no rescue (floor) and complete rescue
(ceiling), and the AUC of the rescue fraction between the two (from splits
selecting at least 30 genes). A dataset counts for a rule where the median
split selects at least 30 genes.

    python run_selection_rules.py  ->  results/tables/selection_rules.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from calls import RULES
from config import DATA_PROC, TABDIR
from ebayes import bh_fdr, fit_prior
from run_corpus import prepare, seed_of
from run_real_controls import auc
from sham2 import split_units

FC15 = np.log2(1.5)


def criteria(h, d, t, s2, dft, m):
    """The four calls for one treated half, as in calls.calls."""
    delta = d - h
    sgn = np.where(delta >= 0, 1.0, -1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (d - t) / delta
    se = np.sqrt(s2 * 2 / m)
    p_th = 2 * stats.t.sf(np.abs(t - h) / se, dft)
    z_td = (d - t) * sgn / se
    p_td = 2 * stats.t.sf(np.abs(z_td), dft)
    return rho, {"direction": rho > 0, "ratio": rho >= 0.5,
                 "venn": p_th >= 0.05,
                 "reversal": (p_td < 0.05) & (z_td > 0)}


def one(gse, n_splits=15):
    lx, st, nH, nD = prepare(DATA_PROC / "ndd_corpus" / f"{gse}.npz")
    rng = np.random.default_rng(seed_of(gse))
    acc = []
    for _ in range(n_splits):
        sp = split_units(st, rng)
        if sp is None:
            return []
        H1, H2, D1, D2 = sp
        m = len(H1)
        A = {k: lx[c].to_numpy(float) for k, c in
             (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
        df = 2 * (m - 1)
        s2 = sum(((A[k] - A[k].mean(1, keepdims=True)) ** 2).sum(1)
                 for k in ("H1", "D1")) / df
        d0, s02 = fit_prior(s2, df)
        if np.isfinite(d0):
            s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
        else:
            s2, dft = np.full_like(s2, s02), 1e6
        h, d = A["H1"].mean(1), A["D1"].mean(1)
        p = 2 * stats.t.sf(np.abs(d - h) / np.sqrt(s2 * 2 / m), dft)
        q = bh_fdr(p)
        fc = np.abs(d - h)
        sel = {"p05": p < 0.05, "p05_fc15": (p < 0.05) & (fc >= FC15),
               "p05_fc2": (p < 0.05) & (fc >= 1), "fdr05": q < 0.05,
               "fdr05_fc15": (q < 0.05) & (fc >= FC15), "fdr10": q < 0.10}
        rc, cc = criteria(h, d, A["H2"].mean(1), s2, dft, m)
        rn, cn = criteria(h, d, A["D2"].mean(1), s2, dft, m)
        for name, mask in sel.items():
            k = int(mask.sum())
            row = dict(gse=gse, m=m, rule=name, n_selected=k)
            if k >= 10:
                for r in RULES:
                    row[f"{r}_floor"] = float(cn[r][mask].mean())
                    row[f"{r}_ceil"] = float(cc[r][mask].mean())
            row["auc"] = auc(rc[mask], rn[mask]) if k >= 30 else np.nan
            acc.append(row)
    t = pd.DataFrame(acc)
    # a quantity is averaged over the splits where it exists; the number of
    # genes selected is the median over all splits, so that one split in
    # which an atypical sample yields thousands of genes does not make a
    # rule look usable for the dataset
    if "direction_floor" not in t:
        t["direction_floor"] = np.nan
    out = t.groupby(["gse", "rule"]).mean(numeric_only=True)
    out["n_selected"] = t.groupby(["gse", "rule"])["n_selected"].median()
    out["splits_with_genes"] = t.groupby(["gse", "rule"])[
        "direction_floor"].count()
    return out.reset_index()


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = cur[cur["decision"] == "include"]
    parts = []
    for r in keep.itertuples():
        o = one(r.gse)
        if len(o):
            o["category"] = r.category
            parts.append(o)
            print(r.gse, "done", flush=True)
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(TABDIR / "selection_rules.csv", index=False)
    cols = ["n_selected"] + [f"{r}_floor" for r in RULES] + \
        [f"{r}_ceil" for r in RULES] + ["auc"]
    print(t.groupby("rule")[cols].median().round(3).T)
    print(t.groupby("rule")["direction_floor"].count())
