"""Recompute the observed separation columns of the corpus results after the
degrees-of-freedom fix in sham2._pooled_sigma (14 Oct 2026).

The FDR gate of the constructed experiments tested the moderated variance on
the residual degrees of freedom alone, which is far stricter than the
moderated t test used everywhere else (calls.py, the cohort, the selection
rules) and in the prediction (deconv.predict_sham). Only the columns that
depend on that gate change: emp_<statistic>_gated, now reported only
where most of the 15 splits give at least 30 FDR genes (as run_corpus.py
now does). The all-gene columns are
recomputed too, with the same seeds as run_corpus.py, as a check that the
splits are reproduced exactly.

Running run_corpus.py in full gives the same columns; this script avoids
repeating the deconvolution and the predictions, which the fix does not
touch.

    python rescore_gated.py [workers]
        -> updates results/tables/corpus_results.csv and
           ndd_corpus_results.csv in place (old values kept as
           emp_<statistic>_gated_resid_df)
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import TABDIR
from run_corpus import SETS, prepare, seed_of
from sham2 import STATS, run_series


def one(path):
    lx, st, _, _ = prepare(path)
    if lx.shape[0] < 3000:
        return None
    emp = run_series(lx, st, n_splits=15, seed=seed_of(path.stem))
    if emp is None or emp.empty:
        return None
    e_all = emp[emp["gene_set"] == "all"].groupby("stat")["auc"].mean()
    gat = emp[emp["gene_set"] == "gated"]
    n_gat = gat[gat["stat"] == "ratio"]
    # as in run_corpus.py: only where most splits give an FDR list
    e_gat = (gat.groupby("stat")["auc"].mean()
             if len(n_gat) > emp["split"].nunique() / 2
             else pd.Series(dtype=float))
    row = dict(gse=path.stem,
               gated_splits=int(len(n_gat)),
               gated_genes_median=float(n_gat["n_genes"].median())
               if len(n_gat) else 0.0)
    for s in STATS:
        row[f"emp_{s}_check"] = float(e_all.get(s, np.nan))
        row[f"emp_{s}_gated_new"] = float(e_gat.get(s, np.nan))
    return row


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    for which, (src, _, out_name) in SETS.items():
        f = TABDIR / out_name
        res = pd.read_csv(f)
        paths = [src / f"{g}.npz" for g in res.loc[res["status"] == "ok",
                                                    "gse"]]
        with ProcessPoolExecutor(workers) as ex:
            rows = [r for r in ex.map(one, paths) if r]
        new = pd.DataFrame(rows).set_index("gse")
        res = res.set_index("gse")
        dev = (new["emp_ratio_check"] - res.loc[new.index, "emp_ratio"]).abs()
        print(f"{which}: {len(new)} datasets; all-gene AUC reproduced to "
              f"{dev.max():.2e}", flush=True)
        for s in STATS:
            col = f"emp_{s}_gated"
            if f"{col}_resid_df" not in res:
                res[f"{col}_resid_df"] = res[col]
            res.loc[new.index, col] = new[f"{col}_new"]
        res.loc[new.index, "gated_splits"] = new["gated_splits"]
        res.loc[new.index, "gated_genes_median"] = new["gated_genes_median"]
        res.reset_index().to_csv(f, index=False)
        n_old = int(res["emp_ratio_gated_resid_df"].notna().sum())
        n_new = int(res["emp_ratio_gated"].notna().sum())
        print(f"  datasets with a gated AUC: {n_old} -> {n_new}; median "
              f"{res['emp_ratio_gated_resid_df'].median():.3f} -> "
              f"{res['emp_ratio_gated'].median():.3f}", flush=True)
