"""Separation among genes passing the lenient disease filter (p < 0.05).

The main analysis reports the rescue fraction's separation over all genes and
over genes passing FDR < 0.05. Published gene lists are often formed at an
unadjusted p < 0.05, which mixes genes with real disease effects (well
separated) and chance selections (not separated). This script measures that
intermediate case in the same symmetric null experiments, with the same
splits as run_corpus.call_rate_nulls (same seeds).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import TABDIR


def one(path):
    from calls import calls
    from ebayes import fit_prior
    from run_corpus import prepare, seed_of
    from sham2 import auc, split_units
    lx, st, nH, nD = prepare(path)
    rng = np.random.default_rng(seed_of(path.stem) + 1)
    vals, sizes = [], []
    for _ in range(15):
        sp = split_units(st, rng)
        if sp is None:
            break
        H1, H2, D1, D2 = sp
        m = len(H1)
        A = {k: lx[c].to_numpy(float) for k, c in
             (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
        df = 2 * (m - 1)
        s2 = sum(((A[a] - A[a].mean(1, keepdims=True)) ** 2).sum(1)
                 for a in ("H1", "D1")) / df
        d0, s02 = fit_prior(s2, df)
        if np.isfinite(d0):
            s2m, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
        else:
            s2m, dft = np.full_like(s2, s02), 1e6
        h, d = A["H1"].mean(1), A["D1"].mean(1)
        g, _ = calls(h, d, A["H2"].mean(1), s2m, dft, m, m, m)
        sel = g["p05"]
        with np.errstate(divide="ignore", invalid="ignore"):
            rc = (d - A["H2"].mean(1)) / (d - h)
            rn = (d - A["D2"].mean(1)) / (d - h)
        if sel.sum() >= 30:
            vals.append(auc(rc[sel], rn[sel]))
            sizes.append(int(sel.sum()))
    return dict(gse=path.stem,
                auc_p05=float(np.nanmean(vals)) if vals else np.nan,
                auc_p05_min=float(np.nanmin(vals)) if vals else np.nan,
                auc_p05_max=float(np.nanmax(vals)) if vals else np.nan,
                n_p05=float(np.mean(sizes)) if sizes else np.nan)


if __name__ == "__main__":
    from run_corpus import SETS
    jobs = []
    for which in ("general", "ndd"):
        src, _, res_name = SETS[which]
        res = pd.read_csv(TABDIR / res_name)
        jobs += [src / f"{g}.npz" for g in res.loc[res["status"] == "ok",
                                                    "gse"]]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(one, jobs))
    df = pd.DataFrame(rows).drop_duplicates("gse")
    df.to_csv(TABDIR / "auc_p05.csv", index=False)
    print(df["auc_p05"].describe().round(3).to_string())
    print(f"written -> {TABDIR / 'auc_p05.csv'}")
