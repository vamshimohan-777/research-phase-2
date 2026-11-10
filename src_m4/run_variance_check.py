"""Does it matter where the treated-group tests take their variance from?

The criteria "no longer significantly different from healthy" and
"significantly reversed" test the treated group against the reference
groups. The main analysis takes the residual variance from the healthy and
disease groups only (so that the prediction, which has no treated group, uses
the same test); a study fitting all three groups pools the treated group's
variance too, which protects against a single unusual treated sample. Both
are computed here on the same constructed experiments of the 26
neurodevelopmental datasets.

    python run_variance_check.py [workers]  ->  results/tables/variance_check.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, TABDIR

N_SPLITS = 15


def moderate(groups):
    from ebayes import fit_prior
    ss = sum(((g - g.mean(1, keepdims=True)) ** 2).sum(1) for g in groups)
    df = sum(g.shape[1] - 1 for g in groups)
    s2 = ss / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0
    return np.full_like(s2, s02), 1e6


def one(gse):
    from run_corpus import prepare, seed_of
    from sham2 import split_units
    lx, st, nH, nD = prepare(DATA_PROC / "ndd_corpus" / f"{gse}.npz")
    rng = np.random.default_rng(seed_of(gse) + 1)
    rows = []
    for k in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            break
        H1, H2, D1, D2 = (lx[c].to_numpy(float) for c in sp)
        m = H1.shape[1]
        s2r, dfr = moderate([H1, D1])
        h, d = H1.mean(1), D1.mean(1)
        p = 2 * stats.t.sf(np.abs(d - h) / np.sqrt(s2r * 2 / m), dfr)
        sel = p < 0.05
        for truth, T in (("c", H2), ("n", D2)):
            t = T.mean(1)
            s2a, dfa = moderate([H1, D1, T])
            sgn = np.where(d >= h, 1.0, -1.0)
            for lab, (s2, dft) in (("ref", (s2r, dfr)), ("all", (s2a, dfa))):
                se = np.sqrt(s2 * 2 / m)
                p_th = 2 * stats.t.sf(np.abs(t - h) / se, dft)
                z_td = (d - t) * sgn / se
                p_td = 2 * stats.t.sf(np.abs(z_td), dft)
                rows.append(dict(gse=gse, split=k, m=m, truth=truth,
                                 variance=lab, n_sel=int(sel.sum()),
                                 venn=float((p_th[sel] >= 0.05).mean()),
                                 reversal=float(((p_td < 0.05) & (z_td > 0))
                                                [sel].mean())))
    return rows


if __name__ == "__main__":
    from analyse_v3 import load_sets
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    _, n, _, _ = load_sets()
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, sorted(n["gse"])):
            out.extend(r)
    df = pd.DataFrame(out)
    df.to_csv(TABDIR / "variance_check.csv", index=False)
    per = (df.groupby(["gse", "truth", "variance"])[["venn", "reversal"]]
             .median().unstack("variance"))
    for crit in ("venn", "reversal"):
        diff = per[(crit, "all")] - per[(crit, "ref")]
        for truth in ("n", "c"):
            dd = diff.xs(truth, level="truth")
            print(f"{crit:<9} {'floor' if truth == 'n' else 'ceiling':<8} "
                  f"pooled minus reference variance: median {dd.median():+.3f}"
                  f" (IQR {dd.quantile(.25):+.3f} to {dd.quantile(.75):+.3f})")
    print(f"written -> {TABDIR / 'variance_check.csv'}")
