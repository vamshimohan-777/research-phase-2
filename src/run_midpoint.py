"""The midpoint statistic against the rescue fraction (amendment 1, N6).

On the labelled complete/absent pairs of run_ml_calls.py (the same datasets,
the same seeded splits and the same genes), each gene's midpoint statistic

    m_g = sign(d - h) ((h + d) / 2 - t) / se = (t_vs_d - t_vs_h) / 2,

the most powerful per-gene statistic of the three group means, is scored
like the rescue fraction: the AUC separating its value under complete from
its value under absent rescue. Paired per dataset: median AUC difference with
a bootstrap 95% CI, Wilcoxon signed-rank and sign tests.

    python run_midpoint.py -> results/tables/v10_midpoint.csv,
                              results/tables/v10_midpoint_by_dataset.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, RANDOM_SEED, TABDIR
from run_ml_calls import auc, build

if __name__ == "__main__":
    from analyse_v3 import load_sets
    _, _nd, _gn, _both = load_sets()
    keep = set(_both["gse"])
    paths = [("ndd", p) for p in sorted((DATA_PROC / "ndd_corpus")
                                        .glob("*.npz")) if p.stem in keep]
    paths += [("general", p) for p in sorted((DATA_PROC / "corpus")
                                             .glob("*.npz")) if p.stem in keep]
    X = build(paths)
    X["midpoint"] = (X["t_vs_d"] - X["t_vs_h"]) / 2
    rows = []
    for (g, s), sub in X.groupby(["gse", "split"]):
        a, b = sub[sub["label"] == 1], sub[sub["label"] == 0]
        rows.append(dict(gse=g, set=sub["set"].iloc[0], split=s,
                         rho=auc(a["rho"], b["rho"]),
                         midpoint=auc(a["midpoint"], b["midpoint"])))
    per = pd.DataFrame(rows).groupby(["gse", "set"])[["rho", "midpoint"]] \
        .mean().reset_index()
    per.to_csv(TABDIR / "v10_midpoint_by_dataset.csv", index=False)
    g = (per["midpoint"] - per["rho"]).dropna().to_numpy()
    rng = np.random.default_rng(RANDOM_SEED + 101)
    boot = [np.median(rng.choice(g, len(g))) for _ in range(4000)]
    nz = g[g != 0]
    out = dict(datasets=len(g), median_rho=float(per["rho"].median()),
               median_midpoint=float(per["midpoint"].median()),
               median_gain=float(np.median(g)),
               ci_lo=float(np.quantile(boot, 0.025)),
               ci_hi=float(np.quantile(boot, 0.975)),
               better_by_001=int((g > 0.01).sum()),
               worse_by_001=int((g < -0.01).sum()),
               p_wilcoxon=float(stats.wilcoxon(g).pvalue),
               p_sign=float(stats.binomtest(int((nz > 0).sum()),
                                            len(nz)).pvalue))
    pd.DataFrame([out]).to_csv(TABDIR / "v10_midpoint.csv", index=False)
    print(pd.Series(out).to_string())
