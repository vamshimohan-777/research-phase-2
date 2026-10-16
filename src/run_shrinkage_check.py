"""Would the deconvolution have found large effects in idiopathic autism?

The idiopathic autism signatures have almost no gene whose deconvolved
effect is one residual SD or more (run_gene_sets.py). A deconvolution of
noisy effects can shrink a real tail away, so the result could reflect the
method rather than the condition. Here each idiopathic dataset's own design
(group sizes, prior degrees of freedom of the variance) and estimated effect
distribution G are used to simulate data in which a known share of genes is
given an effect of 1 or 1.5 SD (half up, half down); G is re-estimated from
the simulated effects exactly as from the real ones, and the share of genes
with |delta| >= 1, and the share resolvable at 12 units per group, are
compared with the truth.

    python run_shrinkage_check.py  ->  results/tables/shrinkage_check.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA_PROC, TABDIR

SPIKES = (0.0, 0.005, 0.01, 0.02, 0.05)
SIZES = (1.0, 1.5)
N_REP = 3


def one(gse, rng):
    from deconv import draw_noise, npmle
    from run_asd_large import moderated
    from run_null_diagnosis import load
    from theory import resolvable_effect
    _, _, _, arm, _, X = load(DATA_PROC / "ndd_corpus" / f"{gse}.npz")
    H, D = X[:, arm == "H"], X[:, arm == "D"]
    nH, nD = H.shape[1], D.shape[1]
    s2, dft, d0 = moderated(H, D)
    v = 1 / nH + 1 / nD
    x = (D.mean(1) - H.mean(1)) / np.sqrt(s2)
    df = dft if dft < 1e5 else None
    grid, w = npmle(x, v, n_grid=121, df=df)
    n_genes = len(x)
    r12 = resolvable_effect(12)
    rows = []
    for size in SIZES:
        for f in SPIKES:
            for rep in range(N_REP):
                mu = rng.choice(grid, size=n_genes, p=w)
                spike = rng.random(n_genes) < f
                mu = np.where(spike, size * rng.choice([-1.0, 1.0], n_genes),
                              mu)
                # residual variances and their moderated estimates, with the
                # dataset's own degrees of freedom
                s2_true, s2_mod, df_t = draw_noise(n_genes, nH + nD - 2, d0,
                                                   rng)
                xs = ((mu + rng.normal(0, np.sqrt(v), n_genes)) *
                      np.sqrt(s2_true / s2_mod))
                dfe = df_t if df_t < 1e5 else None
                gr, ww = npmle(xs, v, n_grid=121, df=dfe)
                rows.append(dict(
                    gse=gse, n_H=nH, n_D=nD, spike_size=size, spike=f,
                    rep=rep, true_ge1=float((np.abs(mu) >= 1).mean()),
                    est_ge1=float(ww[np.abs(gr) >= 1].sum()),
                    true_r12=float((np.abs(mu) >= r12).mean()),
                    est_r12=float(ww[np.abs(gr) >= r12].sum()),
                    real_ge1=float(w[np.abs(grid) >= 1].sum())))
    return rows


if __name__ == "__main__":
    from analyse_v3 import load_sets
    _, n, _, _ = load_sets()
    idio = sorted(n.loc[n["category"] == "idiopathic autism", "gse"])
    rng = np.random.default_rng(20261016)
    rows = []
    for g in idio:
        rows.extend(one(g, rng))
        print(f"  {g} done", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "shrinkage_check.csv", index=False)
    pd.set_option("display.width", 220)
    s = (t.groupby(["gse", "spike_size", "spike"])
         [["true_ge1", "est_ge1", "true_r12", "est_r12", "real_ge1"]]
         .mean().round(4))
    print(s.to_string())
    t["ratio_ge1"] = t["est_ge1"] / t["true_ge1"]
    print(t[t["spike"] > 0].groupby(["gse", "spike_size"])["ratio_ge1"]
          .median().round(2).to_string())
    print(f"written -> {TABDIR / 'shrinkage_check.csv'}")
