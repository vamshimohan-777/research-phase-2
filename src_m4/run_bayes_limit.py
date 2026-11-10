"""How close do trained classifiers come to the Bayes limit that power sets?

theory.bayes_auc gives, for a gene of true standardised effect delta at n
units per group, the AUC no rule can exceed when telling a rescued from an
unrescued gene, even one that knows delta: Phi(|delta| sqrt(n / 3)). For each
dataset of the classifier comparison (run_ml_calls.py), at the design it was
scored at, this simulates genes from the dataset's deconvolved effect
distribution G (from all its samples), selects disease genes at p < 0.05 as
the classifiers' rows were, and records, for complete against absent rescue:

  ratio_sim     the rescue fraction's AUC, predicted from G and the design
                (to compare with the observed one: is the simulation right?)
  bayes_g       the AUC of the Bayes classifier that knows G but not each
                gene's effect: the best any rule can do with these data
  oracle        the AUC of the most powerful test with each gene's effect
                known: the ceiling no statistic of the data can pass
  bound_mean    the closed form Phi(|delta| sqrt(n / 3)) averaged over the
                selected genes, and resolvable, the share of them whose
                bound reaches 0.80

and, per effect bin, the rescue fraction, the known-effect test and the
closed form, at three, six and twelve units per group.

    python run_bayes_limit.py [workers]
        -> results/tables/bayes_limit.csv       one row per dataset
           results/tables/bayes_limit_bins.csv  per effect bin and size
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                   # noqa: E402
from concurrent.futures import ProcessPoolExecutor           # noqa: E402

import numpy as np                                           # noqa: E402
import pandas as pd                                          # noqa: E402
from scipy import stats                                      # noqa: E402

from config import DATA_PROC, TABDIR                         # noqa: E402

N_GENES = 20000
N_REP = 3
BINS = ((0.0, 0.25), (0.25, 0.75), (0.75, 1.25), (1.25, 1.75), (1.75, 99.0))
BIN_SIZES = (3, 6, 12)


def simulate(grid, w, d0, m, rng):
    """One shared-reference pair of experiments at m units per group, as
    the constructed experiments are built: the same H and D, a treated group
    like healthy tissue (complete rescue) or like disease (none)."""
    from deconv import draw_noise
    mu = rng.choice(grid, size=N_GENES, p=w)
    df = 2 * (m - 1)
    s2_true, s2_mod, df_t = draw_noise(N_GENES, df, d0, rng)
    sd = np.sqrt(s2_true)
    s = 1 / np.sqrt(m)
    h = rng.normal(0, s, N_GENES) * sd
    d = (mu + rng.normal(0, s, N_GENES)) * sd
    tc = rng.normal(0, s, N_GENES) * sd
    tn = (mu + rng.normal(0, s, N_GENES)) * sd
    return mu, sd, s2_mod, df_t, h, d, tc, tn


def oracle_llr(mu, sd, h, d, t, m):
    """Log likelihood ratio of rescue against no rescue with each gene's
    effect and residual SD known (theory.py: the most powerful test)."""
    a = b = 2.0 / m
    c = 1.0 / m
    det = a * b - c * c
    x, y = (d - h) / sd, (t - h) / sd
    return (mu * (c * x - a * y) - 0.5 * (2 * c - a) * mu * mu) / det


def one(args):
    gse, src, m = args
    from ebrescue import components
    from sham2 import auc
    from theory import bayes_auc, resolvable_effect
    z = np.load(DATA_PROC / src / f"{gse}.npz")
    grid, w, d0 = z["grid"], z["w"], float(z["d0"])
    rng = np.random.default_rng(int(gse[3:]) % 2**31 + 17)
    acc = {k: [] for k in ("ratio_sim", "bayes_g", "oracle", "bound_mean",
                           "resolvable", "n_sel")}
    for _ in range(N_REP):
        mu, sd, s2m, dft, h, d, tc, tn = simulate(grid, w, d0, m, rng)
        sig = np.sqrt(s2m)
        x = (d - h) / sig
        p = 2 * stats.t.sf(np.abs(x) / np.sqrt(2 / m), dft)
        sel = p < 0.05
        if sel.sum() < 30:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rc, rn = (d - tc) / (d - h), (d - tn) / (d - h)
        acc["ratio_sim"].append(auc(rc[sel], rn[sel]))
        dfe = dft if dft < 1e5 else None
        # the Bayes classifier: G known, each gene's effect not
        out = []
        for t in (tc, tn):
            comp = components(x[sel], ((t - h) / sig)[sel], grid, w, m, m, m,
                              0.0, df=dfe)
            out.append(np.log(np.maximum(comp["L_c"], 1e-300)) -
                       np.log(np.maximum(comp["L_n"], 1e-300)))
        acc["bayes_g"].append(auc(out[0], out[1]))
        oc = oracle_llr(mu, sd, h, d, tc, m)
        on = oracle_llr(mu, sd, h, d, tn, m)
        acc["oracle"].append(auc(oc[sel], on[sel]))
        acc["bound_mean"].append(float(bayes_auc(mu[sel], m).mean()))
        acc["resolvable"].append(float((np.abs(mu[sel]) >=
                                        resolvable_effect(m)).mean()))
        acc["n_sel"].append(int(sel.sum()))
    row = dict(gse=gse, m=m, **{k: float(np.mean(v)) if v else np.nan
                                for k, v in acc.items()})
    # per effect bin, at fixed sizes (where every gene's effect is known)
    bins = []
    for n in BIN_SIZES:
        mu, sd, s2m, dft, h, d, tc, tn = simulate(grid, w, d0, n, rng)
        x = (d - h) / np.sqrt(s2m)
        sel = 2 * stats.t.sf(np.abs(x) / np.sqrt(2 / n), dft) < 0.05
        with np.errstate(divide="ignore", invalid="ignore"):
            rc, rn = (d - tc) / (d - h), (d - tn) / (d - h)
        oc = oracle_llr(mu, sd, h, d, tc, n)
        on = oracle_llr(mu, sd, h, d, tn, n)
        for lo, hi in BINS:
            b = sel & (np.abs(mu) >= lo) & (np.abs(mu) < hi)
            bins.append(dict(gse=gse, n=n, bin_lo=lo, bin_hi=hi,
                             n_genes=int(b.sum()),
                             mean_abs_delta=(float(np.abs(mu[b]).mean())
                                             if b.any() else np.nan),
                             ratio=auc(rc[b], rn[b]),
                             oracle=auc(oc[b], on[b]),
                             bound=(float(bayes_auc(mu[b], n).mean())
                                    if b.any() else np.nan)))
    return row, bins


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ml = pd.read_csv(TABDIR / "ml_calls.csv")
    m_of = ml.groupby("gse")["m"].median()
    nd = set(pd.read_csv(TABDIR / "ndd_corpus_curation.csv").query(
        "decision == 'include'")["gse"])
    jobs = []
    for g, m in m_of.items():
        src = "ndd_corpus_deconv" if g in nd else "corpus_deconv"
        if not (DATA_PROC / src / f"{g}.npz").exists():
            src = "corpus_deconv" if src == "ndd_corpus_deconv" else \
                "ndd_corpus_deconv"
        jobs.append((g, src, int(m)))
    rows, bins = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, b in ex.map(one, jobs):
            rows.append(r)
            bins.extend(b)
    t = pd.DataFrame(rows)
    per = pd.read_csv(TABDIR / "ml_calls_by_dataset.csv")
    t = t.merge(per, on="gse", how="left")
    t["ndd"] = t["gse"].isin(nd)
    t.to_csv(TABDIR / "bayes_limit.csv", index=False)
    pd.DataFrame(bins).to_csv(TABDIR / "bayes_limit_bins.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["rho", "ratio_sim", "boosted trees", "neural network",
            "logistic", "bayes_g", "oracle", "bound_mean", "resolvable"]
    print(t[cols].median().round(3).to_string())
    print("\nobserved rescue fraction vs simulated: r = "
          f"{np.corrcoef(t['rho'], t['ratio_sim'])[0, 1]:.3f}")
    for c in ("boosted trees", "neural network", "logistic", "rho"):
        print(f"{c:>15}: gap to the known-effect ceiling, median "
              f"{(t['oracle'] - t[c]).median():.3f}; above it in "
              f"{int((t[c] > t['oracle'] + 0.01).sum())} of {len(t)}")
    b = pd.DataFrame(bins)
    print(b.groupby(["n", "bin_lo"])[["mean_abs_delta", "ratio", "oracle",
                                      "bound"]].median().round(3)
          .to_string())
    print(f"written -> {TABDIR / 'bayes_limit.csv'}")
