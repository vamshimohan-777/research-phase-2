"""Does the diagnostic transfer across sample sizes? Does the gene count?

In series with many units per arm, subsample to n = 4, 6, 8, 12, 16 per arm
and, from each subsample alone, compute
  (a) the disease-gene count at FDR < 0.05, and
  (b) the PREDICTED separation of a planned experiment with 3 units per arm,
      from the deconvolved effect distribution of the subsample.
The target -- the separation such an experiment actually achieves -- is
measured empirically by symmetric nulls with 3 units per arm drawn from the
full series.

A transferable diagnostic gives the same answer whatever the size of the
dataset it is run on. The gene count cannot: at fixed effects it grows with n.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from deconv import npmle, predict_sham
from ebayes import bh_fdr, fit_prior
from run_corpus import CORPUS, prepare
from sham2 import auc, score_split

M_TARGET = 3
SIZES = (4, 6, 8, 12, 16)
MIN_FULL = 12          # every series reaching 12 per arm; 16 where it exists


def summarise_subsample(X, Hi, Di):
    H, D = X[:, Hi], X[:, Di]
    nH, nD = len(Hi), len(Di)
    df = nH + nD - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    s2 = (d0 * s02 + df * s2) / (d0 + df) if np.isfinite(d0) else np.full_like(s2, s02)
    sig = np.sqrt(s2)
    delta = D.mean(1) - H.mean(1)
    v = 1 / nH + 1 / nD
    p = 2 * stats.norm.sf(np.abs(delta / (sig * np.sqrt(v))))
    grid, w = npmle(delta / sig, v)
    return int((bh_fdr(p) < 0.05).sum()), grid, w


def empirical_target(lx, st, rng, n_splits=20):
    """Separation achieved by real 3-per-arm nulls drawn from the full series."""
    H = np.where(st["arm"].to_numpy() == "H")[0]
    D = np.where(st["arm"].to_numpy() == "D")[0]
    cols = lx.columns
    vals = []
    for _ in range(n_splits):
        hp, dp = rng.permutation(H), rng.permutation(D)
        H1, H2 = list(cols[hp[:M_TARGET]]), list(cols[hp[M_TARGET:2 * M_TARGET]])
        D1, D2 = list(cols[dp[:M_TARGET]]), list(cols[dp[M_TARGET:2 * M_TARGET]])
        out, _, _, _, _ = score_split(lx, H1, H2, D1, D2)
        vals.append(auc(out["ratio"]["c"], out["ratio"]["n"]))
    return float(np.nanmean(vals))


def one_series(gse):
    """Every subsample size the series supports, with its own seed."""
    from run_corpus import seed_of
    lx, st, nH, nD = prepare(CORPUS / f"{gse}.npz")
    rng = np.random.default_rng(seed_of(gse))
    X = lx.to_numpy()
    target = empirical_target(lx, st, rng)
    Hall = np.where(st["arm"].to_numpy() == "H")[0]
    Dall = np.where(st["arm"].to_numpy() == "D")[0]
    rows = []
    for n in [s for s in SIZES if s <= min(nH, nD)]:
        for rep in range(4):
            Hi = rng.choice(Hall, n, replace=False)
            Di = rng.choice(Dall, n, replace=False)
            n_de, grid, w = summarise_subsample(X, Hi, Di)
            pred = predict_sham(grid, w, M_TARGET, n_genes=12000, n_rep=1,
                                seed=rep)["ratio"]
            rows.append(dict(gse=gse, n_full=min(nH, nD), n_sub=n, rep=rep,
                             n_DE=n_de, pred_auc_m3=pred,
                             target_auc_m3=target))
    return rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    res = pd.read_csv(TABDIR / "corpus_results.csv")
    big = res[(res["status"] == "ok") &
              (res[["n_H", "n_D"]].min(axis=1) >= MIN_FULL)]
    print(f"{len(big)} series with >= {MIN_FULL} units per arm", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(one_series, list(big["gse"])):
            rows.extend(r)
            print(f"  {r[0]['gse']}: target AUC at 3/arm = "
                  f"{r[0]['target_auc_m3']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "transfer.csv", index=False)

    g = df.groupby(["gse", "n_sub"]).agg(n_DE=("n_DE", "mean"),
                                         pred=("pred_auc_m3", "mean"),
                                         target=("target_auc_m3", "first"))
    print("\n" + "=" * 84)
    print("PER SERIES: disease-gene count and predicted 3-per-arm separation,")
    print("as functions of the size of the dataset the diagnostic is run on")
    print("=" * 84)
    print(g.round(3).to_string())
    lo, hi = min(SIZES), MIN_FULL
    fold = df.groupby("gse").apply(
        lambda t: t[t.n_sub == hi]["n_DE"].mean()
        / max(t[t.n_sub == lo]["n_DE"].mean(), 1), include_groups=False)
    err = (df["pred_auc_m3"] - df["target_auc_m3"]).abs()
    print("\n" + "-" * 84)
    print(f"  series: {df['gse'].nunique()}")
    print(f"  disease-gene count, n={hi} vs n={lo}: median fold change "
          f"{fold.median():.1f}x (range {fold.min():.1f}-{fold.max():.1f})")
    by_n = df.assign(err=err).groupby("n_sub")["err"].median()
    print("  prediction error |pred - target| by dataset size (median):")
    for n, e in by_n.items():
        print(f"    n = {n:>2} per arm : {e:.3f}")
    print(f"\nwritten -> {TABDIR / 'transfer.csv'}")
