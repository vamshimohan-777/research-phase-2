"""Are the samples within each arm exchangeable?

The null experiments assume that any half of an arm is a fair stand-in for
any other half. Hidden structure inside an arm -- two library types, batches
that split the arm, paired or repeated lines -- breaks that assumption, and
a symmetric null can then score below 0.5.

The check is direct: split each arm into two random halves and test every
gene for a difference between the halves, with the same moderated t test
used everywhere else. For exchangeable samples the share of genes at
p < 0.05 is 5% whatever the biology; a share well above that means the arm
contains structure the curation rule did not see.

Run:  python run_exchangeability.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from config import TABDIR

N_SPLITS = 12


def within_arm(path):
    from ebayes import fit_prior
    from run_corpus import prepare, seed_of
    lx, st, nH, nD = prepare(path)
    X = lx.to_numpy(float)
    rng = np.random.default_rng(seed_of(path.stem) + 3)
    out = {"gse": path.stem}
    for arm in ("H", "D"):
        idx = np.where(st["arm"].to_numpy() == arm)[0]
        k = len(idx) // 2
        if k < 2:
            out[f"p05_{arm}"] = np.nan
            continue
        rates = []
        for _ in range(N_SPLITS):
            p = rng.permutation(idx)
            A, B = X[:, p[:k]], X[:, p[k:2 * k]]
            df = 2 * (k - 1)
            s2 = (((A - A.mean(1, keepdims=True)) ** 2).sum(1) +
                  ((B - B.mean(1, keepdims=True)) ** 2).sum(1)) / df
            d0, s02 = fit_prior(s2, df)
            if np.isfinite(d0):
                s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
            else:
                s2, dft = np.full_like(s2, s02), 1e6
            t = (A.mean(1) - B.mean(1)) / np.sqrt(s2 * 2 / k)
            rates.append(float((2 * stats.t.sf(np.abs(t), dft) < 0.05).mean()))
        out[f"p05_{arm}"] = float(np.mean(rates))
    out["p05_within"] = float(np.nanmean([out["p05_H"], out["p05_D"]]))
    return out


if __name__ == "__main__":
    from run_corpus import SETS
    jobs = []
    for which in ("general", "ndd"):
        src, _, res_name = SETS[which]
        res = pd.read_csv(TABDIR / res_name)
        jobs += [(src / f"{g}.npz", which)
                 for g in res.loc[res["status"] == "ok", "gse"]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(within_arm, [j[0] for j in jobs]))
    df = pd.DataFrame(rows)
    df["set"] = [j[1] for j in jobs]
    df.to_csv(TABDIR / "exchangeability.csv", index=False)
    pd.set_option("display.width", 200)
    print(df["p05_within"].describe().round(3).to_string())
    for thr in (0.075, 0.10, 0.15):
        print(f"  share of series with within-arm p<0.05 rate > {thr}: "
              f"{(df['p05_within'] > thr).mean():.3f}")
    print(f"\nwritten -> {TABDIR / 'exchangeability.csv'}")
