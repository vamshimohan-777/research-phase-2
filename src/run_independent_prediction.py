"""Prediction tested on samples it never saw.

In the main analysis the effect distribution used for prediction is
estimated from all healthy and disease samples of a dataset, and the null
experiments are built from the same samples, so the two share data. Here the
samples are first divided into two disjoint halves: the effect distribution
is estimated from half A, and the null experiments are built only from half
B. Agreement therefore cannot come from shared samples.

Datasets need at least eight units per arm (four per half, so two per null
arm in half B). Run:  python run_independent_prediction.py [workers]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import TABDIR

N_PART = 8          # random A/B partitions per dataset
N_SPLIT = 3         # null splits of half B per partition
MIN_ARM = 8


def one(args):
    path, which = args
    from deconv import npmle, predict_sham
    from ebayes import fit_prior
    from run_corpus import prepare, seed_of
    from sham2 import auc, score_split

    lx, st, nH, nD = prepare(path)
    X = lx.to_numpy(float)
    cols = np.array(lx.columns)
    H = np.where(st["arm"].to_numpy() == "H")[0]
    D = np.where(st["arm"].to_numpy() == "D")[0]
    rng = np.random.default_rng(seed_of(path.stem) + 11)
    rows = []
    for k in range(N_PART):
        hp, dp = rng.permutation(H), rng.permutation(D)
        kh, kd = len(H) // 2, len(D) // 2
        Ha, Hb = hp[:kh], hp[kh:2 * kh]
        Da, Db = dp[:kd], dp[kd:2 * kd]
        # effect distribution from half A only
        A_h, A_d = X[:, Ha], X[:, Da]
        df = len(Ha) + len(Da) - 2
        s2 = (((A_h - A_h.mean(1, keepdims=True)) ** 2).sum(1) +
              ((A_d - A_d.mean(1, keepdims=True)) ** 2).sum(1)) / df
        d0, s02 = fit_prior(s2, df)
        s2 = ((d0 * s02 + df * s2) / (d0 + df) if np.isfinite(d0)
              else np.full_like(s2, s02))
        x = (A_d.mean(1) - A_h.mean(1)) / np.sqrt(s2)
        grid, w = npmle(x, 1 / len(Ha) + 1 / len(Da))
        m = min(len(Hb), len(Db)) // 2
        pred = predict_sham(grid, w, m, n_genes=12000, n_rep=1,
                            seed=seed_of(path.stem) + k,
                            d0=d0 if np.isfinite(d0) else np.inf)["ratio"]
        # null experiments from half B only
        emp = []
        for _ in range(N_SPLIT):
            hb, db = rng.permutation(Hb), rng.permutation(Db)
            H1, H2 = list(cols[hb[:m]]), list(cols[hb[m:2 * m]])
            D1, D2 = list(cols[db[:m]]), list(cols[db[m:2 * m]])
            out, *_ = score_split(lx, H1, H2, D1, D2)
            emp.append(auc(out["ratio"]["c"], out["ratio"]["n"]))
        rows.append(dict(gse=path.stem, set=which, part=k, m=m, pred=pred,
                         emp=float(np.nanmean(emp))))
    return rows


if __name__ == "__main__":
    from run_corpus import SETS
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = set(cur.loc[cur["decision"] == "include", "gse"])
    shared = set()
    for s in cur.loc[cur["decision"] == "include",
                     "shares_samples_with_general_corpus"].dropna():
        shared |= {x for x in str(s).split(",") if x}
    jobs = []
    for which in ("ndd", "general"):
        src, _, res_name = SETS[which]
        res = pd.read_csv(TABDIR / res_name)
        res = res[(res["status"] == "ok") &
                  (res[["n_H", "n_D"]].min(axis=1) >= MIN_ARM)]
        if which == "ndd":
            res = res[res["gse"].isin(keep)]
        else:
            res = res[~res["gse"].isin(keep | shared)]
        jobs += [(src / f"{g}.npz", which) for g in sorted(res["gse"])]
    print(f"{len(jobs)} datasets with at least {MIN_ARM} units per arm",
          flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "independent_prediction_raw.csv", index=False)
    per = df.groupby(["gse", "set"]).agg(pred=("pred", "mean"),
                                         emp=("emp", "mean"),
                                         m=("m", "first")).reset_index()
    per.to_csv(TABDIR / "independent_prediction.csv", index=False)
    r = np.corrcoef(per["pred"], per["emp"])[0, 1]
    mae = float(np.mean(np.abs(per["pred"] - per["emp"])))
    print(per.round(3).to_string(index=False))
    print(f"\nper dataset: r = {r:.3f}, mean abs error = {mae:.3f}, "
          f"bias = {np.mean(per['pred'] - per['emp']):+.3f}")
    rp = np.corrcoef(df["pred"], df["emp"])[0, 1]
    print(f"per partition: r = {rp:.3f}, mean abs error = "
          f"{np.mean(np.abs(df['pred'] - df['emp'])):.3f}")
    print(f"written -> {TABDIR / 'independent_prediction.csv'}")
