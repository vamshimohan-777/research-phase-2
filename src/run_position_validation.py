"""Known-truth validation of the calibrated share of rescued genes.

A published rescue study reports the share of disease genes that its rule
calls rescued. That share has a floor (what an untreated arm would score)
and a ceiling (what a healthy arm would score), both set by the design and
the disease signature. The calibrated position

    position = (observed share - floor) / (ceiling - floor)

places the experiment between no rescue (0) and complete rescue (1).

Here it is tested where the truth is known. In each split of a real series
the treated arm is assembled gene by gene: for a random fraction pi of genes
it is the held-out healthy half H2 (that gene is completely rescued), for the
rest the held-out disease half D2 (not rescued). The true fraction rescued is
therefore pi. Floor and ceiling are predicted from the reference arms H1 and
D1 only -- the effect distribution is deconvolved from them, exactly as it
would be in a real study -- so nothing about the treated arm or the truth
enters the calibration.

Run:  python run_position_validation.py [workers]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import TABDIR

PIS = (0.0, 0.25, 0.5, 0.75, 1.0)
N_SPLITS = 8
RULES = ("direction", "ratio", "venn", "reversal")


def one(args):
    path, which = args
    from calls import calls, rates, simulate_rates
    from deconv import npmle
    from ebayes import fit_prior
    from run_corpus import prepare, seed_of
    from sham2 import split_units

    gse = path.stem
    lx, st, nH, nD = prepare(path)
    rng = np.random.default_rng(seed_of(gse) + 7)
    rows = []
    for k in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            return rows
        H1, H2, D1, D2 = sp
        m = len(H1)
        A = {n_: lx[c].to_numpy(float) for n_, c in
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
        # calibration from the reference arms only
        grid, w = npmle((d - h) / np.sqrt(s2m), 2 / m)
        band = simulate_rates(grid, w, m, m, m, d0, n_genes=30000,
                              seed=seed_of(gse) + k)
        th, td = A["H2"].mean(1), A["D2"].mean(1)
        for pi in PIS:
            pick = rng.random(len(h)) < pi
            t = np.where(pick, th, td)
            g, r = calls(h, d, t, s2m, dft, m, m, m)
            obs = rates(g, r)
            row = dict(gse=gse, set=which, split=k, m=m, pi=pi,
                       n_p05=obs["n_p05"])
            for rule in RULES:
                fl = band[f"p05_{rule}_n"]
                ce = band[f"p05_{rule}_c"]
                ob = obs[f"p05_{rule}"]
                row[f"{rule}_floor"], row[f"{rule}_ceil"] = fl, ce
                row[f"{rule}_obs"] = ob
                row[f"{rule}_pos"] = ((ob - fl) / (ce - fl)
                                      if np.isfinite(ob) and ce - fl > 0.05
                                      else np.nan)
            pos = [row[f"{x}_pos"] for x in RULES]
            row["mean_pos"] = float(np.nanmean(pos)) if np.isfinite(pos).any() \
                else np.nan
            rows.append(row)
    return rows


if __name__ == "__main__":
    from run_corpus import SETS
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = []
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep_ndd = set(cur.loc[cur["decision"] == "include", "gse"])
    for which in ("ndd", "general"):
        src, _, res_name = SETS[which]
        res = pd.read_csv(TABDIR / res_name)
        ok = res[(res["status"] == "ok") & (res["m"] >= 3)]
        if which == "ndd":
            ok = ok[ok["gse"].isin(keep_ndd)]
        else:
            ok = ok[~ok["gse"].isin(keep_ndd)]
        jobs += [(src / f"{g}.npz", which) for g in sorted(ok["gse"])]
    print(f"{len(jobs)} series with at least 3 units per null arm", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "position_validation_raw.csv", index=False)

    cols = [f"{x}_pos" for x in RULES] + ["mean_pos"]
    summ = (df.groupby(["set", "pi"])[cols]
            .agg(["mean", "median", "std"]).round(3))
    summ.to_csv(TABDIR / "position_validation.csv")
    raw_sh = (df.groupby("pi")[[f"{x}_obs" for x in RULES]].median().round(3))
    pd.set_option("display.width", 220)
    print("\nRAW SHARE CALLED RESCUED (median over splits) BY TRUE FRACTION")
    print(raw_sh.to_string())
    print("\nCALIBRATED POSITION BY TRUE FRACTION RESCUED (mean, median, sd)")
    print(summ.to_string())
    err = df.assign(e=df["mean_pos"] - df["pi"])
    print("\nmean-position error by true fraction (all series):")
    print(err.groupby("pi")["e"].agg(["mean", "median", "std"]).round(3)
          .to_string())
    print(f"\nwritten -> {TABDIR / 'position_validation.csv'}")
