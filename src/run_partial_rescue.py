"""What does a calibrated position mean when rescue is graded?

The validation in run_position_validation.py builds partial rescue as a
mixture: a fraction pi of genes completely rescued, the rest not at all.
Under that model every criterion's calibrated position equals pi, because
each share is a linear mix of its floor and ceiling. Real therapies may
instead move every gene part of the way. Here, for each neurodevelopmental
effect distribution, experiments are simulated in which every gene recovers
the same fraction rho of its disease effect, at four units per arm, and the
calibrated position of each criterion is computed against the floor
(rho = 0) and ceiling (rho = 1) of the same simulation.

Run:  python run_partial_rescue.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from calls import RULES, calls, rates
from config import DATA_PROC, TABDIR
from deconv import draw_noise

N = 4
RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)
G_GENES = 40000


def shares(grid, w, d0, rho, mixture, seed):
    rng = np.random.default_rng(seed)
    mu = rng.choice(grid, size=G_GENES, p=w)
    df = 2 * N - 2
    s2_true, s2, df_t = draw_noise(G_GENES, df, d0, rng)
    sd = np.sqrt(s2_true)
    h = rng.normal(0, 1 / np.sqrt(N), G_GENES) * sd
    d = (mu + rng.normal(0, 1 / np.sqrt(N), G_GENES)) * sd
    if mixture:          # a fraction rho of genes fully rescued, rest not
        rescued = rng.random(G_GENES) < rho
        t_mean = np.where(rescued, 0.0, mu)
    else:                # every gene recovers the fraction rho
        t_mean = (1 - rho) * mu
    t = (t_mean + rng.normal(0, 1 / np.sqrt(N), G_GENES)) * sd
    g, r = calls(h, d, t, s2, df_t, N, N, N)
    out = rates(g, r)
    return {rule: out[f"p05_{rule}"] for rule in RULES}


if __name__ == "__main__":
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = sorted(cur.loc[cur["decision"] == "include", "gse"])
    rows = []
    for gse in keep:
        z = np.load(DATA_PROC / "ndd_corpus_deconv" / f"{gse}.npz")
        grid, w, d0 = z["grid"], z["w"], float(z["d0"])
        for model in ("graded", "mixture"):
            # same seed across rho, so floor, ceiling and every rho share
            # one realisation of the healthy and disease arms
            s = {rho: shares(grid, w, d0, rho, model == "mixture",
                             seed=int(gse[3:]))
                 for rho in RHOS}
            for rho in RHOS:
                row = dict(gse=gse, model=model, rho=rho)
                for rule in RULES:
                    fl, ce, ob = s[0.0][rule], s[1.0][rule], s[rho][rule]
                    row[f"{rule}_share"] = ob
                    row[f"{rule}_pos"] = ((ob - fl) / (ce - fl)
                                          if ce - fl > 0.05 else np.nan)
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "partial_rescue_raw.csv", index=False)
    summ = (df.groupby(["model", "rho"])[[f"{r}_pos" for r in RULES]]
            .median().round(3))
    summ.to_csv(TABDIR / "partial_rescue.csv")
    pd.set_option("display.width", 200)
    print("MEDIAN CALIBRATED POSITION OVER 26 NDD EFFECT DISTRIBUTIONS, "
          f"{N} UNITS PER ARM")
    print(summ.to_string())
    print(f"\nwritten -> {TABDIR / 'partial_rescue.csv'}")
