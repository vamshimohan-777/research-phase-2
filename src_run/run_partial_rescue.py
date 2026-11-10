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

The empirical-Bayes share (ebrescue.py, t noise, extra treated-group
variance profiled, as in run_eb_validation.py) is read from the same
simulated experiments, at the effect sizes of the 26 signatures; the SEQC
titration mixtures (run_seqc_mixtures.py) test both readings on real data
with graded rescue, where the effects are far larger. The random draws are
those of the position alone, so its values do not change.

Run:  python run_partial_rescue.py [workers]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                   # noqa: E402
from concurrent.futures import ProcessPoolExecutor           # noqa: E402

import numpy as np                                           # noqa: E402
import pandas as pd                                          # noqa: E402

from calls import RULES, calls, rates                        # noqa: E402
from config import DATA_PROC, TABDIR                         # noqa: E402
from deconv import draw_noise, npmle                         # noqa: E402
from ebrescue import (components, fit_graded, fit_pi,       # noqa: E402
                      fit_pi_tau)

N = 4
RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)
G_GENES = 40000
C_EFF = 0.5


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
    res = {rule: out[f"p05_{rule}"] for rule in RULES}
    # the empirical-Bayes share of the same experiment
    sig = np.sqrt(s2)
    x, y = (d - h) / sig, (t - h) / sig
    dfe = df_t if df_t < 1e5 else None
    gr, ww = npmle(x, 2 / N, n_grid=121, df=dfe)
    comp = components(x, y, gr, ww, N, N, N, C_EFF, df=dfe)
    res["pi_eb"] = fit_pi(comp["L_c"], comp["L_n"])
    res["pi_ebk"], tau2, _ = fit_pi_tau(x, y, gr, ww, N, N, N, C_EFF,
                                        df=dfe)
    res["tau_ebk"] = tau2 * N
    # the graded reading: mean rescue fraction, share recovered at least
    # halfway, and its own extra-variance estimate
    fg = fit_graded(x, y, gr, ww, N, N, N, df=dfe, c_eff=C_EFF, seed=seed)
    res["rho_bar"], res["share_half"] = fg["rho_bar"], fg["share_half"]
    res["tau_g"] = fg["tau"]
    return res


def one(gse):
    z = np.load(DATA_PROC / "ndd_corpus_deconv" / f"{gse}.npz")
    grid, w, d0 = z["grid"], z["w"], float(z["d0"])
    rows = []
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
            for c in ("pi_eb", "pi_ebk", "tau_ebk", "rho_bar", "share_half",
                      "tau_g"):
                row[c] = s[rho][c]
            rows.append(row)
    return rows


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = sorted(cur.loc[cur["decision"] == "include", "gse"])
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, keep):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "partial_rescue_raw.csv", index=False)
    summ = (df.groupby(["model", "rho"])[[f"{r}_pos" for r in RULES] +
                                         ["pi_eb", "pi_ebk", "tau_ebk",
                                          "rho_bar", "share_half", "tau_g"]]
            .median().round(3))
    summ.to_csv(TABDIR / "partial_rescue.csv")
    pd.set_option("display.width", 200)
    print("MEDIAN CALIBRATED POSITION AND EMPIRICAL-BAYES SHARE OVER 26 NDD "
          f"EFFECT DISTRIBUTIONS, {N} UNITS PER ARM")
    print(summ.to_string())
    print(f"\nwritten -> {TABDIR / 'partial_rescue.csv'}")
