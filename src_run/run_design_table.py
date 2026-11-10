"""What a rescue experiment can resolve, by design: a planning table.

For each of the 26 neurodevelopmental signatures (the distribution G of true
standardised disease effects deconvolved from all of a dataset's samples,
with its prior degrees of freedom for the residual variance), experiments are
simulated at n units per group, with a known fraction of truly refractory
genes (treated group drawn like the disease group; every other gene like the
healthy group). Three questions are answered for each design.

  1. Where does the error come from? Among disease genes selected at
     p < 0.05, the separation (AUC) of completely rescued from unrescued genes
     is split by true effect size, |delta| in residual SDs. Genes selected by
     chance (|delta| < 0.25) cannot be classified at all; the rest show what
     the design can do for genes that really changed.
  2. How much of a refractory list is real? The share of genes on the list a
     study would report (rescue fraction below 0.5 among disease genes at
     p < 0.05, or at FDR < 0.05) that were in truth rescued.
  3. Can a calibrated list do better? The empirical-Bayes list (ebrescue.py)
     with an expected false discovery proportion of 10%: its size and the
     share of it in truth rescued.

    python run_design_table.py [workers]  ->  results/tables/design_table.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, TABDIR

SIZES = (2, 3, 4, 6, 8, 12)
PREVALENCE = (0.1, 0.3, 0.5)
BINS = ((0.0, 0.25), (0.25, 0.75), (0.75, 1.25), (1.25, 1.75), (1.75, 99.0))
N_GENES = 20000
C_EFF = 0.5


def simulate(grid, w, d0, n, prev, rng):
    from deconv import draw_noise
    mu = rng.choice(grid, size=N_GENES, p=w)
    df = 2 * (n - 1)
    s2_true, s2_mod, df_t = draw_noise(N_GENES, df, d0, rng)
    sd = np.sqrt(s2_true)
    s = 1 / np.sqrt(n)
    h = rng.normal(0, s, N_GENES) * sd
    d = (mu + rng.normal(0, s, N_GENES)) * sd
    refr = rng.random(N_GENES) < prev
    t = (np.where(refr, mu, 0.0) + rng.normal(0, s, N_GENES)) * sd
    tc = rng.normal(0, s, N_GENES) * sd                    # all rescued
    tn = (mu + rng.normal(0, s, N_GENES)) * sd             # none rescued
    return mu, s2_mod, df_t, h, d, t, tc, tn, refr


def one(gse):
    from ebayes import bh_fdr
    from ebrescue import (components, fdp_list, fit_graded, fit_pi,
                          posterior, posterior_graded)
    from deconv import npmle
    from sham2 import auc
    z = np.load(DATA_PROC / "ndd_corpus_deconv" / f"{gse}.npz")
    grid, w, d0 = z["grid"], z["w"], float(z["d0"])
    rng = np.random.default_rng(int(gse[3:]) % 2**31)
    rows = []
    for n in SIZES:
        for prev in PREVALENCE:
            mu, s2m, dft, h, d, t, tc, tn, refr = simulate(grid, w, d0, n,
                                                           prev, rng)
            sig = np.sqrt(s2m)
            x = (d - h) / sig
            p = 2 * stats.t.sf(np.abs(x) / np.sqrt(2 / n), dft)
            sel = {"p05": p < 0.05, "fdr05": bh_fdr(p) < 0.05}
            with np.errstate(divide="ignore", invalid="ignore"):
                rho = (d - t) / (d - h)
            row = dict(gse=gse, n=n, prevalence=prev)
            for gname, msk in sel.items():
                lst = msk & (rho < 0.5)
                row[f"{gname}_n_selected"] = int(msk.sum())
                row[f"{gname}_list_n"] = int(lst.sum())
                row[f"{gname}_list_rescued"] = (float((~refr[lst]).mean())
                                                if lst.sum() >= 10 else np.nan)
            # empirical-Bayes list: G re-estimated from the simulated x, as
            # a study would, never from the truth
            # with t noise: the residual SD is estimated (ebrescue.py)
            dfe = dft if dft < 1e5 else None
            gr, ww = npmle(x, 2 / n, n_grid=121, df=dfe)
            comp = components(x, (t - h) / sig, gr, ww, n, n, n, C_EFF,
                              df=dfe)
            pi = fit_pi(comp["L_c"], comp["L_n"])
            post = posterior(comp, pi)
            lst = fdp_list(post["p_refractory"], 0.10)
            row["eb_pi"] = pi
            row["eb_list_n"] = int(lst.sum())
            row["eb_list_rescued"] = (float((~refr[lst]).mean())
                                      if lst.sum() >= 10 else np.nan)
            # the graded model's list, same simulated experiment
            fg = fit_graded(x, (t - h) / sig, gr, ww, n, n, n, df=dfe,
                            c_eff=C_EFF, seed=int(gse[3:]) + n)
            pg = posterior_graded(fg)
            lg = np.zeros(len(x), bool)
            lg[fg["ok"]] = fdp_list(pg["p_refractory"], 0.10)
            row["g_rho_bar"] = fg["rho_bar"]
            row["g_list_n"] = int(lg.sum())
            row["g_list_rescued"] = (float((~refr[lg]).mean())
                                     if lg.sum() >= 10 else np.nan)
            # separation by true effect, complete against no rescue, among
            # disease genes at p < 0.05 (prevalence does not enter)
            if prev == PREVALENCE[0]:
                with np.errstate(divide="ignore", invalid="ignore"):
                    rc, rn = (d - tc) / (d - h), (d - tn) / (d - h)
                m05 = sel["p05"]
                row["auc_p05"] = auc(rc[m05], rn[m05])
                for lo, hi in BINS:
                    b = m05 & (np.abs(mu) >= lo) & (np.abs(mu) < hi)
                    row[f"share_bin_{lo}"] = float(b.sum() / max(m05.sum(), 1))
                    row[f"auc_bin_{lo}"] = auc(rc[b], rn[b])
            rows.append(row)
    return rows


if __name__ == "__main__":
    from analyse_v3 import load_sets
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    _, n, _, _ = load_sets()
    gses = sorted(n["gse"])
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, gses):
            out.extend(r)
    df = pd.DataFrame(out)
    cat = n.set_index("gse")["category"]
    df["category"] = df["gse"].map(cat)
    df.to_csv(TABDIR / "design_table.csv", index=False)
    pd.set_option("display.width", 220)
    print(df.groupby(["n", "prevalence"])[
        ["p05_list_rescued", "fdr05_list_rescued", "eb_list_rescued",
         "g_list_rescued", "eb_list_n", "g_list_n", "fdr05_list_n"]]
          .median().round(3).to_string())
    b = df[df["prevalence"] == PREVALENCE[0]]
    print(b.groupby("n")[[c for c in df.columns if c.startswith("auc_")]]
          .median().round(3).to_string())
    print(f"written -> {TABDIR / 'design_table.csv'}")
