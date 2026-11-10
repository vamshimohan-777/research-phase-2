"""The graded empirical-Bayes reading tested where the answer is known.

run_eb_validation.py builds, from the held-out halves of real datasets,
experiments in which a known fraction pi of genes is rescued and the rest is
not (mosaic rescue). This script rebuilds exactly those experiments --- the
random generator is replayed in the same order, so splits and gene
assignments are identical --- and adds, from the same held-out halves,
experiments in which EVERY gene recovers the same fraction rho of its disease
effect (graded rescue):

    t = rho * mean(H2) + (1 - rho) * mean(D2) + e,
    e ~ N(0, 2 rho (1 - rho) s2 / m),

where the added noise restores the variance of a group mean of m units that
averaging two group means removes, so a graded treated group is no less
noisy than a real one. Its truth is rho for every gene.

For every experiment it records the graded model's reading
(ebrescue.fit_graded: the mean rescue fraction, the share of genes recovered
at least halfway, the extra treated-group variance and the refractory list),
and the per-gene posterior against the truth; for the graded experiments
also the two-state reading (pi_ebk), the calibrated position and the band,
which the mosaic experiments already have in eb_validation_raw.csv.

    python run_graded_validation.py [workers]
        -> results/tables/graded_validation_raw.csv
           results/tables/graded_validation_calib.csv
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

from config import TABDIR                                    # noqa: E402
from run_eb_validation import C_EFF, N_SPLITS, PIS, RULES    # noqa: E402

RHOS = (0.25, 0.5, 0.75)
CAL_BINS = np.linspace(0, 1, 11)


def _calib(p, y, tag, key):
    """Reliability counts of a per-gene probability p against the binary
    truth y: per bin, the number of genes, the sum of p and the sum of y."""
    b = np.clip(np.digitize(p, CAL_BINS[1:-1]), 0, len(CAL_BINS) - 2)
    out = []
    for k in range(len(CAL_BINS) - 1):
        s = b == k
        if s.any():
            out.append(dict(**key, model=tag, bin=k, n=int(s.sum()),
                            sum_p=float(p[s].sum()), sum_y=float(y[s].sum())))
    return out


def one(args):
    path, which = args
    from calls import calls, rates, simulate_rates
    from deconv import npmle
    from ebayes import fit_prior
    from ebrescue import (components, fdp_list, fit_graded, fit_pi,
                          fit_pi_tau, posterior, posterior_graded)
    from run_corpus import prepare, seed_of
    from sham2 import split_units

    gse = path.stem
    lx, st, nH, nD = prepare(path)
    rng = np.random.default_rng(seed_of(gse) + 7)      # as run_eb_validation
    rows, cal = [], []
    for k in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            break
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
        sig = np.sqrt(s2m)
        x = (d - h) / sig
        dfe = dft if dft < 1e5 else None
        grid_t, w_t = npmle(x, 2 / m, n_grid=121, df=dfe)
        th, td = A["H2"].mean(1), A["D2"].mean(1)
        p_d = 2 * stats.t.sf(np.abs(x) / np.sqrt(2 / m), dft)
        sel = p_d < 0.05
        fseed = seed_of(gse) + 100 * k

        def graded_reading(t, truth_gene, kind, truth, extra):
            y = (t - h) / sig
            fg = fit_graded(x, y, grid_t, w_t, m, m, m, df=dfe, c_eff=C_EFF,
                            seed=fseed)
            po = posterior_graded(fg)
            ok = fg["ok"]
            s = sel[ok]
            lst = fdp_list(po["p_refractory"], 0.10)
            tg = truth_gene[ok]
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = np.clip((d - t) / (d - h), 0, 1)[ok]
            row = dict(gse=gse, set=which, split=k, m=m, kind=kind,
                       truth=truth, n_p05=int(sel.sum()),
                       rho_bar=fg["rho_bar"], share_half=fg["share_half"],
                       share_full=fg["share_full"], tau_g=fg["tau"],
                       g_list_n=int(lst.sum()),
                       # listed genes that in truth recovered at least half
                       g_list_fdp=(float((tg[lst] >= 0.5).mean())
                                   if lst.any() else np.nan),
                       gene_mae_post=(float(np.abs(po["rho_mean"][s] -
                                                   tg[s]).mean())
                                      if s.any() else np.nan),
                       gene_mae_raw=(float(np.nanmean(np.abs(raw[s] - tg[s])))
                                     if s.any() else np.nan),
                       gene_cov90=(float(((po["rho_lo"][s] <= tg[s] + 1e-9) &
                                          (tg[s] <= po["rho_hi"][s] + 1e-9))
                                         .mean()) if s.any() else np.nan),
                       gene_p_half=(float(po["p_half"][s].mean())
                                    if s.any() else np.nan),
                       **extra)
            key = dict(gse=gse, split=k, kind=kind, truth=truth)
            if s.sum() >= 20 and kind == "mosaic" and 0 < truth < 1:
                cal.extend(_calib(po["p_half"][s], (tg[s] >= 0.5)
                                  .astype(float), "graded", key))
                # the two-state posterior of being rescued, same genes
                comp = components(x[ok], y[ok], grid_t, w_t, m, m, m, C_EFF,
                                  df=dfe)
                p2 = posterior(comp, fit_pi(comp["L_c"], comp["L_n"]))
                cal.extend(_calib(p2["p_rescued"][s], (tg[s] >= 0.5)
                                  .astype(float), "two-state", key))
            return row

        # mosaic experiments: the draws of run_eb_validation, in its order
        for pi in PIS:
            pick = rng.random(len(h)) < pi           # True: gene rescued
            t = np.where(pick, th, td)
            rows.append(graded_reading(t, pick.astype(float), "mosaic", pi,
                                       {}))
        # graded experiments, from a generator of their own
        band = None
        g_rng = np.random.default_rng(seed_of(gse) + 1000 + k)
        for rho in RHOS:
            e = g_rng.normal(0, 1, len(h)) * np.sqrt(
                2 * rho * (1 - rho) * s2m / m)
            t = rho * th + (1 - rho) * td + e
            if band is None:
                grid, w = npmle(x, 2 / m)
                band = simulate_rates(grid, w, m, m, m, d0, n_genes=30000,
                                      seed=seed_of(gse) + k)
            g, r = calls(h, d, t, s2m, dft, m, m, m)
            obs = rates(g, r)
            pos = []
            for rule in RULES:
                fl, ce = band[f"p05_{rule}_n"], band[f"p05_{rule}_c"]
                ob = obs[f"p05_{rule}"]
                pos.append((ob - fl) / (ce - fl)
                           if np.isfinite(ob) and ce - fl > 0.05 else np.nan)
            y = (t - h) / sig
            p_k, tau2, _ = fit_pi_tau(x, y, grid_t, w_t, m, m, m, C_EFF,
                                      df=dfe)
            extra = dict(position=(float(np.nanmean(pos))
                                   if np.isfinite(pos).any() else np.nan),
                         band=float(np.mean([band[f"p05_{u}_c"] -
                                             band[f"p05_{u}_n"]
                                             for u in RULES])),
                         pi_ebk=p_k, tau_ebk=tau2 * m,
                         n_fdr05=obs["n_fdr05"])
            rows.append(graded_reading(t, np.full(len(h), rho), "graded", rho,
                                       extra))
    return rows, cal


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
    # the largest datasets first, so the pool does not end on one straggler
    jobs.sort(key=lambda j: -j[0].stat().st_size)
    print(f"{len(jobs)} series with at least 3 units per half", flush=True)
    rows, cal = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, c in ex.map(one, jobs):
            rows.extend(r)
            cal.extend(c)
            if r:
                print(f"  {r[0]['gse']}: {len(r)} experiments", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "graded_validation_raw.csv", index=False)
    pd.DataFrame(cal).to_csv(TABDIR / "graded_validation_calib.csv",
                             index=False)
    pd.set_option("display.width", 220)
    print(df.groupby(["kind", "truth"])[["rho_bar", "share_half", "tau_g",
                                         "pi_ebk", "position"]]
          .median().round(3))
    df["err"] = df["rho_bar"] - df["truth"]
    print(df.groupby(["kind", "truth"])["err"].agg(["mean", "std"]).round(3))
    print(f"written -> {TABDIR / 'graded_validation_raw.csv'}")
