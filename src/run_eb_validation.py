"""The empirical-Bayes reading (ebrescue.py) tested where the answer is known.

The validation experiments are those of run_position_validation.py, rebuilt
with the same seeds: in each split of a real dataset the treated group is
assembled gene by gene from the held-out healthy half (rescued) for a random
fraction pi of genes and from the held-out disease half (not rescued) for the
rest. For every experiment this records, side by side,

  position    the calibrated position of the reported shares (the paper's
              reading), from the floors and ceilings predicted from H1, D1;
  pi_eb       the empirical-Bayes estimate of the rescued share, and pi_ebk
              the same with extra treated-group variance profiled out;
  per gene    separation of rescued from unrescued genes among disease genes
              at p < 0.05, by the rescue fraction and by the Bayes likelihood
              ratio, with the effect distribution estimated from the
              reference halves (eb) and from all samples (oracle prior);
  lists       the refractory list a study would report (rescue fraction below
              0.5 among disease genes at p < 0.05) and the empirical-Bayes
              list with expected false discovery proportion 10%, each with the
              share of its genes that were in truth rescued.

    python run_eb_validation.py [workers]
        -> results/tables/eb_validation_raw.csv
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
C_EFF = 0.5


def one(args):
    path, which = args
    from calls import calls, rates, simulate_rates
    from deconv import npmle
    from ebayes import fit_prior
    from ebrescue import (components, fdp_list, fit_pi, fit_pi_tau,
                          information, posterior)
    from run_corpus import prepare, seed_of
    from sham2 import auc, split_units

    gse = path.stem
    lx, st, nH, nD = prepare(path)
    X = lx.to_numpy(float)
    # effect distribution from all samples of the dataset: the closest thing
    # to the truth these data hold ("oracle prior")
    Hall = X[:, (st["arm"] == "H").to_numpy()]
    Dall = X[:, (st["arm"] == "D").to_numpy()]
    dfa = nH + nD - 2
    s2a = (((Hall - Hall.mean(1, keepdims=True)) ** 2).sum(1) +
           ((Dall - Dall.mean(1, keepdims=True)) ** 2).sum(1)) / dfa
    d0a, s0a = fit_prior(s2a, dfa)
    s2a = (d0a * s0a + dfa * s2a) / (d0a + dfa) if np.isfinite(d0a) else \
        np.full_like(s2a, s0a)
    xa = (Dall.mean(1) - Hall.mean(1)) / np.sqrt(s2a)
    dfa_t = dfa + d0a if np.isfinite(d0a) else None
    grid_o, w_o = npmle(xa, 1 / nH + 1 / nD, n_grid=121, df=dfa_t)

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
        sig = np.sqrt(s2m)
        # the paper's calibration (normal noise) for the position, and the
        # same deconvolution with t noise for the empirical-Bayes reading,
        # which must allow for the residual SD being estimated
        grid, w = npmle((d - h) / sig, 2 / m)
        dfe = dft if dft < 1e5 else None
        grid_t, w_t = npmle((d - h) / sig, 2 / m, n_grid=121, df=dfe)
        band = simulate_rates(grid, w, m, m, m, d0, n_genes=30000,
                              seed=seed_of(gse) + k)
        th, td = A["H2"].mean(1), A["D2"].mean(1)
        x = (d - h) / sig
        for pi in PIS:
            pick = rng.random(len(h)) < pi           # True: gene rescued
            t = np.where(pick, th, td)
            g, r = calls(h, d, t, s2m, dft, m, m, m)
            obs = rates(g, r)
            row = dict(gse=gse, set=which, split=k, m=m, pi=pi,
                       n_p05=obs["n_p05"], n_fdr05=obs["n_fdr05"])
            pos = []
            for rule in RULES:
                fl, ce = band[f"p05_{rule}_n"], band[f"p05_{rule}_c"]
                ob = obs[f"p05_{rule}"]
                pos.append((ob - fl) / (ce - fl)
                           if np.isfinite(ob) and ce - fl > 0.05 else np.nan)
            row["position"] = (float(np.nanmean(pos))
                               if np.isfinite(pos).any() else np.nan)
            row["band"] = float(np.mean([band[f"p05_{u}_c"] -
                                         band[f"p05_{u}_n"] for u in RULES]))
            y = (t - h) / sig
            for tag, (gr, ww) in (("eb", (grid_t, w_t)),
                                  ("or", (grid_o, w_o))):
                comp = components(x, y, gr, ww, m, m, m, C_EFF, df=dfe)
                p_hat = fit_pi(comp["L_c"], comp["L_n"])
                post = posterior(comp, p_hat)
                row[f"pi_{tag}"] = p_hat
                row[f"info_{tag}"] = information(comp["L_c"], comp["L_n"],
                                                 p_hat)
                if tag == "eb":
                    lst = fdp_list(post["p_refractory"], 0.10)
                    row["eb_list_n"] = int(lst.sum())
                    row["eb_list_fdp"] = (float(pick[lst].mean())
                                          if lst.any() else np.nan)
                    row["eb_list_fdp_est"] = (
                        float((1 - post["p_refractory"][lst]).mean())
                        if lst.any() else np.nan)
                    llr_eb = post["llr"]
                else:
                    llr_or = post["llr"]
            # with extra treated-group variance profiled out
            p_k, tau2, comp_k = fit_pi_tau(x, y, grid_t, w_t, m, m, m,
                                           C_EFF, df=dfe)
            post_k = posterior(comp_k, p_k)
            lst = fdp_list(post_k["p_refractory"], 0.10)
            row["pi_ebk"], row["tau_ebk"] = p_k, tau2 * m
            row["ebk_list_n"] = int(lst.sum())
            row["ebk_list_fdp"] = (float(pick[lst].mean()) if lst.any()
                                   else np.nan)
            # per-gene separation within the experiment, disease genes p<0.05
            sel = g["p05"]
            with np.errstate(divide="ignore", invalid="ignore"):
                rho = (d - t) / (d - h)
            if 0 < pi < 1 and sel.sum() >= 40:
                a, b = sel & pick, sel & ~pick
                row["auc_ratio_p05"] = auc(rho[a], rho[b])
                row["auc_llr_eb_p05"] = auc(llr_eb[a], llr_eb[b])
                row["auc_llr_or_p05"] = auc(llr_or[a], llr_or[b])
            # the list a study would report
            nl = sel & (rho < 0.5)
            row["naive_list_n"] = int(nl.sum())
            row["naive_list_fdp"] = (float(pick[nl].mean()) if nl.any()
                                     else np.nan)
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
    print(f"{len(jobs)} series with at least 3 units per half", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "eb_validation_raw.csv", index=False)
    pd.set_option("display.width", 220)
    df["err_pos"] = df["position"] - df["pi"]
    df["err_eb"] = df["pi_eb"] - df["pi"]
    df["err_or"] = df["pi_or"] - df["pi"]
    print(df.groupby("pi")[["position", "pi_eb", "pi_or"]].median().round(3))
    print(df.groupby("pi")[["err_pos", "err_eb", "err_or"]].std().round(3))
    print(df[["auc_ratio_p05", "auc_llr_eb_p05", "auc_llr_or_p05"]]
          .median().round(3))
    print(df.groupby("pi")[["naive_list_fdp", "eb_list_fdp", "eb_list_n",
                            "naive_list_n"]].median().round(3))
    print(f"written -> {TABDIR / 'eb_validation_raw.csv'}")
