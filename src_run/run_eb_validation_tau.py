"""Re-score, with the full range of extra treated-group variance, the
validation experiments of run_eb_validation.py whose profiled extra variance
sat at the old upper limit (2 times the variance of the treated group's
mean).

run_eb_validation.py profiled the extra variance over 0 to 2; the readings of
real experiments (run_eb_readings.py) use 0 to 20, because a treated group
from another clone or batch differs from its source by more. Where the
profile peaked inside the old range, extending it cannot move the estimate;
where it sat at the limit, it can. Those experiments are rebuilt here exactly
--- the random generator is replayed in the same order, so splits and gene
assignments are identical --- and re-scored; the other columns of the
validation table are untouched.

    python run_eb_validation_tau.py [workers]
        -> updates results/tables/eb_validation_raw.csv (pi_ebk, tau_ebk,
           ebk_list_n, ebk_list_fdp), keeping the old values as *_tau2
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import TABDIR
from run_eb_validation import C_EFF, N_SPLITS, PIS


def one(args):
    path, todo = args
    from deconv import npmle
    from ebayes import fit_prior
    from ebrescue import fdp_list, fit_pi_tau, posterior
    from run_corpus import prepare, seed_of
    from sham2 import split_units
    gse = path.stem
    lx, st, nH, nD = prepare(path)
    rng = np.random.default_rng(seed_of(gse) + 7)
    out = []
    for k in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            break
        H1, H2, D1, D2 = sp
        m = len(H1)
        A = {n_: lx[c].to_numpy(float) for n_, c in
             (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
        need = [pi for pi in PIS if (k, pi) in todo]
        if need:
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
            dfe = dft if dft < 1e5 else None
            grid_t, w_t = npmle((d - h) / sig, 2 / m, n_grid=121, df=dfe)
            x = (d - h) / sig
        th, td = A["H2"].mean(1), A["D2"].mean(1)
        for pi in PIS:
            pick = rng.random(len(th)) < pi       # same draws as the run
            if (k, pi) not in todo:
                continue
            t = np.where(pick, th, td)
            y = (t - h) / sig
            p_k, tau2, comp = fit_pi_tau(x, y, grid_t, w_t, m, m, m, C_EFF,
                                         df=dfe)
            lst = fdp_list(posterior(comp, p_k)["p_refractory"], 0.10)
            out.append(dict(gse=gse, split=k, pi=pi, pi_ebk=p_k,
                            tau_ebk=tau2 * m, ebk_list_n=int(lst.sum()),
                            ebk_list_fdp=(float(pick[lst].mean())
                                          if lst.any() else np.nan)))
    return out


if __name__ == "__main__":
    from run_corpus import SETS
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    f = TABDIR / "eb_validation_raw.csv"
    v = pd.read_csv(f)
    capped = v[v["tau_ebk"] >= 1.99]
    print(f"{len(capped)} of {len(v)} experiments at the old limit, in "
          f"{capped['gse'].nunique()} datasets", flush=True)
    src = {}
    for which in ("ndd", "general"):
        for p in SETS[which][0].glob("GSE*.npz"):
            src.setdefault(p.stem, p)
    jobs = [(src[g], set(zip(s["split"], s["pi"])))
            for g, s in capped.groupby("gse")]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, jobs):
            rows.extend(r)
    new = pd.DataFrame(rows)
    key = ["gse", "split", "pi"]
    cols = ["pi_ebk", "tau_ebk", "ebk_list_n", "ebk_list_fdp"]
    for c in cols:
        if f"{c}_tau2" not in v.columns:
            v[f"{c}_tau2"] = v[c]
    v = v.set_index(key)
    new = new.set_index(key)
    v.loc[new.index, cols] = new[cols]
    v.reset_index().to_csv(f, index=False)
    moved = (v.loc[new.index, "tau_ebk"] > 2.01).mean()
    print(f"re-scored {len(new)}; the profile moved beyond the old limit in "
          f"{moved:.1%} of them")
    print(f"updated -> {f}")
