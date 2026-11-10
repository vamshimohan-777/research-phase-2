"""Graded truth with real noise (analysis plan v10, section 3.7; A8).

Version 9 built its graded treated arms on the log scale and added Gaussian
noise to restore the variance of a group mean (run_graded_validation.py).
Here the treated arm is built from the counts of the held-out samples by
binomial thinning (build_planted.treated; Gerard 2020), so it keeps their
real biological and counting noise. Each human neurodevelopmental dataset
with at least 3 samples per half is split 8 times, as in version 9 (the
largest balanced halves), and every split gets four truths:

  common   rho in {0.25, 0.5, 0.75} for every gene
  beta     rho_g ~ Beta(2, 2) (mean 0.5), drawn independently of every gene
           property

Each experiment is normalised and read as a real one:
- the graded model (rho_bar, tau);
- the two-state model with tau profiled (pi_ebk);
- the calibrated position of the four criteria against the floor and ceiling
  simulated at the same design;
- the band.

The truth of an experiment is the mean planted rho over its disease-affected
genes (P(|delta| >= 0.5 SD | x) >= 0.5), which is rho itself for a common
truth. The fit rule's threshold is applied when it has been frozen
(v10_fit_rule.json).

    python run_thinned_validation.py [workers]
        -> results/tables/v10_thinned_validation_raw.csv
           results/tables/v10_thinned_estimators.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json                                                   # noqa: E402
import sys                                                    # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from config import DATA_PROC, TABDIR                          # noqa: E402

N_SPLITS = 8
COMMON = (0.25, 0.5, 0.75)
BETA_AB = (2.0, 2.0)
C_EFF = 0.5


def band_of(x, m, d0, seed):
    """Floors and ceilings of the four criteria simulated at the design."""
    from calls import simulate_rates
    from deconv import npmle
    grid, w = npmle(x, 2 / m)
    return simulate_rates(grid, w, m, m, m, d0 if np.isfinite(d0) else 0.0,
                          n_genes=30000, seed=seed)


def standardised(H, D):
    """The disease contrast x and the moderated prior df d0 of a reference
    pair (as read() computes them)."""
    from ebayes import fit_prior
    m = H.shape[1]
    df = 2 * (m - 1)
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    s2m = ((d0 * s02 + df * s2) / (d0 + df) if np.isfinite(d0)
           else np.full_like(s2, s02))
    return (D.mean(1) - H.mean(1)) / np.sqrt(s2m), d0


def read(H, D, T, seed, band=None):
    """Every reading of one experiment (genes x samples, log scale). band,
    the floors and ceilings simulated at the design, depends on H and D only
    and may be passed in when several treated arms share them."""
    from calls import RULES, calls, rates, simulate_rates
    from deconv import npmle
    from ebayes import fit_prior
    from ebrescue import _prune, fit_graded, fit_pi_tau
    from scipy import stats
    m = H.shape[1]
    df = 2 * (m - 1)
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2m, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    else:
        s2m, dft = np.full_like(s2, s02), 1e6
    sig = np.sqrt(s2m)
    h, d, t = H.mean(1), D.mean(1), T.mean(1)
    x, y = (d - h) / sig, (t - h) / sig
    dfe = dft if dft < 1e5 else None
    grid_t, w_t = npmle(x, 2 / m, n_grid=121, df=dfe)
    fg = fit_graded(x, y, grid_t, w_t, m, m, m, df=dfe, c_eff=C_EFF,
                    seed=seed)
    p_k, tau2, _ = fit_pi_tau(x, y, grid_t, w_t, m, m, m, C_EFF, df=dfe)
    if band is None:
        band = band_of(x, m, d0, seed)
    g, r = calls(h, d, t, s2m, dft, m, m, m)
    obs = rates(g, r)
    pos = []
    for rule in RULES:
        fl, ce = band[f"p05_{rule}_n"], band[f"p05_{rule}_c"]
        ob = obs[f"p05_{rule}"]
        pos.append((ob - fl) / (ce - fl)
                   if np.isfinite(ob) and ce - fl > 0.05 else np.nan)
    gr, ww = _prune(grid_t, w_t)
    sd = np.sqrt(2 / m)
    u = (x[:, None] - gr[None, :]) / sd
    px = (stats.t.pdf(u, dfe) if dfe else stats.norm.pdf(u)) * ww[None, :]
    post = px / np.maximum(px.sum(1, keepdims=True), 1e-300)
    p_aff = (post * (np.abs(gr) >= 0.5)[None, :]).sum(1)
    return dict(rho_bar=fg["rho_bar"], share_half=fg["share_half"],
                tau_g=fg["tau"], pi_ebk=p_k, tau_ebk=tau2 * m,
                position=(float(np.nanmean(pos)) if np.isfinite(pos).any()
                          else np.nan),
                band=float(np.mean([band[f"p05_{u_}_c"] - band[f"p05_{u_}_n"]
                                    for u_ in RULES])),
                n_fdr05=obs["n_fdr05"]), p_aff


def one(gse):
    from build_planted import _logx, treated
    from run_corpus import seed_of
    from sham2 import split_units
    z = np.load(DATA_PROC / "ndd_corpus" / f"{gse}.npz", allow_pickle=False)
    C = z["counts"].astype(np.int64)
    arm = z["arm"].astype(str)
    lib = C.sum(0)
    keep = ((C / lib * 1e6) >= 1).sum(1) >= min((arm == "H").sum(),
                                                 (arm == "D").sum())
    C = C[keep]
    st = pd.DataFrame({"arm": arm, "donor": np.arange(len(arm))},
                      index=[f"s{i}" for i in range(len(arm))])
    rng = np.random.default_rng(seed_of(gse) + 50007)
    cpm = C / C.sum(0) * 1e6
    rows = []
    for k in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            break
        H1, H2, D1, D2 = ([int(c[1:]) for c in part] for part in sp)
        m = len(H1)
        mh, md = cpm[:, H2].mean(1) + 1e-3, cpm[:, D2].mean(1) + 1e-3
        delta = np.log(md / mh)
        truths = [("common", r_, np.full(len(delta), r_)) for r_ in COMMON]
        truths.append(("beta", 0.5, rng.beta(*BETA_AB, size=len(delta))))
        for kind, nominal, rho_g in truths:
            truth = dict(up=delta > 0,
                         p_up=np.exp(-rho_g * np.maximum(delta, 0)),
                         p_down=np.exp(-(1 - rho_g) * np.maximum(-delta, 0)))
            T = treated(C[:, H2], C[:, D2], truth, "graded", rng)
            X = _logx(np.column_stack([C[:, H1], C[:, D1], T]))
            res, p_aff = read(X[:, :m], X[:, m:2 * m], X[:, 2 * m:],
                              seed_of(gse) + 100 * k)
            aff = p_aff >= 0.5
            rows.append(dict(gse=gse, split=k, m=m, kind=kind,
                             nominal=nominal,
                             truth=float(rho_g[aff].mean()) if aff.any()
                             else float(nominal),
                             n_affected=int(aff.sum()), **res))
    return rows


def summarise(d):
    rule = TABDIR / "v10_fit_rule.json"
    tau_star = (float(json.loads(rule.read_text())["threshold"])
                if rule.exists() else np.nan)
    d = d.copy()
    d["position_clipped"] = d["position"].clip(0, 1)
    d["constant"] = 0.5
    d["power_ok"] = d["band"] >= 0.25
    d["fit_ok"] = d["tau_g"] <= tau_star if np.isfinite(tau_star) else True
    ests = ["rho_bar", "pi_ebk", "position", "position_clipped", "constant"]
    rows = []
    scopes = [("all", d), ("answered", d[d["power_ok"] & d["fit_ok"]])]
    scopes += [(f"kind={k}", x) for k, x in d.groupby("kind")]
    scopes += [(f"truth={t}", x) for t, x in
               d[d["kind"] == "common"].groupby("nominal")]
    scopes += [(f"band={b}", x) for b, x in
               d.groupby(pd.cut(d["band"], [-9, 0.15, 0.25, 0.4, 0.6, 9],
                                labels=["<0.15", "0.15-0.25", "0.25-0.4",
                                        "0.4-0.6", ">0.6"]), observed=True)]
    for scope, s in scopes:
        ok = s[ests].notna().all(axis=1)
        s = s[ok]
        if s.empty:
            continue
        const = float((s["constant"] - s["truth"]).abs().mean())
        for e in ests:
            err = s[e] - s["truth"]
            rows.append(dict(scope=scope, estimator=e, n=len(s),
                             mae=float(err.abs().mean()),
                             bias=float(err.mean()),
                             skill=1 - float(err.abs().mean()) / const
                             if const > 0 else np.nan))
    out = pd.DataFrame(rows)
    # the fit rule should not fire: thinning keeps the treated group's noise
    out["tau_star"] = tau_star
    out["share_flagged"] = (float((~d["fit_ok"]).mean())
                            if np.isfinite(tau_star) else np.nan)
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    corpus = pd.read_csv(TABDIR / "v3_ndd_corpus.csv")
    ok = corpus[np.minimum(corpus["n_H"], corpus["n_D"]) >= 6]
    jobs = list(ok.sort_values("n_H", ascending=False)["gse"])
    print(f"{len(jobs)} datasets with at least 3 samples per half",
          flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, jobs):
            rows.extend(r)
            if r:
                print(f"  {r[0]['gse']}: {len(r)} experiments", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(TABDIR / "v10_thinned_validation_raw.csv", index=False)
    out = summarise(d)
    out.to_csv(TABDIR / "v10_thinned_estimators.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.pivot(index="scope", columns="estimator", values="mae")
          .round(3).to_string())
