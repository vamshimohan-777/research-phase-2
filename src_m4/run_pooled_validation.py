"""Validate the pooled (signature-level) estimands on known-truth nulls.

Within a symmetric split, the treated arm T is a held-out half of the healthy
arm (truth: complete rescue) or of the disease arm (truth: no rescue), with
shared reference arms H1 and D1. The gene set is fixed in advance: genes
passing a disease gate (BH FDR < 0.05) on H1 versus D1 only, and an estimate
is reported only if at least MIN_SET genes pass.

Estimands of the pooled rescue:

  slope_naive      1 - b, b the OLS slope of r-hat = T - H on delta-hat = D - H
  slope_corrected  1 - b*, with errors-in-variables AND shared-arm correction:
                     b* = [Cov(r,d) - s2/n_H] / [Var(d) - s2(1/n_D + 1/n_H)]
                   because r-hat and delta-hat share the H arm. Truth: 1 under
                   complete rescue, 0 under none.
  pi_naive(k)      share of observed residuals inside k residual SDs
  pi_mom(k)        moment-corrected normal estimate of Pr(|r| < k)
  pi_npmle(k)      the same from a nonparametric (NPMLE) deconvolution
                   Under complete rescue the true pi is exactly 1.

Uncertainty: units, not genes. Each bootstrap resamples the units of H1, D1
and T with replacement and recomputes everything, gene set included.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from deconv import npmle
from ebayes import bh_fdr

MIN_SET = 100
K = 1.0


def estimands(Hm, Dm, Tm):
    """Hm, Dm, Tm: genes x units arrays for the three arms."""
    nH, nD, nT = Hm.shape[1], Dm.shape[1], Tm.shape[1]
    h, d, t = Hm.mean(1), Dm.mean(1), Tm.mean(1)
    ss = ((Hm - h[:, None]) ** 2).sum(1) + ((Dm - d[:, None]) ** 2).sum(1)
    s2 = ss / (nH + nD - 2)
    if not np.all(np.isfinite(s2)) or np.median(s2) <= 0:
        return None                     # degenerate resample (duplicated units)
    delta = d - h
    with np.errstate(divide="ignore", invalid="ignore"):
        p = 2 * stats.t.sf(np.abs(delta / np.sqrt(s2 * (1 / nH + 1 / nD))),
                           nH + nD - 2)
    p = np.where(np.isfinite(p), p, 1.0)
    g = (bh_fdr(p) < 0.05) & (s2 > 0)
    if g.sum() < MIN_SET:
        return None
    dl, r, sv = delta[g], (t - h)[g], s2[g]
    sbar = sv.mean()
    # slopes
    C = np.cov(np.vstack([r, dl]))
    b_naive = C[0, 1] / C[1, 1]
    num = C[0, 1] - sbar / nH
    den = C[1, 1] - sbar * (1 / nD + 1 / nH)
    b_corr = num / den if den > 1e-9 else np.nan
    # pi on the residual, in residual-SD units
    z = r / np.sqrt(sv)
    vr = 1 / nT + 1 / nH
    var_true = max(np.var(z, ddof=1) - vr, 1e-8)
    pi_mom = 2 * stats.norm.cdf(K / np.sqrt(var_true)) - 1
    grid, w = npmle(z, vr, n_grid=161, iters=300)
    pi_np = float(w[np.abs(grid) < K].sum())
    return dict(n_set=int(g.sum()),
                slope_naive=1 - b_naive, slope_corrected=1 - b_corr,
                pi_naive=float(np.mean(np.abs(z) < K)),
                pi_mom=float(pi_mom), pi_npmle=pi_np)


def validate(logx, st, n_splits=8, n_boot=60, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    X = logx.to_numpy(float)
    Hc = np.where(st["arm"].to_numpy() == "H")[0]
    Dc = np.where(st["arm"].to_numpy() == "D")[0]
    m = min(len(Hc), len(Dc)) // 2
    if m < 3:
        # a unit bootstrap needs >= 3 units per arm: with 2, resampling with
        # replacement duplicates a unit too often for a usable interval
        return None
    rows = []
    for s in range(n_splits):
        hp, dp = rng.permutation(Hc), rng.permutation(Dc)
        H1, H2, D1, D2 = hp[:m], hp[m:2 * m], dp[:m], dp[m:2 * m]
        for truth, T in (("complete", H2), ("none", D2)):
            est = estimands(X[:, H1], X[:, D1], X[:, T])
            if est is None:
                continue
            boots = []
            for _ in range(n_boot):
                bH = rng.choice(H1, m, replace=True)
                bD = rng.choice(D1, m, replace=True)
                bT = rng.choice(T, m, replace=True)
                e = estimands(X[:, bH], X[:, bD], X[:, bT])
                if e is not None:
                    boots.append(e)
            if len(boots) < 20:
                continue
            bt = pd.DataFrame(boots)
            row = dict(split=s, truth=truth, m=m, n_set=est["n_set"])
            for k in ("slope_naive", "slope_corrected", "pi_naive",
                      "pi_mom", "pi_npmle"):
                lo, hi = np.nanquantile(bt[k], [0.025, 0.975])
                row[k] = est[k]
                row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows) if rows else None


def summarise(res):
    """Bias and coverage against the known truths."""
    out = []
    truth_val = {("complete", "slope_naive"): 1.0,
                 ("complete", "slope_corrected"): 1.0,
                 ("none", "slope_naive"): 0.0,
                 ("none", "slope_corrected"): 0.0,
                 ("complete", "pi_naive"): 1.0,
                 ("complete", "pi_mom"): 1.0,
                 ("complete", "pi_npmle"): 1.0}
    for (truth, k), tv in truth_val.items():
        sub = res[res["truth"] == truth]
        if sub.empty:
            continue
        cov = np.mean((sub[f"{k}_lo"] <= tv) & (sub[f"{k}_hi"] >= tv))
        out.append(dict(truth=truth, estimand=k, true_value=tv,
                        mean_estimate=sub[k].mean(),
                        bias=sub[k].mean() - tv,
                        coverage_95=cov, n=len(sub)))
    return pd.DataFrame(out)


def _corpus_one(path):
    from run_corpus import prepare
    lx, st, nH, nD = prepare(path)
    r = validate(lx, st, n_splits=5, n_boot=40,
                 seed=int(path.stem[3:]) % 2**31)
    if r is None:
        return None
    r["study"] = path.stem
    return r


def run_corpus_mode(which="general", max_series=48, workers=12):
    """Validate on corpus series with at least 3 units per null arm."""
    from concurrent.futures import ProcessPoolExecutor
    from run_corpus import SETS
    src, _, res_name = SETS[which]
    res_tab = pd.read_csv(TABDIR / res_name)
    okk = res_tab[(res_tab["status"] == "ok") & (res_tab["m"] >= 3)]
    if which == "ndd":
        cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
        okk = okk[okk["gse"].isin(cur.loc[cur["decision"] == "include",
                                          "gse"])]
    paths = [src / f"{g}.npz" for g in okk.sort_values("gse")["gse"]][:max_series]
    print(f"validating on {len(paths)} corpus series with m >= 3", flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_corpus_one, paths):
            if r is not None:
                out.append(r)
    res = pd.concat(out, ignore_index=True)
    tag = "corpus" if which == "general" else "ndd"
    res.to_csv(TABDIR / f"pooled_validation_{tag}_raw.csv", index=False)
    summ = summarise(res)
    summ.to_csv(TABDIR / f"pooled_validation_{tag}.csv", index=False)
    print(f"\nseries contributing: {res['study'].nunique()}, "
          f"splits: {len(res) // 2}")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    base = res[res["truth"] == "none"][["pi_naive", "pi_mom", "pi_npmle",
                                        "slope_corrected"]]
    print("\nuntreated-arm baseline (no therapy):")
    print(base.mean().to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] in ("corpus", "ndd"):
        pd.set_option("display.width", 200)
        run_corpus_mode("general" if _sys.argv[1] == "corpus" else "ndd")
        raise SystemExit(0)
    from ndd_datasets import STUDIES, build
    pd.set_option("display.width", 200)
    allres = []
    for study in STUDIES:
        try:
            lx, st = build(study)
        except Exception:
            continue
        r = validate(lx, st)
        if r is None:
            print(f"  {study.key:<16} too few units or genes to validate")
            continue
        r["study"] = study.key
        allres.append(r)
        print(f"  {study.key:<16} m={int(r['m'].iloc[0])} "
              f"gene set {int(r['n_set'].median())}")
    if not allres:
        raise SystemExit("nothing to validate")
    res = pd.concat(allres, ignore_index=True)
    res.to_csv(TABDIR / "pooled_validation_raw.csv", index=False)
    summ = summarise(res)
    summ.to_csv(TABDIR / "pooled_validation.csv", index=False)
    print("\n" + "=" * 88)
    print("POOLED ESTIMANDS ON KNOWN-TRUTH NULLS (unit bootstrap)")
    print("=" * 88)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    # untreated-arm baseline: what pi looks like with NO therapy at all
    base = res[res["truth"] == "none"][["pi_naive", "pi_mom", "pi_npmle"]]
    print("\n  untreated-arm baseline (T drawn from disease, no rescue):")
    print(base.mean().to_string(float_format=lambda v: f"{v:.3f}"))
