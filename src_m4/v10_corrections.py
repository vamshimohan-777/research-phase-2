"""Version-10 corrections and the design result (analysis plan v10, sections
3.1 and 3.8).

  classifiers  (3.1a) per-dataset paired differences in AUC between each
               trained classifier and the rescue fraction: median gain with
               a bootstrap 95% CI over datasets, Wilcoxon signed-rank and
               sign tests
  allocation   (3.8) AUC* = Phi(|delta| / sqrt(2 (1/nT + 1/(nH + nD)))):
               the healthy and disease groups enter only through their
               total. For N = 9 to 24 units, for every split (nH, nD, nT)
               and each of the 26 neurodevelopmental effect distributions,
               the expected share of the genes a study would select
               (p < 0.05, two-sided, H vs D) whose rescue is resolvable
               (AUC* >= 0.80), and the expected number of such genes per
               1,000; the split maximising the latter is reported.

    python v10_corrections.py classifiers|allocation
        -> results/tables/v10_classifier_paired.csv
           results/tables/v10_allocation.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, RANDOM_SEED, TABDIR


def classifiers():
    d = pd.read_csv(TABDIR / "ml_calls_by_dataset.csv")
    rng = np.random.default_rng(RANDOM_SEED + 31)
    rows = []
    for m in ("logistic", "boosted trees", "neural network"):
        g = (d[m] - d["rho"]).to_numpy()
        boot = [np.median(rng.choice(g, len(g))) for _ in range(4000)]
        nz = g[g != 0]
        rows.append(dict(model=m, datasets=len(g), median_gain=float(np.median(g)),
                         ci_lo=float(np.quantile(boot, 0.025)),
                         ci_hi=float(np.quantile(boot, 0.975)),
                         mean_gain=float(g.mean()),
                         better_by_001=int((g > 0.01).sum()),
                         worse_by_001=int((g < -0.01).sum()),
                         p_wilcoxon=float(stats.wilcoxon(d[m], d["rho"]).pvalue),
                         p_sign=float(stats.binomtest(int((nz > 0).sum()),
                                                      len(nz)).pvalue)))
    out = pd.DataFrame(rows)
    out.to_csv(TABDIR / "v10_classifier_paired.csv", index=False)
    print(out.to_string(index=False))


def auc_star(delta, nH, nD, nT):
    return stats.norm.cdf(np.abs(delta) /
                          np.sqrt(2.0 * (1.0 / nT + 1.0 / (nH + nD))))


def allocation():
    corpus = pd.read_csv(TABDIR / "v3_ndd_corpus.csv")
    rows = []
    for gse in corpus["gse"]:
        z = np.load(DATA_PROC / "ndd_corpus_deconv" / f"{gse}.npz")
        grid, w = z["grid"], z["w"]
        for N in range(9, 25):
            for nT in range(2, N - 3):
                for nH in range(2, N - nT - 1):
                    nD = N - nT - nH
                    if nD < 2:
                        continue
                    se = np.sqrt(1.0 / nH + 1.0 / nD)
                    crit = stats.t.isf(0.025, nH + nD - 2)
                    zt = np.abs(grid) / se
                    p_sel = stats.norm.sf(crit - zt) + stats.norm.cdf(-crit - zt)
                    res = auc_star(grid, nH, nD, nT) >= 0.80
                    sel = float((w * p_sel).sum())
                    good = float((w * p_sel * res).sum())
                    rows.append(dict(gse=gse, N=N, n_H=nH, n_D=nD, n_T=nT,
                                     selected=sel, resolvable_selected=good,
                                     share=good / sel if sel > 0 else np.nan))
    d = pd.DataFrame(rows)
    d.to_csv(TABDIR / "v10_allocation_raw.csv.gz", index=False)
    cat = pd.read_csv(TABDIR / "v3_ndd_categories.csv").set_index("gse")
    d["category"] = d["gse"].map(cat["category"])
    summ = []
    for (N, nH, nD, nT), s in d.groupby(["N", "n_H", "n_D", "n_T"]):
        summ.append(dict(N=N, n_H=nH, n_D=nD, n_T=nT,
                         per1000_median=1000 * s["resolvable_selected"].median(),
                         share_median=s["share"].median()))
    summ = pd.DataFrame(summ)
    best = summ.loc[summ.groupby("N")["per1000_median"].idxmax()]
    bal = summ[(summ["n_H"] == summ["n_D"]) & (summ["n_D"] == summ["n_T"])]
    out = best.merge(bal[["N", "per1000_median"]].rename(
        columns={"per1000_median": "balanced_per1000"}), on="N", how="left")
    out.to_csv(TABDIR / "v10_allocation.csv", index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


def estimators():
    """(3.1b) Experiment-level estimators on the labelled experiments:
    graded model, two-state model, calibrated position (unclipped and
    clipped to [0, 1]) and a constant 0.5; MAE and skill against the
    constant, overall, by kind and by band."""
    from run_selective import validation_frame
    d = validation_frame()
    d = d[d[["rho_bar", "pi_ebk", "position"]].notna().all(axis=1)].copy()
    d["position_clipped"] = d["position"].clip(0, 1)
    d["constant"] = 0.5
    d["band_bin"] = pd.cut(d["band"], [-9, 0.15, 0.25, 0.4, 0.6, 9],
                           labels=["<0.15", "0.15-0.25", "0.25-0.4",
                                   "0.4-0.6", ">0.6"])
    ests = ["rho_bar", "pi_ebk", "position", "position_clipped", "constant"]
    rows = []
    for scope, s in [("all", d)] + [(f"kind={k}", x) for k, x in
                                    d.groupby("kind")] + \
            [(f"band={b}", x) for b, x in d.groupby("band_bin", observed=True)]:
        const = float((s["constant"] - s["truth"]).abs().mean())
        for e in ests:
            mae = float((s[e] - s["truth"]).abs().mean())
            rows.append(dict(scope=scope, estimator=e, n=len(s), mae=mae,
                             skill=1 - mae / const))
    out = pd.DataFrame(rows)
    out.to_csv(TABDIR / "v10_estimators.csv", index=False)
    print(out.pivot(index="scope", columns="estimator", values="mae")
          .round(3).to_string())


def fcr():
    """(3.1d) False-coverage-rate-adjusted intervals (Benjamini and
    Yekutieli 2005) for every NDD treatment experiment read in version 10
    (v10_lik_experiments.csv): R answered of m read, level 1 - R q / m,
    q = 0.05; intervals from the labelled experiments passing the fit rule
    with a similar band (run_selective.interval), as for the 95% ones.
    Also (3.1c) the answered set and FCR exclusions at the 97.5th and 99.5th
    percentile thresholds, and (3.1d) a series-level summary."""
    from run_selective import interval, validation_frame
    from treatment_classes import EXCLUDED_FROM_MODEL
    rule = pd.read_json(TABDIR / "v10_fit_rule.json", typ="series")
    e = pd.read_csv(TABDIR / "v10_lik_experiments.csv")
    e = e[~e["key"].isin(EXCLUDED_FROM_MODEL)].copy()
    pool = validation_frame()
    m, q = len(e), 0.05
    sens = []
    for name, col in (("q99", "threshold"), ("q975", "threshold_q975"),
                      ("q995", "threshold_q995")):
        tau_star = float(rule[col])
        pool_fit = pool[pool["tau_g"] <= tau_star]
        ans = e["power_ok"].astype(bool) & (e["tau"] <= tau_star)
        R = int(ans.sum())
        level = 1 - R * q / m
        levels = (("95", 0.95), ("fcr", level), ("99", 0.99))             if name == "q99" else (("fcr", level),)
        for tag, lev in levels:
            lo, hi = [], []
            for _, r in e.iterrows():
                a, b = interval(r["rho_bar"], r["band"], pool_fit,
                                "err_rho_bar", level=lev)
                lo.append(a)
                hi.append(b)
            sfx = tag if name == "q99" else f"{tag}_{name}"
            e[f"lo_{sfx}"], e[f"hi_{sfx}"] = lo, hi
            # reported within the parameter space (amendment 1, N10); the
            # decisions below use the same ends, so they are unchanged
            e[f"lo_{sfx}_rep"] = np.clip(e[f"lo_{sfx}"], 0.0, 1.0)
            e[f"hi_{sfx}_rep"] = np.clip(e[f"hi_{sfx}"], 0.0, 1.0)
            e[f"excl_none_{sfx}"] = ans & (e[f"lo_{sfx}"] > 0)
            e[f"excl_full_{sfx}"] = ans & (e[f"hi_{sfx}"] < 1)
        if name == "q99":
            e["answered"] = ans
            e["fcr_level"] = level
        else:
            e[f"answered_{name}"] = ans
        sens.append(dict(threshold=name, tau_star=tau_star, read=m,
                         answered=R, fcr_level=level,
                         excl_none=int(e[f"excl_none_fcr" + (
                             "" if name == "q99" else f"_{name}")].sum()),
                         excl_full=int(e[f"excl_full_fcr" + (
                             "" if name == "q99" else f"_{name}")].sum())))
    e.to_csv(TABDIR / "v10_readings_fcr.csv", index=False)
    sens = pd.DataFrame(sens)
    sens.to_csv(TABDIR / "v10_readings_fcr_thresholds.csv", index=False)
    srows = []
    for sid, g in e.groupby("series"):
        a = g[g["answered"]]
        srows.append(dict(series=sid, experiments=len(g), answered=len(a),
                          any_excl_none=bool(a["excl_none_fcr"].any()),
                          all_answered_excl_none=(bool(a["excl_none_fcr"]
                                                       .all()) if len(a)
                                                  else False),
                          causal=bool((g["treatment_class"] == "causal")
                                      .any())))
    ser = pd.DataFrame(srows).set_index("series")
    ser.to_csv(TABDIR / "v10_readings_fcr_series.csv")
    print(sens.to_string(index=False))
    for tag in ("95", "fcr", "99"):
        print(f"  {tag}: exclude no rescue {int(e[f'excl_none_{tag}'].sum())}, "
              f"exclude complete {int(e[f'excl_full_{tag}'].sum())}")
    print(f"series: {len(ser)}, with an answered experiment "
          f"{int((ser['answered'] > 0).sum())}, any excluding no rescue "
          f"{int(ser['any_excl_none'].sum())}")


def restoration():
    """(3.1e) Causal-gene restoration against other treatments: does the
    FCR-adjusted interval exclude no rescue? Fisher exact test over
    answered, unconfounded experiments; permutation of treatment class over
    series (B = 10,000); and the same at 95%."""
    e = pd.read_csv(TABDIR / "v10_readings_fcr.csv")
    e = e[e["answered"] & ~e["confounded"]].copy()
    e["causal"] = e["treatment_class"] == "causal"
    rng = np.random.default_rng(RANDOM_SEED + 41)
    rows = []
    for tag in ("fcr", "95"):
        y = e[f"excl_none_{tag}"].astype(bool)
        tab = pd.crosstab(e["causal"], y).reindex(index=[True, False],
                                                  columns=[True, False],
                                                  fill_value=0)
        p_f = stats.fisher_exact(tab.to_numpy())[1]
        # series-level permutation: classes shuffled across series
        ser = e.groupby("series").agg(causal=("causal", "max"))
        obs = y[e["causal"]].mean() - y[~e["causal"]].mean()
        null = []
        for _ in range(10000):
            perm = pd.Series(rng.permutation(ser["causal"].to_numpy()),
                             index=ser.index)
            c = e["series"].map(perm).astype(bool)
            if c.all() or (~c).all():
                continue
            null.append(y[c].mean() - y[~c].mean())
        null = np.array(null)
        rows.append(dict(level=tag, causal_excl=int(tab.loc[True, True]),
                         causal_n=int(tab.loc[True].sum()),
                         other_excl=int(tab.loc[False, True]),
                         other_n=int(tab.loc[False].sum()),
                         diff=float(obs), p_fisher=float(p_f),
                         p_series_perm=float((1 + (np.abs(null) >= abs(obs))
                                              .sum()) / (1 + len(null)))))
    out = pd.DataFrame(rows)
    out.to_csv(TABDIR / "v10_restoration_test.csv", index=False)
    print(out.to_string(index=False))
    # secondary: meta-regression of the mean rescue fraction on class with
    # series random intercepts (answered, unconfounded experiments)
    import statsmodels.formula.api as smf
    d = e[["rho_bar", "causal", "series"]].dropna().copy()
    d["causal"] = d["causal"].astype(float)
    if d["series"].nunique() >= 3 and d["causal"].nunique() == 2:
        fit = smf.mixedlm("rho_bar ~ causal", d, groups=d["series"]).fit(
            reml=True)
        ci = fit.conf_int().loc["causal"]
        mr = dict(coef=float(fit.params["causal"]), ci_lo=float(ci[0]),
                  ci_hi=float(ci[1]), p=float(fit.pvalues["causal"]),
                  experiments=len(d), series=int(d["series"].nunique()))
        pd.DataFrame([mr]).to_csv(TABDIR / "v10_restoration_metareg.csv",
                                  index=False)
        print("meta-regression:", {k: round(v, 4) for k, v in mr.items()})


def mouse():
    """(Amendment 1, N8a-b) The mouse calibration as a sensitivity analysis
    of H4. The fit-rule threshold is re-estimated as the 99th percentile of
    tau among exchangeable mouse labelled experiments, and the mouse
    treatment experiments are read again with intervals from the mouse
    labelled experiments that pass it, at the primary FCR level.
    Agreement with the primary reading is reported per experiment."""
    from run_selective import interval
    m = pd.read_csv(TABDIR / "v10_mouse_validation_raw.csv")
    ex = m[~m["structured"].astype(bool)]
    tau_m = float(np.quantile(ex["tau_g"].dropna(), 0.99))
    pool_m = m[m["tau_g"] <= tau_m]
    e = pd.read_csv(TABDIR / "v10_readings_fcr.csv")
    level = float(e["fcr_level"].iloc[0])
    mo = e[e["species"] == "mouse"].copy()
    mo["fit_ok_mouse"] = mo["tau"] <= tau_m
    mo["answered_mouse"] = mo["power_ok"].astype(bool) & mo["fit_ok_mouse"]
    lo, hi = [], []
    for _, r in mo.iterrows():
        a, b = interval(r["rho_bar"], r["band"], pool_m, "err_rho_bar",
                        level=level)
        lo.append(a)
        hi.append(b)
    mo["lo_fcr_mouse"], mo["hi_fcr_mouse"] = lo, hi
    mo["excl_none_mouse"] = mo["answered_mouse"] & (mo["lo_fcr_mouse"] > 0)
    mo["excl_full_mouse"] = mo["answered_mouse"] & (mo["hi_fcr_mouse"] < 1)
    cols = ["key", "series", "disorder", "intervention", "rho_bar", "tau",
            "band", "answered", "answered_mouse", "lo_fcr", "hi_fcr",
            "lo_fcr_mouse", "hi_fcr_mouse", "excl_none_fcr",
            "excl_none_mouse", "excl_full_fcr", "excl_full_mouse"]
    mo[[c for c in cols if c in mo.columns]].to_csv(
        TABDIR / "v10_readings_mouse_calibration.csv", index=False)
    summ = dict(tau_star_human=float(e["tau_threshold"].iloc[0])
                if "tau_threshold" in e else np.nan,
                tau_star_mouse=tau_m,
                mouse_labelled=len(m), mouse_exchangeable=len(ex),
                mouse_experiments=len(mo),
                answered_human=int(mo["answered"].sum()),
                answered_mouse=int(mo["answered_mouse"].sum()),
                agree_answered=float((mo["answered"] ==
                                      mo["answered_mouse"]).mean()),
                excl_none_human=int(mo["excl_none_fcr"].sum()),
                excl_none_mouse=int(mo["excl_none_mouse"].sum()),
                agree_excl_none=float((mo["excl_none_fcr"] ==
                                       mo["excl_none_mouse"]).mean()))
    pd.DataFrame([summ]).to_csv(TABDIR / "v10_mouse_calibration_summary.csv",
                                index=False)
    print(pd.Series(summ).to_string())


if __name__ == "__main__":
    {"classifiers": classifiers, "allocation": allocation,
     "estimators": estimators, "fcr": fcr,
     "restoration": restoration, "mouse": mouse}[sys.argv[1]]()
