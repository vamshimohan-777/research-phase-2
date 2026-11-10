"""Selective reading: an estimate of rescue that knows when not to answer.

An experiment's reading (the graded model's mean rescue fraction, rho_bar;
for comparison the two-state share pi_ebk and the calibrated position) gets a
95% interval from the errors of validation experiments with a similar band
between floor and ceiling, from other datasets (band-conditional split
conformal prediction; analyse_v3.eb_interval). Two rules decide whether a
reading is reported at all; both are fixed on the validation experiments
before any real experiment is read:

  power   the band between floor and ceiling, predicted from the healthy
          and disease groups, is below 0.25, the level the analysis has
          treated as uninformative since its first validation (13 October
          2026; analyse_v3.UNINFORMATIVE_BAND): there one experiment's error
          has an SD of 0.6 or more and validated intervals span every
          possible error, so no reading could exclude either no or complete
          rescue. It is checked before the treated group exists;
  fit     the treated group's extra variance (the graded model's tau, in
          multiples of the variance of its mean) exceeds TAU_Q of the values
          seen where the treated group is exchangeable with the reference
          groups by construction (validation experiments of datasets whose
          within-group check found no structure): it sits apart from both
          reference groups beyond sampling noise.

Scored on the validation experiments (mosaic and graded), leaving one
dataset out, and then applied once to the real controls, the SEQC titration
mixtures and the treatment experiments. A learned selector (gradient-boosted
trees predicting the size of the error from design quantities and tau,
grouped cross-validation over datasets) is compared with the rules on
risk-coverage curves.

    python run_selective.py  ->  results/tables/selective_*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import TABDIR

TAU_Q = 0.99          # quantile of tau among exchangeable experiments
POWER_BAND = 0.25     # analyse_v3.UNINFORMATIVE_BAND
LEVEL = 0.95
BAND_NEAR = 0.10
EST = (("rho_bar", "graded"), ("pi_ebk", "two-state"),
       ("position", "position"))
FEATURES = ["band", "m", "log_n_p05", "log_n_fdr05", "tau_g"]


def validation_frame():
    """Mosaic and graded validation experiments, one row each, with every
    reading and the design quantities."""
    g = pd.read_csv(TABDIR / "graded_validation_raw.csv")
    e = pd.read_csv(TABDIR / "eb_validation_raw.csv")
    e = e.rename(columns={"pi": "truth"})
    mos = g[g["kind"] == "mosaic"].drop(
        columns=["position", "band", "pi_ebk", "tau_ebk", "n_fdr05"],
        errors="ignore").merge(
        e[["gse", "split", "truth", "position", "band", "pi_ebk", "tau_ebk",
           "n_fdr05"]], on=["gse", "split", "truth"], how="left")
    gra = g[g["kind"] == "graded"]
    d = pd.concat([mos, gra], ignore_index=True)
    st = pd.read_csv(TABDIR / "v3_null_calibration.csv")[["gse",
                                                          "structured"]]
    d = d.merge(st, on="gse", how="left")
    d["structured"] = d["structured"].fillna(False).astype(bool)
    d["log_n_p05"] = np.log10(d["n_p05"].clip(lower=1))
    d["log_n_fdr05"] = np.log10(d["n_fdr05"].fillna(0) + 1)
    for est, _ in EST:
        d[f"err_{est}"] = d[est] - d["truth"]
    return d


def interval(est_value, band, pool, col, level=LEVEL):
    near = pool[(pool["band"] - band).abs() <= BAND_NEAR][col].dropna()
    if len(near) < 20 or not np.isfinite(est_value):
        return np.nan, np.nan
    a = (1 - level) / 2
    return (est_value - float(near.quantile(1 - a)),
            est_value - float(near.quantile(a)))


def tau_threshold(d):
    ex = d[~d["structured"]]["tau_g"].dropna()
    return float(np.quantile(ex, TAU_Q)), len(ex)


def add_intervals(d, pool_all, tau_star, lodo=True):
    """Intervals for every estimator: from all calibration experiments, and
    from those passing the fit rule (used for answered readings)."""
    pool_fit = pool_all[pool_all["tau_g"] <= tau_star]
    out = d.copy()
    for est, _ in EST:
        col = f"err_{est}"
        lo, hi, lo_f, hi_f = [], [], [], []
        for _, r in d.iterrows():
            pa = pool_all[pool_all["gse"] != r["gse"]] if lodo else pool_all
            pf = pool_fit[pool_fit["gse"] != r["gse"]] if lodo else pool_fit
            a, b = interval(r[est], r["band"], pa, col)
            c, e = interval(r[est], r["band"], pf, col)
            lo.append(a)
            hi.append(b)
            lo_f.append(c)
            hi_f.append(e)
        out[f"{est}_lo"], out[f"{est}_hi"] = lo, hi
        out[f"{est}_lo_fit"], out[f"{est}_hi_fit"] = lo_f, hi_f
    return out


def gates(d, tau_star):
    """The power rule (band, from the healthy and disease groups) and the
    fit rule (the treated group's extra variance)."""
    power_ok = d["band"] >= POWER_BAND
    fit_ok = d["tau_g"] <= tau_star
    return power_ok, fit_ok


def summarise(d, truth="truth", tag=""):
    rows = []
    for est, name in EST:
        lo, hi = d[f"{est}_lo"], d[f"{est}_hi"]
        lof, hif = d[f"{est}_lo_fit"], d[f"{est}_hi_fit"]
        has = lo.notna() & d[est].notna()
        cov = (lo <= d[truth]) & (d[truth] <= hi)
        cov_f = (lof <= d[truth]) & (d[truth] <= hif)
        err = (d[est] - d[truth]).abs()
        for scope, m in (("all", has),
                         ("answered", has & d["answered"]),
                         ("abstained", has & ~d["answered"]),
                         ("abstained power", has & ~d["power_ok"]),
                         ("abstained fit", has & d["power_ok"] &
                          ~d["fit_ok"])):
            if not m.any():
                continue
            c = cov_f if scope == "answered" else cov
            wd = (hif - lof) if scope == "answered" else (hi - lo)
            rows.append(dict(set=tag, estimator=name, scope=scope,
                             n=int(m.sum()),
                             share=float(m.sum() / max(has.sum(), 1)),
                             coverage=float(c[m].mean()),
                             mae=float(err[m].mean()),
                             width=float(wd[m].median())))
    return pd.DataFrame(rows)


def risk_coverage(d, scores, est="rho_bar", grid=np.linspace(0.05, 1, 20)):
    err = (d[est] - d["truth"]).abs().to_numpy()
    rows = []
    for name, s in scores.items():
        order = np.argsort(-np.asarray(s), kind="stable")
        e = err[order]
        for c in grid:
            k = max(int(round(c * len(e))), 1)
            rows.append(dict(score=name, coverage=float(c),
                             risk=float(e[:k].mean())))
    t = pd.DataFrame(rows)
    aurc = t.groupby("score")["risk"].mean()
    return t, aurc


def learned_selector(d, est="rho_bar", seed=20261016):
    """Gradient-boosted trees predicting |error| from design quantities and
    tau, scored by grouped ten-fold cross-validation over datasets."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    X = d[FEATURES].to_numpy(float)
    y = (d[est] - d["truth"]).abs().to_numpy()
    pred = np.full(len(d), np.nan)
    for tr, te in GroupKFold(n_splits=10).split(X, y, d["gse"]):
        mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05,
                                            max_depth=4, min_samples_leaf=40,
                                            random_state=seed)
        mdl.fit(X[tr], y[tr])
        pred[te] = mdl.predict(X[te])
    return pred


def calibration_lodo():
    """Per-dataset expected calibration error of the per-gene probability of
    recovering at least half, before and after histogram-binning
    recalibration learned on the other datasets (leave one dataset out)."""
    c = pd.read_csv(TABDIR / "graded_validation_calib.csv")
    out = {}
    for model, cm in c.groupby("model"):
        per = cm.groupby(["gse", "bin"])[["n", "sum_p", "sum_y"]].sum()\
            .reset_index()
        tot = per.groupby("bin")[["n", "sum_p", "sum_y"]].sum()
        raw = rec = n_all = 0.0
        for _, s in per.groupby("gse"):
            oth = tot.subtract(s.set_index("bin")[["n", "sum_p", "sum_y"]],
                               fill_value=0)
            rate = oth["sum_y"] / oth["n"]
            for _, r in s.iterrows():
                obs = r["sum_y"] / r["n"]
                raw += r["n"] * abs(r["sum_p"] / r["n"] - obs)
                rec += r["n"] * abs(rate[r["bin"]] - obs)
                n_all += r["n"]
        out[model] = (raw / n_all, rec / n_all)
    return out


def calibration_curve():
    """Reliability of the per-gene posterior of recovering at least half,
    graded and two-state models, pooled over mosaic validation
    experiments (disease genes at p < 0.05)."""
    f = TABDIR / "graded_validation_calib.csv"
    c = pd.read_csv(f)
    t = c.groupby(["model", "bin"])[["n", "sum_p", "sum_y"]].sum()
    t["mean_p"] = t["sum_p"] / t["n"]
    t["obs"] = t["sum_y"] / t["n"]
    t = t.reset_index()
    ece = t.groupby("model").apply(
        lambda s: float((s["n"] * (s["mean_p"] - s["obs"]).abs()).sum() /
                        s["n"].sum()), include_groups=False)
    return t, ece


def real_frame():
    """Real controls and treatment experiments, with the band of each (from
    run_real_controls.py and the cohort positions)."""
    r = pd.read_csv(TABDIR / "eb_readings.csv")
    rc = pd.read_csv(TABDIR / "real_controls.csv").set_index("key")
    cp = pd.read_csv(TABDIR / "v3_cohort_positions.csv").set_index("study")
    band = {**rc["band"].to_dict(), **cp["band"].to_dict()}
    pos = {**rc["position"].to_dict(), **cp["position"].to_dict()}
    r["band"] = r["key"].map(band)
    r["position"] = r["key"].map(pos)
    r["truth"] = np.where(r["kind"] == "positive", 1.0,
                          np.where(r["kind"] == "negative", 0.0, np.nan))
    # the 33 treatment experiments of the paper: not the SMA reference
    # series or the negative-control series
    r["in_cohort"] = (r["kind"] == "treatment") & ~r["source"].isin(
        ["reference", "control"])
    return r


def add_level(d, pool_fit, est="rho_bar", level=0.99):
    """A second interval level for answered readings (robustness)."""
    tag = int(round(level * 100))
    lo, hi = [], []
    for _, r in d.iterrows():
        a, b = interval(r[est], r["band"], pool_fit, f"err_{est}", level)
        lo.append(a)
        hi.append(b)
    d[f"{est}_lo{tag}_fit"], d[f"{est}_hi{tag}_fit"] = lo, hi
    return d


def seqc_frame():
    s = pd.read_csv(TABDIR / "seqc_mixtures.csv")
    s["truth"] = s["truth_mean"].where(s["mixture"].isin(["C", "D"]),
                                       (s["mixture"] == "A").astype(float))
    return s


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    d = validation_frame()
    tau_star, n_ex = tau_threshold(d)
    print(f"{len(d)} validation experiments ({d['gse'].nunique()} datasets);"
          f" fit rule: tau > {tau_star:g} ({TAU_Q:.0%} of {n_ex} "
          "experiments of exchangeable datasets)")
    pool = d[d["m"] <= 4]
    d = add_intervals(d, pool, tau_star, lodo=True)
    d["power_ok"], d["fit_ok"] = gates(d, tau_star)
    d["answered"] = d["power_ok"] & d["fit_ok"]
    d["pred_abs_err"] = learned_selector(d)
    d.to_csv(TABDIR / "selective_validation.csv", index=False)
    s = summarise(d, tag="validation")
    for kind, sub in d.groupby("kind"):
        s = pd.concat([s, summarise(sub, tag=f"validation {kind}")])
    rng = np.random.default_rng(1)
    scores = {"band (power)": d["band"].to_numpy(),
              "learned selector": -d["pred_abs_err"].to_numpy(),
              "rules": (d["answered"].astype(float) + 1e-3 *
                        d["band"]).to_numpy(),
              "random": rng.random(len(d)),
              "oracle": -(d["rho_bar"] - d["truth"]).abs().to_numpy()}
    rc, aurc = risk_coverage(d, scores)
    rc.to_csv(TABDIR / "selective_riskcov.csv", index=False)
    print("\narea under the risk-coverage curve (mean absolute error):")
    print(aurc.round(4).to_string())
    cal, ece = calibration_curve()
    cal.to_csv(TABDIR / "selective_calibration.csv", index=False)
    print("\nper-gene expected calibration error:", ece.round(4).to_dict())
    lodo = calibration_lodo()
    print("per-dataset calibration error, before and after recalibration "
          "learned on the other datasets:",
          {k: tuple(round(x, 4) for x in v) for k, v in lodo.items()})
    # what the power rule's band means for the graded model: the width of
    # its 95% interval, and the SD of one experiment's error, by band
    bgrid = np.round(np.arange(0.02, 0.901, 0.01), 2)
    widths, sds = [], []
    for b in bgrid:
        lo, hi = interval(0.5, b, pool, "err_rho_bar")
        widths.append(hi - lo if np.isfinite(lo) else np.nan)
        near = pool[(pool["band"] - b).abs() <= BAND_NEAR]["err_rho_bar"]
        sds.append(float(near.std()) if len(near) >= 20 else np.nan)
    wb = pd.DataFrame(dict(band=bgrid, width=widths, sd=sds))
    wb.to_csv(TABDIR / "selective_width_by_band.csv", index=False)
    below = wb[wb["band"] < POWER_BAND]
    print(f"power rule: abstain below a band of {POWER_BAND}; there the "
          f"graded model's 95% interval is {below['width'].min():.2f}-"
          f"{below['width'].max():.2f} wide and its error SD "
          f"{below['sd'].min():.2f}-{below['sd'].max():.2f}")
    meta = dict(tau_star=tau_star, tau_q=TAU_Q, n_exchangeable=n_ex,
                band_star=POWER_BAND,
                width_below_power_min=float(below["width"].min()),
                sd_below_power_min=float(below["sd"].min()),
                **{f"aurc_{k}": float(v) for k, v in aurc.items()},
                **{f"ece_{k}": float(v) for k, v in ece.items()},
                **{f"ece_dataset_{k}": float(v[0]) for k, v in lodo.items()},
                **{f"ece_recal_{k}": float(v[1]) for k, v in lodo.items()})

    # real experiments, read once with the rules fixed above
    pool_all = d[d["m"] <= 4]
    r = real_frame()
    r = add_intervals(r, pool_all, tau_star, lodo=False)
    r["power_ok"], r["fit_ok"] = gates(r, tau_star)
    r["answered"] = r["power_ok"] & r["fit_ok"]
    r["clone"] = r["key"].str.contains("g118e|cdkl5")
    r["paired"] = r["key"].str.contains("mds")
    r["excluded"] = r["key"].eq("pc_top1")
    r = add_level(r, pool_all[pool_all["tau_g"] <= tau_star])
    r.to_csv(TABDIR / "selective_real.csv", index=False)
    ctrl = r[r["kind"].isin(["positive", "negative"]) & ~r["excluded"]]
    s = pd.concat([s, summarise(ctrl, tag="real controls")])
    print("\nreal controls:")
    print(ctrl[["key", "kind", "band", "rho_bar", "rho_bar_lo", "rho_bar_hi",
                "tau_g", "power_ok", "fit_ok", "clone"]].round(2)
          .to_string(index=False))
    tr = r[r["in_cohort"]]
    print(f"\ntreatment experiments: {int(tr['answered'].sum())} of "
          f"{len(tr)} answered")
    q = pd.DataFrame()
    try:
        q = seqc_frame()
        q = add_intervals(q, pool_all, tau_star, lodo=False)
        q["power_ok"], q["fit_ok"] = gates(q, tau_star)
        q["answered"] = q["power_ok"] & q["fit_ok"]
        q.to_csv(TABDIR / "selective_seqc.csv", index=False)
        for mix, sub in q.groupby(q["mixture"].isin(["C", "D"])):
            s = pd.concat([s, summarise(sub, tag="SEQC mixtures" if mix
                                        else "SEQC controls")])
    except (FileNotFoundError, KeyError) as e:
        print(f"SEQC not read: {e!r}")
    s.to_csv(TABDIR / "selective_summary.csv", index=False)
    pd.Series(meta).to_csv(TABDIR / "selective_meta.csv", header=["value"])
    print()
    print(s.round(3).to_string(index=False))
