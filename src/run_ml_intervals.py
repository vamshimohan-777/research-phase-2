"""Learned prediction intervals for the calibrated position.

The intervals used so far take the errors of the validation experiments whose
band between floor and ceiling is within 0.1 of this one, at most four units
per group, and read off empirical quantiles. That uses the band and nothing
else: two experiments with the same band but different signature strength,
group size or number of selected genes get the same interval.

Here the interval is learned. Conditional quantiles of the error are fitted by
gradient boosting with the pinball loss, and then conformalised
(conformalised quantile regression, Romano et al. 2019): on data held out from
fitting, the conformity score

    E = max(q_lo(x) - y, y - q_hi(x))

is computed, and the fitted band is widened by its (1-alpha) quantile. This
gives finite-sample coverage under exchangeability whatever the regression
does, so a poorly fitted quantile model costs width, not validity.

Everything is evaluated by leaving out one dataset at a time: the quantile
models and the conformity quantile are fitted on other datasets only, so a
dataset's own validation experiments never inform its interval. The comparison
is against the band-binned intervals of the paper, scored the same way.

    python run_ml_intervals.py  ->  results/tables/ml_intervals.csv
                                    results/tables/ml_intervals_cohort.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from analyse_v3 import RULES, _validation_frame, cohort_groups
from config import RANDOM_SEED, TABDIR

LEVELS = (0.90, 0.95, 0.99)
# Design quantities only. The observed position must NOT be a feature: in the
# validation experiments the true fraction is drawn from a five-point grid, so
# a model given the position learns that grid and returns an interval of about
# [0, 1] for every real experiment -- correct but useless, and not
# transferable, since a real experiment's fraction is not drawn from it.
FEATURES = ["band_mean", "m", "log_genes", "floor_mean",
            "ceil_mean", "band_spread", "band_venn", "band_reversal"]


def frame():
    """The validation experiments, with the features an analyst would have
    before knowing the truth."""
    d = _validation_frame().copy()
    d["position"] = d["mean_pos"]
    d["log_genes"] = np.log10(d["n_p05"].clip(lower=1))
    d["floor_mean"] = d[[f"{r}_floor" for r in RULES]].mean(axis=1)
    d["ceil_mean"] = d[[f"{r}_ceil" for r in RULES]].mean(axis=1)
    bands = d[[f"{r}_band" for r in RULES]]
    d["band_spread"] = bands.max(axis=1) - bands.min(axis=1)
    d["band_venn"] = d["venn_band"]
    d["band_reversal"] = d["reversal_band"]
    d = d.dropna(subset=FEATURES + ["err", "pi"])
    return d


def _fit_cqr(train, calib, level, seed=RANDOM_SEED):
    """Conformalised quantile regression for one coverage level."""
    a = (1 - level) / 2
    models = {}
    for tag, q in (("lo", a), ("hi", 1 - a)):
        g = GradientBoostingRegressor(loss="quantile", alpha=q,
                                      n_estimators=300, max_depth=3,
                                      learning_rate=0.05,
                                      min_samples_leaf=40,
                                      random_state=seed)
        g.fit(train[FEATURES], train["err"])
        models[tag] = g
    lo = models["lo"].predict(calib[FEATURES])
    hi = models["hi"].predict(calib[FEATURES])
    # conformity score: how far outside the fitted band the truth fell
    e = np.maximum(lo - calib["err"], calib["err"] - hi)
    n = len(e)
    k = min(1.0, np.ceil((n + 1) * level) / n)
    pad = float(np.quantile(e, k, method="higher"))
    return models, pad


def leave_one_dataset_out(d, seed=RANDOM_SEED):
    """Each dataset scored by models fitted and conformalised on the others."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in sorted(d["gse"].unique()):
        rest = d[d["gse"] != g]
        held = d[d["gse"] == g]
        others = sorted(rest["gse"].unique())
        # calibration on a quarter of the other datasets, chosen at random,
        # so that fitting and conformalising never share a dataset either
        n_cal = max(4, len(others) // 4)
        cal_sets = set(rng.choice(others, n_cal, replace=False))
        train = rest[~rest["gse"].isin(cal_sets)]
        calib = rest[rest["gse"].isin(cal_sets)]
        if len(train) < 200 or len(calib) < 60:
            continue
        for level in LEVELS:
            models, pad = _fit_cqr(train, calib, level, seed)
            lo = models["lo"].predict(held[FEATURES]) - pad
            hi = models["hi"].predict(held[FEATURES]) + pad
            # the interval on the position scale: position - error
            for j, r in enumerate(held.itertuples()):
                rows.append(dict(
                    gse=g, set=r.set, split=r.split, pi=r.pi, m=r.m,
                    band=r.band_mean, position=r.position, level=level,
                    lo=r.position - hi[j], hi=r.position - lo[j],
                    width=float(hi[j] - lo[j]),
                    covered=bool(r.position - hi[j] <= r.pi
                                 <= r.position - lo[j])))
        print(f"  {g} done", flush=True)
    return pd.DataFrame(rows)


def band_binned(d):
    """The paper's intervals, scored the same leave-one-dataset-out way."""
    rows = []
    for g in sorted(d["gse"].unique()):
        rest = d[(d["gse"] != g) & (d["m"] <= 4)]
        for r in d[d["gse"] == g].itertuples():
            near = rest.loc[(rest["band_mean"] - r.band_mean).abs() <= 0.1,
                            "err"]
            if len(near) < 50:
                continue
            for level in LEVELS:
                a = (1 - level) / 2
                lo = r.position - near.quantile(1 - a)
                hi = r.position - near.quantile(a)
                rows.append(dict(gse=g, pi=r.pi, band=r.band_mean,
                                 level=level, lo=lo, hi=hi,
                                 width=float(hi - lo),
                                 covered=bool(lo <= r.pi <= hi)))
    return pd.DataFrame(rows)


def cohort_intervals(d, seed=RANDOM_SEED):
    """New intervals for the treatment experiments, from models fitted on
    every validation dataset (none of which is a treatment experiment)."""
    rng = np.random.default_rng(seed + 1)
    others = sorted(d["gse"].unique())
    cal_sets = set(rng.choice(others, max(4, len(others) // 4), replace=False))
    train = d[~d["gse"].isin(cal_sets)]
    calib = d[d["gse"].isin(cal_sets)]

    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv")
    calls = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    calls = calls[calls["gate"] == "p05"]
    wide = calls.pivot_table(index="study", columns="rule",
                             values=["floor", "ceiling", "n_gated"])
    design = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index("study")
    rows = []
    for r in pos.itertuples():
        if not np.isfinite(r.position):
            continue
        fl = np.array([wide.loc[r.study, ("floor", x)] for x in RULES])
        ce = np.array([wide.loc[r.study, ("ceiling", x)] for x in RULES])
        bands = ce - fl
        ng = float(np.nanmax([wide.loc[r.study, ("n_gated", x)]
                              for x in RULES]))
        # the design's effective group size, as in the constructed experiments
        m_eff = float(min(design.loc[r.study, ["n_H", "n_D", "n_T"]]))
        feat = pd.DataFrame([{
            "band_mean": float(np.mean(bands)), "m": m_eff,
            "log_genes": np.log10(max(ng, 1.0)),
            "floor_mean": float(np.mean(fl)), "ceil_mean": float(np.mean(ce)),
            "band_spread": float(np.nanmax(bands) - np.nanmin(bands)),
            "band_venn": float(bands[RULES.index("venn")]),
            "band_reversal": float(bands[RULES.index("reversal")])}])
        row = dict(study=r.study, position=r.position, band=r.band,
                   old_lo=r.lo, old_hi=r.hi)
        for level in LEVELS:
            models, pad = _fit_cqr(train, calib, level, seed)
            lo = float(models["lo"].predict(feat)[0]) - pad
            hi = float(models["hi"].predict(feat)[0]) + pad
            lv = int(level * 100)
            row[f"lo{lv}"] = r.position - hi
            row[f"hi{lv}"] = r.position - lo
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    d = frame()
    print(f"{len(d)} validation experiments, {d['gse'].nunique()} datasets")

    ml = leave_one_dataset_out(d)
    ml.to_csv(TABDIR / "ml_intervals.csv", index=False)
    old = band_binned(d)
    old.to_csv(TABDIR / "ml_intervals_baseline.csv", index=False)

    print("\ncoverage and median width, leave one dataset out")
    print(f"{'level':>6} {'learned cov':>12} {'width':>8} "
          f"{'band-binned cov':>16} {'width':>8}")
    for level in LEVELS:
        a = ml[ml["level"] == level]
        b = old[old["level"] == level]
        print(f"{level:>6.2f} {a['covered'].mean():>12.3f} "
              f"{a['width'].median():>8.2f} {b['covered'].mean():>16.3f} "
              f"{b['width'].median():>8.2f}")

    print("\nby true fraction rescued (95%)")
    a = ml[ml["level"] == 0.95]
    b = old[old["level"] == 0.95]
    print(pd.DataFrame({
        "learned": a.groupby("pi")["covered"].mean(),
        "learned width": a.groupby("pi")["width"].median(),
        "band-binned": b.groupby("pi")["covered"].mean(),
        "band width": b.groupby("pi")["width"].median()}).round(3))

    ch = cohort_intervals(d)
    ch.to_csv(TABDIR / "ml_intervals_cohort.csv", index=False)
    groups = cohort_groups()
    from analyse_v3 import AUTISM_GROUPS, UNINFORMATIVE_BAND
    asd = ch[ch["study"].map(groups).isin(AUTISM_GROUPS)]
    inf = asd[asd["band"] >= UNINFORMATIVE_BAND]
    print(f"\ntreatment experiments ({len(inf)} informative of {len(asd)}):")
    for lv in (90, 95, 99):
        print(f"  {lv}%: excludes no rescue "
              f"{int((inf[f'lo{lv}'] > 0).sum())} (was "
              f"{int((inf['old_lo'] > 0).sum()) if lv == 95 else '-'})"
              f", excludes complete {int((inf[f'hi{lv}'] < 1).sum())}")
    print(inf[["study", "position", "band", "old_lo", "old_hi",
               "lo95", "hi95"]].round(2).to_string(index=False))
