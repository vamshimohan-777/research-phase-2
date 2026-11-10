"""Extract the mean-variance and donor-variance structure of GSE290979.

These calibration constants are what the simulator is built on, so the
benchmark reflects a real organoid experiment rather than a convenient one.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import DATA_PROC, TABDIR
from estimators import summarise
from load_data import build


def calibrate(labeling: str = "meta") -> dict:
    logx, counts, st, sf = build(labeling)
    s = summarise(logx, st, shrink=False)

    # unshrunk between-donor variance per gene, and the technical component
    s2_between = s.sigma_b ** 2
    df_between = s.df_b

    # within-donor (technical replicate) variance
    ss_w, df_w = np.zeros(logx.shape[0]), 0
    for (_arm, _don), sub in st.groupby(["arm", "donor"]):
        if len(sub) < 2:
            continue
        m = logx[sub.index].to_numpy()
        ss_w += ((m - m.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        df_w += m.shape[1] - 1
    s2_within = ss_w / df_w

    mean_expr = logx.mean(axis=1).to_numpy()

    # observed disease effect distribution (healthy vs untreated disease)
    d_est, d_se = s.delta()

    out = {
        "labeling": labeling,
        "n_genes": int(logx.shape[0]),
        "n_samples": int(logx.shape[1]),
        "df_between_donor": float(df_between),
        "df_within_donor": int(df_w),
        "mean_expr_quantiles": {
            str(q): float(np.quantile(mean_expr, q))
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "sigma_between_quantiles": {
            str(q): float(np.quantile(np.sqrt(s2_between), q))
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "sigma_within_quantiles": {
            str(q): float(np.quantile(np.sqrt(s2_within), q))
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "median_sigma_between": float(np.median(np.sqrt(s2_between))),
        "median_sigma_within": float(np.median(np.sqrt(s2_within))),
        "var_ratio_between_within": float(
            np.median(s2_between) / np.median(s2_within)),
        "delta_abs_quantiles": {
            str(q): float(np.quantile(np.abs(d_est), q))
            for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
        "delta_over_sigma_quantiles": {
            str(q): float(np.quantile(np.abs(d_est) / np.sqrt(s2_between), q))
            for q in (0.5, 0.75, 0.9, 0.95, 0.99)},
    }

    # mean-variance trend: loess-free binned summary, used by the simulator
    order = np.argsort(mean_expr)
    nbin = 25
    bins = np.array_split(order, nbin)
    trend = [{"mean_expr": float(mean_expr[b].mean()),
              "sigma_between": float(np.sqrt(np.median(s2_between[b]))),
              "sigma_within": float(np.sqrt(np.median(s2_within[b]))),
              "n": int(b.size)} for b in bins]
    out["trend"] = trend
    return out


if __name__ == "__main__":
    res = {}
    for lab in ("meta", "lib"):
        res[lab] = calibrate(lab)

    (DATA_PROC / "calibration.json").write_text(json.dumps(res, indent=2))

    c = res["meta"]
    print(f"genes {c['n_genes']}  samples {c['n_samples']}")
    print(f"between-donor df {c['df_between_donor']:.0f}   "
          f"within-donor df {c['df_within_donor']}")
    print(f"\nmedian sigma between donors : {c['median_sigma_between']:.4f}")
    print(f"median sigma within donor   : {c['median_sigma_within']:.4f}")
    print(f"variance ratio between/within: "
          f"{c['var_ratio_between_within']:.2f}")
    print("\nsigma_between quantiles:")
    for q, v in c["sigma_between_quantiles"].items():
        print(f"   {q:>5}  {v:.4f}")
    print("\n|delta| / sigma_between quantiles (disease effect size):")
    for q, v in c["delta_over_sigma_quantiles"].items():
        print(f"   {q:>5}  {v:.3f}")
    print("\nmean-variance trend (binned):")
    print(f"{'mean log2 expr':>15}{'sigma_between':>15}{'sigma_within':>14}")
    for t in c["trend"][::4]:
        print(f"{t['mean_expr']:>15.2f}{t['sigma_between']:>15.4f}"
              f"{t['sigma_within']:>14.4f}")
    print(f"\nwritten -> {DATA_PROC / 'calibration.json'}")
