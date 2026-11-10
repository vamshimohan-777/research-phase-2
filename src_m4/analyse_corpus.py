"""Summarise the corpus: is the ratio specifically worse, and does the
design-aware prediction work?

Answers, in order:
  1. Ratio versus non-ratio statistics at the SAME design (paired across
     series), and each against the oracle ceiling. This decides whether the
     failure is the ratio's or the design's.
  2. Predicted versus empirical separation, per statistic. The prediction
     uses only the deconvolved effect distribution and the design, never the
     null experiment, so this is an out-of-sample test of the diagnostic.
  3. What predicts separation: the disease-gene count (which mixes effect
     size with sample size) versus the deconvolved effect distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import TABDIR

STAT_LABEL = {"ratio": "rescue fraction (ratio)",
              "eb_ratio": "EB-shrunk ratio",
              "signed_tau": "signed treatment effect",
              "z_tau": "standardised treatment effect",
              "nearest_arm": "nearest-arm rule"}


def boot_ci(x, f, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    vals = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return np.nanquantile(vals, [0.025, 0.975])


def main():
    df = pd.read_csv(TABDIR / "corpus_results.csv")
    ok = df[df["status"] == "ok"].copy()
    out = {"n_series": int(len(ok))}
    print("=" * 92)
    print(f"CORPUS: {len(ok)} independent series")
    print(f"  units per arm (median, range): {int(ok[['n_H','n_D']].min(1).median())} "
          f"({int(ok[['n_H','n_D']].min(1).min())}-{int(ok[['n_H','n_D']].min(1).max())})"
          f";  m per null arm: {sorted(ok['m'].unique())[:12]}")
    print("=" * 92)

    # ---------------------------------------------------------- 1
    print("\n1. SEPARATION AT THE SAME DESIGN (all genes)  -- median [IQR]")
    rows = []
    for s in ("ratio", "eb_ratio", "signed_tau", "z_tau", "nearest_arm"):
        v = ok[f"emp_{s}"]
        rows.append(dict(statistic=STAT_LABEL[s], median=v.median(),
                         q25=v.quantile(.25), q75=v.quantile(.75),
                         frac_of_oracle=(v / ok["oracle"]).median()))
    rows.append(dict(statistic="oracle ceiling", median=ok["oracle"].median(),
                     q25=ok["oracle"].quantile(.25), q75=ok["oracle"].quantile(.75),
                     frac_of_oracle=1.0))
    t1 = pd.DataFrame(rows)
    print(t1.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    t1.to_csv(TABDIR / "corpus_stat_comparison.csv", index=False)

    print("\n   paired: ratio minus each non-ratio statistic, across series")
    paired = []
    for s in ("eb_ratio", "signed_tau", "z_tau", "nearest_arm"):
        dlt = (ok["emp_ratio"] - ok[f"emp_{s}"]).dropna()
        w = stats.wilcoxon(dlt)
        lo, hi = boot_ci(dlt, np.median)
        paired.append(dict(versus=STAT_LABEL[s], median_diff=dlt.median(),
                           ci_lo=lo, ci_hi=hi,
                           ratio_worse_in=float((dlt < 0).mean()),
                           wilcoxon_p=w.pvalue))
    t2 = pd.DataFrame(paired)
    print(t2.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    t2.to_csv(TABDIR / "corpus_paired_ratio.csv", index=False)

    g = ok.dropna(subset=["emp_ratio_gated", "emp_nearest_arm_gated"])
    if len(g) > 5:
        dg = g["emp_ratio_gated"] - g["emp_nearest_arm_gated"]
        print(f"\n   gated genes only ({len(g)} series): ratio - nearest-arm "
              f"median {dg.median():+.3f}, ratio worse in {(dg < 0).mean():.0%}, "
              f"Wilcoxon p = {stats.wilcoxon(dg).pvalue:.2g}")
        out["gated_ratio_minus_nearest"] = float(dg.median())

    # ---------------------------------------------------------- 2
    print("\n2. PREDICTED vs EMPIRICAL SEPARATION (no fitted parameters)")
    cal = []
    for s in ("ratio", "z_tau", "nearest_arm", "signed_tau"):
        e, p = ok[f"emp_{s}"], ok[f"pred_{s}"]
        m = e.notna() & p.notna()
        r = stats.pearsonr(p[m], e[m]).statistic
        lo, hi = boot_ci(np.column_stack([p[m], e[m]]),
                         lambda a: stats.pearsonr(a[:, 0], a[:, 1]).statistic)
        cal.append(dict(statistic=STAT_LABEL[s], n=int(m.sum()),
                        pearson_r=r, r_lo=lo, r_hi=hi,
                        mean_abs_error=float(np.mean(np.abs(p[m] - e[m]))),
                        bias=float(np.mean(p[m] - e[m]))))
    t3 = pd.DataFrame(cal)
    print(t3.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    t3.to_csv(TABDIR / "corpus_calibration.csv", index=False)

    # ---------------------------------------------------------- 3
    print("\n3. WHAT PREDICTS THE RATIO'S SEPARATION?  (Spearman, 95% bootstrap CI)")
    y = ok["emp_ratio"]
    preds = {"disease-gene count (FDR<0.05)": np.log10(ok["n_DE"] + 1),
             "units per arm": ok["m"],
             "deconvolved median |mu|": ok["G_median_abs_mu"],
             "deconvolved share |mu|>1": ok["G_frac_abs_mu_gt_1"],
             "predicted AUC (G + design)": ok["pred_ratio"]}
    rows = []
    for name, x in preds.items():
        m = x.notna() & y.notna()
        rho = stats.spearmanr(x[m], y[m]).statistic
        lo, hi = boot_ci(np.column_stack([x[m], y[m]]),
                         lambda a: stats.spearmanr(a[:, 0], a[:, 1]).statistic)
        rows.append(dict(predictor=name, spearman=rho, lo=lo, hi=hi))
    t4 = pd.DataFrame(rows)
    print(t4.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    t4.to_csv(TABDIR / "corpus_predictors.csv", index=False)

    # disease-gene count confounds n: partial correlation with m removed
    def resid(a, b):
        A = np.column_stack([np.ones(len(b)), b])
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    m = ok[["n_DE", "m", "emp_ratio"]].dropna()
    pc = stats.pearsonr(resid(np.log10(m["n_DE"] + 1).to_numpy(), m["m"].to_numpy()),
                        resid(m["emp_ratio"].to_numpy(), m["m"].to_numpy())).statistic
    r_nm = stats.spearmanr(m["n_DE"], m["m"]).statistic
    print(f"\n   disease-gene count vs units per arm, across series: Spearman "
          f"{r_nm:+.3f}  (weak here because effect sizes vary so much between "
          f"series; the within-series dependence of the count on n is shown "
          f"by run_transfer.py)")
    print(f"   disease-gene count vs separation, partialling out units: {pc:+.3f}")
    out.update(corr_nDE_m=float(r_nm), partial_nDE_auc=float(pc))
    pd.Series(out).to_json(TABDIR / "corpus_summary.json", indent=1)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
