"""How gene selection controls the severity of the rescue-ratio artifact.

The closed form in theory.py conditions only on the SIGN of delta-hat. Real
analyses first select a "disease-altered" gene set, and the strictness of that
selection decides how much of the artifact survives. This script measures the
false rescue rate under the selection rules actually used in the literature:

  fc1      |log2 FC| > 1, no significance requirement
  p05      unadjusted p < 0.05
  fdr05    BH FDR < 0.05
  fdr_fc   BH FDR < 0.05 AND |log2 FC| > 1
  sign     delta-hat of the expected sign only (the closed-form condition)

For each rule, among selected genes that are TRULY refractory (true rho = 0,
the therapy did nothing), what fraction are reported as at least half
normalised?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from estimators import summarise
from simulate import Design, TruthSpec, simulate_once
from theory import false_rescue_rate

RULES = ("sign", "fc1", "p05", "fdr05", "fdr_fc")


def selection_masks(s, fc_cut=1.0, alpha=0.05):
    d_est, d_se = s.delta()
    p = 2 * stats.t.sf(np.abs(d_est / d_se), s.df_b)
    q = bh_fdr(p)
    return {
        "sign": np.abs(d_est) > 0,
        "fc1": np.abs(d_est) > fc_cut,
        "p05": p < alpha,
        "fdr05": q < alpha,
        "fdr_fc": (q < alpha) & (np.abs(d_est) > fc_cut),
    }, d_est, p, q


def run(design: Design, spec: TruthSpec, n_reps=8, n_genes=20000,
        unit="replicate", r_thresh=0.5):
    rows = []
    for rep in range(n_reps):
        logx, st, truth = simulate_once(design, spec, n_genes,
                                        RANDOM_SEED + 31 * rep)
        s = summarise(logx, st, shrink=True, unit=unit)
        masks, d_est, p, q = selection_masks(s)
        r_est, _ = s.residual()
        with np.errstate(divide="ignore", invalid="ignore"):
            rho_hat = 1.0 - r_est / d_est

        truly_refractory = (truth["rho"] == 0.0) & truth["perturbed"]
        truly_full = truth["rho"] == 1.0

        for rule, m in masks.items():
            sel_ref = m & truly_refractory & np.isfinite(rho_hat)
            sel_full = m & truly_full & np.isfinite(rho_hat)
            rows.append(dict(
                rule=rule, rep=rep, unit=unit,
                n_selected=int(m.sum()),
                n_selected_refractory=int(sel_ref.sum()),
                false_rescue=float((rho_hat[sel_ref] >= r_thresh).mean())
                if sel_ref.any() else np.nan,
                false_rescue_full_norm=float((rho_hat[sel_ref] >= 0.9).mean())
                if sel_ref.any() else np.nan,
                missed_rescue=float((rho_hat[sel_full] < r_thresh).mean())
                if sel_full.any() else np.nan,
                median_delta_over_sigma=float(np.median(
                    np.abs(d_est[m]) / s.sigma_b[m])) if m.any() else np.nan,
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    spec, real = TruthSpec(), Design()

    print("=" * 92)
    print("Effect of the disease-gene SELECTION RULE on the false rescue rate")
    print("  design: GSE290979 layout; truth: therapy does nothing "
          "(true rho = 0)")
    print("  false rescue = fraction of these genes reported as >=50% "
          "normalised")
    print("=" * 92)

    out = []
    for unit in ("replicate", "donor"):
        df = run(real, spec, unit=unit)
        g = df.groupby("rule").agg(
            n_selected=("n_selected", "mean"),
            n_refractory_selected=("n_selected_refractory", "mean"),
            median_delta_sigma=("median_delta_over_sigma", "mean"),
            false_rescue_50=("false_rescue", "mean"),
            false_rescue_90=("false_rescue_full_norm", "mean"),
            missed_rescue=("missed_rescue", "mean"),
        ).reindex(list(RULES))
        g["unit"] = unit
        out.append(g)
        print(f"\n--- analysis unit: {unit}")
        print(g.to_string(float_format=lambda v: f"{v:.3f}"))
    pd.concat(out).to_csv(TABDIR / "selection_rule_effect.csv")

    print("\n" + "=" * 92)
    print("Closed form vs simulation, at the selection used by each rule")
    print("  (theory conditions on delta-hat > 0 at a fixed true delta/sigma)")
    print("=" * 92)
    print(f"\n{'delta/sigma':>12}{'theory FRR(0.5)':>18}"
          f"{'theory FRR(0.9)':>18}")
    for dz in (0.5, 0.865, 1.0, 1.577, 2.553, 4.0):
        print(f"{dz:>12.3f}"
              f"{false_rescue_rate(0.5, dz, 1.0, 3, 3, 4):>18.3f}"
              f"{false_rescue_rate(0.9, dz, 1.0, 3, 3, 4):>18.3f}")
    print("\n  0.865 and 1.577 are the median and 75th percentile of")
    print("  |delta|/sigma_between actually observed in GSE290979.")

    # direct simulation check at fixed delta, matching the theory's condition
    print("\n" + "=" * 92)
    print("Direct check: fixed true delta, tau = 0, sign selection only")
    print("=" * 92)
    rng = np.random.default_rng(99)
    print(f"\n{'delta/sigma':>12}{'theory':>10}{'simulation':>12}{'n':>10}")
    for dz in (0.5, 0.865, 1.0, 1.577, 2.553):
        nH, nD, nT, nsim = 3, 3, 4, 400000
        Hh = rng.normal(0, 1 / np.sqrt(nH), nsim)
        Dh = rng.normal(dz, 1 / np.sqrt(nD), nsim)
        Th = rng.normal(dz, 1 / np.sqrt(nT), nsim)
        A, B = Dh - Th, Dh - Hh
        sel = B > 0
        rho = A[sel] / B[sel]
        print(f"{dz:>12.3f}"
              f"{false_rescue_rate(0.5, dz, 1.0, nH, nD, nT):>10.3f}"
              f"{float((rho >= 0.5).mean()):>12.3f}{int(sel.sum()):>10}")

    print(f"\nwritten -> {TABDIR / 'selection_rule_effect.csv'}")
