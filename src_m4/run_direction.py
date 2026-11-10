"""Is the misreporting of fully rescued genes directional, or two-sided?

Referee objection: a gene with true rho = 1 lands below 0.5 about as often as
it lands above 1.5, so the apparent direction is an artefact of a taxonomy
with three "bad" bins below and one above, not a real bias.

This script tests that directly. For genes whose true rescue is complete
(rho = 1) it reports the FULL distribution of the reported rho-hat across
every bin, and the symmetric quantities Pr(rho-hat < 0.5) and
Pr(rho-hat > 1.5), under each gene-selection rule and at several effect
sizes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from estimators import summarise
from run_selection import selection_masks
from simulate import Design, TruthSpec, simulate_once

BINS = [(-np.inf, -0.25, "worsened"), (-0.25, 0.25, "refractory"),
        (0.25, 0.75, "partial"), (0.75, 1.25, "restored"),
        (1.25, np.inf, "overcorrected")]


def bin_counts(rho):
    out = {}
    for lo, hi, name in BINS:
        out[name] = float(np.mean((rho >= lo) & (rho < hi)))
    return out


def closed_form_two_sided(delta, sigma, n_H, n_D, n_T):
    """Exact Pr(rho-hat < 0.5) and Pr(rho-hat > 1.5) for a truly fully
    rescued gene (tau = -delta, so T == H), conditional on delta-hat > 0.

    With T == H the numerator A = Dh - Th and denominator B = Dh - Hh have
    the SAME mean delta, so rho-hat is centred near 1 and the two tails are
    the quantities at issue.
    """
    from theory import prob_rho_at_least
    tau = -delta                      # full rescue: T = H
    p_ge_05 = prob_rho_at_least(0.5, delta, sigma, n_H, n_D, n_T, tau=tau)
    p_ge_15 = prob_rho_at_least(1.5, delta, sigma, n_H, n_D, n_T, tau=tau)
    vB = sigma ** 2 * (1.0 / n_D + 1.0 / n_H)
    p_pos = float(stats.norm.sf(0.0, loc=delta, scale=np.sqrt(vB)))
    lo = (p_pos - p_ge_05) / p_pos    # Pr(rho-hat < 0.5 | B > 0)
    hi = p_ge_15 / p_pos              # Pr(rho-hat > 1.5 | B > 0)
    return lo, hi


if __name__ == "__main__":
    pd.set_option("display.width", 200)

    # ---------------------------------------------------------- closed form
    print("=" * 86)
    print("CLOSED FORM: a gene whose true rescue is COMPLETE (rho = 1)")
    print("  n = (3,3,4), conditional on delta-hat > 0")
    print("=" * 86)
    print(f"\n{'delta/sigma':>12}{'Pr(reported < 0.5)':>22}"
          f"{'Pr(reported > 1.5)':>22}{'ratio':>10}")
    rows = []
    for dz in (0.5, 0.865, 1.0, 1.6, 2.5, 4.0):
        lo, hi = closed_form_two_sided(dz, 1.0, 3, 3, 4)
        print(f"{dz:>12.3f}{lo:>22.3f}{hi:>22.3f}{lo/hi if hi else np.nan:>10.2f}")
        rows.append(dict(delta_over_sigma=dz, p_below_half=lo,
                         p_above_1p5=hi))
    pd.DataFrame(rows).to_csv(TABDIR / "direction_closed_form.csv",
                              index=False)

    # ------------------------------------------------------- full simulator
    print("\n" + "=" * 86)
    print("SIMULATOR: full bin distribution for truly fully rescued genes")
    print("  GSE290979 design, replicate unit, by selection rule")
    print("=" * 86)

    spec, design = TruthSpec(), Design()
    agg = {}
    for rep in range(8):
        logx, st, truth = simulate_once(design, spec, 20000,
                                        RANDOM_SEED + 101 * rep)
        s = summarise(logx, st, shrink=True, unit="replicate")
        masks, d_est, p, q = selection_masks(s)
        r_est, _ = s.residual()
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = 1.0 - r_est / d_est
        full = (truth["rho"] == 1.0) & truth["perturbed"] & np.isfinite(rho)
        for rule, m in masks.items():
            sel = m & full
            if sel.sum() < 50:
                continue
            agg.setdefault(rule, []).append(bin_counts(rho[sel]))

    out = []
    for rule, lst in agg.items():
        d = {k: float(np.mean([x[k] for x in lst])) for k in lst[0]}
        d["rule"] = rule
        # NB: the 'partial' bin straddles 0.5, so bin mass is not the same
        # thing as Pr(rho-hat < 0.5); that is computed separately below.
        d["not_restored_bin"] = (d["worsened"] + d["refractory"]
                                 + d["partial"] + d["overcorrected"])
        out.append(d)
    df = pd.DataFrame(out).set_index("rule")[
        ["worsened", "refractory", "partial", "restored", "overcorrected",
         "not_restored_bin"]]
    print()
    print((df * 100).to_string(float_format=lambda v: f"{v:5.1f}"))
    df.to_csv(TABDIR / "direction_bins.csv")

    # explicit two-sided comparison on the simulator
    print("\n" + "=" * 86)
    print("TWO-SIDED CHECK: is the error symmetric about rho = 1?")
    print("=" * 86)
    rows = []
    for rep in range(8):
        logx, st, truth = simulate_once(design, spec, 20000,
                                        RANDOM_SEED + 101 * rep)
        s = summarise(logx, st, shrink=True, unit="replicate")
        masks, d_est, p, q = selection_masks(s)
        r_est, _ = s.residual()
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = 1.0 - r_est / d_est
        full = (truth["rho"] == 1.0) & truth["perturbed"] & np.isfinite(rho)
        for rule, m in masks.items():
            sel = m & full
            if sel.sum() < 50:
                continue
            rows.append(dict(rule=rule,
                             below_half=float(np.mean(rho[sel] < 0.5)),
                             above_1p5=float(np.mean(rho[sel] > 1.5)),
                             n=int(sel.sum())))
    t = pd.DataFrame(rows).groupby("rule").mean()
    t["excess_low"] = t["below_half"] - t["above_1p5"]
    print()
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    t.to_csv(TABDIR / "direction_two_sided.csv")

    print("\n  below_half  Pr(a fully rescued gene is reported <50% rescued)")
    print("  above_1p5   Pr(it is reported >150%, i.e. 'overcorrected')")
    print("  excess_low  the asymmetry; ~0 would mean a purely two-sided,")
    print("              non-directional error.")
    print(f"\nwritten -> {TABDIR}")
