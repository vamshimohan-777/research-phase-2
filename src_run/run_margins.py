"""Two things the per-gene estimand cannot do, and one it can.

(1) MARGIN SWEEP. Per-gene certification is reported at a single margin
    elsewhere (k = 1). Because the design floor lies between 1.4 and 1.9
    healthy standard deviations for the cohort, nothing is certifiable at
    k = 1 but some genes become certifiable at wider margins. This sweeps
    k = 1, 1.5, 2, 3 so the reader can see where the boundary is.

(2) A DISTRIBUTION-LEVEL ESTIMAND. The question papers actually ask is
    "what fraction of disease-altered genes returned to the healthy range?"
    That is a population quantity, and it pools information across thousands
    of genes, so it is estimable at sample sizes where no individual gene is.

    Write the residual estimate as r-hat = r + e, with e of known variance.
    Then Var(r-hat) = Var(r) + E[se^2], so Var(r) is identified by moment
    correction, and

        pi(m) = Pr(|r| < m)

    follows. We report the naive plug-in (the fraction of r-hat inside the
    margin, which is biased because it inherits the noise) alongside the
    moment-corrected estimate, with a gene-level bootstrap interval.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from estimators import classify_envelope, minimum_certifiable_margin, summarise
from ndd_datasets import STUDIES, build


def margin_sweep(s, ks=(1.0, 1.5, 2.0, 3.0)):
    m_min, floor = minimum_certifiable_margin(s)
    out = {"floor_k": floor}
    for k in ks:
        out[f"certifiable_k{k}"] = float((m_min < k).mean())
        pred = classify_envelope(s, k=k)
        out[f"restored_k{k}"] = int((pred == "Restored").sum())
        out[f"indet_k{k}"] = float((pred == "Indeterminate").mean())
    return out


def pi_hat(s, ks=(1.0, 1.5, 2.0, 3.0), gate=True, alpha=0.05,
           n_boot=200, seed=RANDOM_SEED):
    """Fraction of disease-perturbed genes whose true residual is inside m.

    Moment-corrected: Var(r) = Var(r-hat) - mean(se^2), assuming r is
    normally distributed across genes. Returns naive and corrected estimates
    with a gene-level bootstrap interval on the corrected one.
    """
    d_est, d_se = s.delta()
    r_est, r_se = s.residual()
    sig = s.sigma_b

    if gate:
        # genes with an established disease effect, on the same scale the
        # margin uses
        p_dis = (stats.t.sf((np.abs(d_est) - sig) / d_se, s.df_b)
                 if np.isfinite(s.df_b)
                 else stats.norm.sf((np.abs(d_est) - sig) / d_se))
        keep = p_dis < alpha
        if keep.sum() < 50:                      # fall back to a looser gate
            keep = np.abs(d_est) > sig
    else:
        keep = np.ones(len(d_est), dtype=bool)

    if keep.sum() < 30:
        return {"n_gated": int(keep.sum())}

    # work in units of sigma_b so the margin k is directly interpretable
    z = (r_est / sig)[keep]
    sez = (r_se / sig)[keep]

    def _pi(zv, sv, k):
        v = max(np.var(zv, ddof=1) - np.mean(sv ** 2), 1e-8)
        return float(2 * stats.norm.cdf(k / np.sqrt(v)) - 1)

    rng = np.random.default_rng(seed)
    out = {"n_gated": int(keep.sum())}
    idx = np.arange(len(z))
    boots = {k: [] for k in ks}
    for _ in range(n_boot):
        b = rng.choice(idx, size=len(idx), replace=True)
        for k in ks:
            boots[k].append(_pi(z[b], sez[b], k))
    for k in ks:
        out[f"pi_naive_k{k}"] = float(np.mean(np.abs(z) < k))
        out[f"pi_corrected_k{k}"] = _pi(z, sez, k)
        lo, hi = np.quantile(boots[k], [0.025, 0.975])
        out[f"pi_lo_k{k}"] = float(lo)
        out[f"pi_hi_k{k}"] = float(hi)
    out["residual_sd_sigma"] = float(
        np.sqrt(max(np.var(z, ddof=1) - np.mean(sez ** 2), 0.0)))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 230)
    ks = (1.0, 1.5, 2.0, 3.0)
    rows = []
    for study in STUDIES:
        try:
            logx, st = build(study)
            s = summarise(logx, st, shrink=True, unit="donor")
        except Exception as e:
            print(f"  FAILED {study.key}: {e}")
            continue
        r = {"study": study.key, "disorder": study.disorder,
             "intervention": study.intervention}
        r.update(margin_sweep(s, ks))
        r.update(pi_hat(s, ks))
        rows.append(r)
        print(f"  done {study.key}")
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "margins_and_pi.csv", index=False)

    print("\n" + "=" * 96)
    print("(1) MARGIN SWEEP: percentage of genes that could be certified as")
    print("    normalised, at four envelope widths")
    print("=" * 96)
    c = ["study", "floor_k"] + [f"certifiable_k{k}" for k in ks]
    t = df[c].copy()
    for k in ks:
        t[f"certifiable_k{k}"] *= 100
    print(t.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("\n  floor_k is the width below which nothing can ever be certified.")

    print("\n" + "=" * 96)
    print("(2) DISTRIBUTION-LEVEL ESTIMAND: estimated fraction of")
    print("    disease-altered genes whose residual lies inside the margin")
    print("=" * 96)
    for k in (1.0, 2.0):
        c = ["study", "n_gated", f"pi_naive_k{k}", f"pi_corrected_k{k}",
             f"pi_lo_k{k}", f"pi_hi_k{k}"]
        if c[2] not in df.columns:
            continue
        print(f"\n  margin k = {k}")
        print(df[c].to_string(index=False,
                              float_format=lambda v: f"{v:.3f}"))
    print("\n  pi_naive      fraction of r-hat inside the margin (biased by noise)")
    print("  pi_corrected  moment-corrected estimate of the true fraction")
    print("  [pi_lo, pi_hi]  gene-level bootstrap 95% interval")
    print("\n  Unlike the per-gene call, this is estimable at n = 3-5 because")
    print("  it pools across thousands of genes. Its width is the honest")
    print("  statement of what these experiments can support.")
    print(f"\nwritten -> {TABDIR / 'margins_and_pi.csv'}")
