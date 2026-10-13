"""Can the reported rescue fraction tell complete rescue from no rescue?

Using the two sham constructions of run_sham.py on the same real dataset, we
obtain, for every gene, a reported rho-hat under a treated arm that is truly
fully rescued (healthy tissue) and under one that is truly not rescued at all
(untreated disease tissue). The two distributions are directly comparable,
and their separation is measured by the area under the ROC curve: 1.0 would
mean the metric distinguishes the two perfectly, 0.5 that it is uninformative.

This is a property of the metric at the study's own sample size, measured on
real expression data with no model for the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import RANDOM_SEED, TABDIR
from estimators import summarise
from ndd_datasets import STUDIES, build
from run_sham import sham_split


def rho_under(logx, st, source_arm, rng):
    out = sham_split(logx, st, source_arm, rng)
    if out is None:
        return None
    lx, s_tab = out
    s = summarise(lx, s_tab, shrink=True, unit="donor")
    d_est, _ = s.delta()
    r_est, _ = s.residual()
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = 1.0 - r_est / d_est
    return rho


def auc(pos, neg):
    """P(a truly-rescued gene scores above a truly-unrescued one)."""
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if len(pos) < 10 or len(neg) < 10:
        return np.nan
    allv = np.concatenate([pos, neg])
    r = pd.Series(allv).rank().to_numpy()
    rp = r[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for study in STUDIES:
        try:
            logx, st = build(study)
        except Exception:
            continue
        aucs, overlaps = [], []
        for _ in range(30):
            p = rho_under(logx, st, "H", rng)   # truly fully rescued
            n = rho_under(logx, st, "D", rng)   # truly not rescued
            if p is None or n is None:
                break
            aucs.append(auc(p, n))
            # fraction of the two distributions that overlap, on the
            # published bin scale, as a second summary
            pf = p[np.isfinite(p)]
            nf = n[np.isfinite(n)]
            lo, hi = np.quantile(pf, 0.05), np.quantile(pf, 0.95)
            overlaps.append(float(np.mean((nf >= lo) & (nf <= hi))))
        if not aucs:
            continue
        rows.append(dict(
            study=study.key, disorder=study.disorder,
            intervention=study.intervention,
            auc=float(np.nanmean(aucs)),
            auc_sd=float(np.nanstd(aucs)),
            frac_unrescued_inside_rescued_90pct=float(np.mean(overlaps)),
        ))
        print(f"  done {study.key}")

    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "rho_separation.csv", index=False)

    print("\n" + "=" * 92)
    print("CAN THE REPORTED RESCUE FRACTION SEPARATE COMPLETE FROM ABSENT")
    print("RESCUE?  Real data, both arms constructed so the truth is known.")
    print("=" * 92)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n  auc  1.0 = the metric separates them perfectly")
    print("       0.5 = the metric is uninformative")
    print("  frac_unrescued_inside_rescued_90pct  the share of genes with NO")
    print("       rescue whose reported value falls inside the central 90% of")
    print("       the values seen for genes with COMPLETE rescue")

    if len(df):
        print("\n" + "-" * 92)
        print(f"  AUC across studies : {df['auc'].min():.3f}-"
              f"{df['auc'].max():.3f}  (mean {df['auc'].mean():.3f})")
        print(f"  overlap            : "
              f"{df['frac_unrescued_inside_rescued_90pct'].min():.3f}-"
              f"{df['frac_unrescued_inside_rescued_90pct'].max():.3f}")
    print(f"\nwritten -> {TABDIR / 'rho_separation.csv'}")
