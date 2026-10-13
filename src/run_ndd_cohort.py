"""Apply the framework to every public NDD rescue experiment in the cohort.

Produces the cross-disorder table: for each study, what the design can
resolve, how large the disease effects actually are, and how far the five
measures disagree on the same data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import TABDIR
from ebayes import bh_fdr
from estimators import METHODS, minimum_certifiable_margin, summarise
from ndd_datasets import STUDIES, build
from theory import (conditional_false_normalisation_rate,
                    shared_arm_correlation)

SHORT = {"Significance (Venn)": "Venn",
         "Ratio (percent normalisation)": "Ratio",
         "Ratio + Fieller CI": "Ratio+CI",
         "DESeq2 lessAbs equivalence": "DESeq2",
         "Envelope equivalence (proposed)": "Envelope"}


def analyse(study, k=1.0, alpha=0.05):
    logx, st = build(study)
    s = summarise(logx, st, shrink=True, unit="donor")
    n = st["arm"].value_counts()
    nH, nD, nT = int(n.get("H", 0)), int(n.get("D", 0)), int(n.get("T", 0))

    d_est, d_se = s.delta()
    p = 2 * stats.t.sf(np.abs(d_est / d_se), s.df_b)
    q = bh_fdr(p)
    dz = np.abs(d_est) / s.sigma_b

    m_min, floor = minimum_certifiable_margin(s)

    row = dict(
        study=study.key, accession=study.accession, disorder=study.disorder,
        species=study.species, system=study.system,
        intervention=study.intervention, tier=study.tier,
        n_H=nH, n_D=nD, n_T=nT, n_genes=int(logx.shape[0]),
        df=float(s.df_b),
        corr_delta_tau=shared_arm_correlation(nH, nD, nT),
        median_delta_over_sigma=float(np.median(dz)),
        p75_delta_over_sigma=float(np.quantile(dz, 0.75)),
        n_DE_fdr05=int((q < alpha).sum()),
        resolution_floor_sd=floor,
        median_m_min_sd=float(np.median(m_min)),
        pct_certifiable_k1=float((m_min < 1.0).mean() * 100),
        pct_certifiable_k2=float((m_min < 2.0).mean() * 100),
        fnr_at_1sd=conditional_false_normalisation_rate(
            1.0, 1.0, nH, nD, nT, crit=3.0),
    )

    for mname, fn in METHODS.items():
        pred = fn(s, k=k) if "Envelope" in mname else fn(s)
        vc = pd.Series(pred).value_counts()
        row[f"{SHORT[mname]}_Restored"] = int(vc.get("Restored", 0))
        row[f"{SHORT[mname]}_Refractory"] = int(vc.get("Refractory", 0))
        row[f"{SHORT[mname]}_Indeterminate"] = int(vc.get("Indeterminate", 0))
    return row


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    rows = []
    for s in STUDIES:
        try:
            rows.append(analyse(s))
            print(f"  done {s.key}")
        except Exception as e:
            print(f"  FAILED {s.key}: {type(e).__name__}: {e}")
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "ndd_cohort.csv", index=False)

    print("\n" + "=" * 100)
    print("PUBLIC THREE-ARM RESCUE EXPERIMENTS IN NEURODEVELOPMENTAL DISORDERS")
    print("=" * 100)
    cols = ["study", "disorder", "intervention", "tier", "n_H", "n_D", "n_T",
            "n_genes", "n_DE_fdr05"]
    print(df[cols].to_string(index=False))

    print("\n" + "=" * 100)
    print("DISEASE EFFECT SIZES AND WHAT EACH DESIGN CAN RESOLVE")
    print("=" * 100)
    cols = ["study", "median_delta_over_sigma", "p75_delta_over_sigma",
            "corr_delta_tau", "resolution_floor_sd", "median_m_min_sd",
            "pct_certifiable_k1", "fnr_at_1sd"]
    print(df[cols].to_string(index=False,
                             float_format=lambda v: f"{v:.3f}"))

    print("\n  median_delta_over_sigma: the typical disease effect, in")
    print("  between-unit SDs. The artifact is largest below about 1.5.")
    print("  fnr_at_1sd: among genes called disease-disrupted, the fraction")
    print("  that would be called 'normalised' if the therapy did nothing.")

    print("\n" + "=" * 100)
    print("GENES CALLED 'RESTORED' BY EACH MEASURE, SAME DATA")
    print("=" * 100)
    cols = ["study"] + [f"{v}_Restored" for v in SHORT.values()]
    print(df[cols].to_string(index=False))

    print("\n" + "=" * 100)
    print("SUMMARY ACROSS THE COHORT")
    print("=" * 100)
    print(f"  studies                       : {len(df)}")
    print(f"  distinct disorders            : {df['disorder'].nunique()}")
    print(f"  distinct series               : {df['accession'].nunique()}")
    print(f"  causal / pharmacological      : "
          f"{(df['tier'] == 'causal').sum()} / "
          f"{(df['tier'] == 'pharmacological').sum()}")
    print(f"  units per arm (min-max)       : "
          f"{df[['n_H','n_D','n_T']].to_numpy().min()}-"
          f"{df[['n_H','n_D','n_T']].to_numpy().max()}")
    print(f"  median |delta|/sigma (range)  : "
          f"{df['median_delta_over_sigma'].min():.2f}-"
          f"{df['median_delta_over_sigma'].max():.2f}")
    print(f"  shared-arm corr (range)       : "
          f"{df['corr_delta_tau'].min():.3f} to "
          f"{df['corr_delta_tau'].max():.3f}")
    print(f"  resolution floor, SDs (range) : "
          f"{df['resolution_floor_sd'].min():.2f}-"
          f"{df['resolution_floor_sd'].max():.2f}")
    print(f"  studies certifying >0% at k=1 : "
          f"{(df['pct_certifiable_k1'] > 0).sum()} of {len(df)}")
    print(f"  false normalisation at 1 SD   : "
          f"{df['fnr_at_1sd'].min()*100:.0f}%-{df['fnr_at_1sd'].max()*100:.0f}%")
    tot = df[[f'{v}_Restored' for v in SHORT.values()]]
    print(f"  'Restored' calls, all studies : "
          + ", ".join(f"{v}={int(tot[f'{v}_Restored'].sum())}"
                      for v in SHORT.values()))
    print(f"\nwritten -> {TABDIR / 'ndd_cohort.csv'}")
