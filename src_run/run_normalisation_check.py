"""Does analysing deposited normalised values instead of counts change the
results for a treatment experiment?

Seven treatment series deposited only normalised values (normalised counts,
counts or transcripts per million, FPKM), which are analysed on the log scale
without size factors. For every series with raw counts, the experiment is
analysed twice: from its counts, as in the paper, and from the same counts
converted to counts per million and passed through the path used for the
normalised series. Agreement of the disease filter, the predicted resolution,
the floors and ceilings and the calibrated position between the two says
whether the normalised series can be read on the same footing.

    python run_normalisation_check.py  ->  results/tables/normalisation_check.csv
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from calls import RULES, simulate_rates
from config import TABDIR
from deconv import predicted_error_rates
from ndd_datasets import LOADERS, STUDIES, build
from run_cohort_calls import observed
from run_cohort_predict import deconvolve


def as_cpm(study):
    """The study's own counts, converted to counts per million and analysed
    as a normalised series."""
    df, arm = LOADERS[study.key]()
    keep = [c for c, a in arm.items() if a in ("H", "D", "T")]
    counts = df[keep].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    cpm = counts / counts.sum(axis=0) * 1e6
    LOADERS[f"{study.key}__cpm"] = lambda: (cpm, arm)
    return build(replace(study, key=f"{study.key}__cpm", normalised=True))


def summary(lx, st):
    (grid, w), nH, nD, d0, obs_fdr = deconvolve(lx, st)
    nT = int((st["arm"] == "T").sum())
    r = predicted_error_rates(grid, w, nH, nD, nT, n_genes=20000, seed=1,
                              d0=d0)
    pred = simulate_rates(grid, w, nH, nD, nT, d0, n_genes=20000, seed=7)
    obs = observed(lx, st)
    out = dict(fdr=obs_fdr, auc_p05=r["auc_ratio_p05"])
    pos = []
    for rule in RULES:
        fl, ce = pred[f"p05_{rule}_n"], pred[f"p05_{rule}_c"]
        ob = obs[f"p05_{rule}"]
        out[f"floor_{rule}"], out[f"ceil_{rule}"] = fl, ce
        pos.append((ob - fl) / (ce - fl) if ce - fl > 0.05 else np.nan)
    out["position"] = float(np.nanmean(pos)) if np.isfinite(pos).any() \
        else np.nan
    return out


if __name__ == "__main__":
    rows = []
    for s in STUDIES:
        if s.normalised:
            continue
        a = summary(*build(s))
        b = summary(*as_cpm(s))
        row = dict(study=s.key, series=s.accession)
        row.update({f"{k}_counts": v for k, v in a.items()})
        row.update({f"{k}_cpm": v for k, v in b.items()})
        rows.append(row)
        print(f"{s.key:<16} position {a['position']:+.2f} vs {b['position']:+.2f}"
              f"  floor(venn) {a['floor_venn']:.2f} vs {b['floor_venn']:.2f}"
              f"  AUC p05 {a['auc_p05']:.2f} vs {b['auc_p05']:.2f}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "normalisation_check.csv", index=False)
    ok = t.dropna(subset=["position_counts", "position_cpm"])
    print(f"\n{len(t)} experiments; calibrated position r = "
          f"{np.corrcoef(ok['position_counts'], ok['position_cpm'])[0, 1]:.3f},"
          f" median |difference| "
          f"{(ok['position_counts'] - ok['position_cpm']).abs().median():.3f}")
    fl = np.concatenate([t[f"floor_{r}_counts"] for r in RULES])
    fc = np.concatenate([t[f"floor_{r}_cpm"] for r in RULES])
    print(f"floors r = {np.corrcoef(fl, fc)[0, 1]:.3f}, median |difference| "
          f"{np.median(np.abs(fl - fc)):.3f}")
    print(f"written -> {TABDIR / 'normalisation_check.csv'}")
