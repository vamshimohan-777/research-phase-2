"""Pooled rescue in each cohort experiment, with unit-bootstrap intervals.

The corrected slope (run_pooled_validation.estimands) over genes passing the
disease filter at FDR < 0.05, where at least 100 pass; intervals resample
animals within each arm. This is an estimate of the same quantity as the
calibrated position of the reported share, obtained in a different way, so
agreement between the two is a check on both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import RANDOM_SEED, TABDIR
from ndd_datasets import STUDIES, build
from run_pooled_validation import estimands

N_BOOT = 400


if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for study in STUDIES:
        lx, st = build(study)
        X = lx.to_numpy(float)
        idx = {a: np.where(st["arm"].to_numpy() == a)[0] for a in "HDT"}
        est = estimands(X[:, idx["H"]], X[:, idx["D"]], X[:, idx["T"]])
        row = dict(study=study.key, series=study.accession)
        if est is None:
            row.update(n_set=np.nan)
            rows.append(row)
            print(f"  {study.key:<16} fewer than 100 genes at FDR < 0.05")
            continue
        boots = []
        for _ in range(N_BOOT):
            b = {a: rng.choice(v, len(v), replace=True) for a, v in idx.items()}
            e = estimands(X[:, b["H"]], X[:, b["D"]], X[:, b["T"]])
            if e is not None:
                boots.append(e)
        bt = pd.DataFrame(boots)
        row.update(n_set=est["n_set"], n_boot=len(bt))
        for k in ("slope_naive", "slope_corrected"):
            lo, hi = np.nanquantile(bt[k], [0.025, 0.975])
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = est[k], lo, hi
        rows.append(row)
        print(f"  {study.key:<16} genes {est['n_set']:>5}  corrected "
              f"{est['slope_corrected']:.2f} [{row['slope_corrected_lo']:.2f}, "
              f"{row['slope_corrected_hi']:.2f}]  naive "
              f"{est['slope_naive']:.2f}")
    pd.DataFrame(rows).to_csv(TABDIR / "cohort_pooled.csv", index=False)
    print(f"\nwritten -> {TABDIR / 'cohort_pooled.csv'}")
