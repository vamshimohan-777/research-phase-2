"""The share of disease genes reported as rescued, in each rescue experiment.

For every three-arm series in the cohort, the share of disease genes that
each published call rule reports as rescued by the real therapy is set
against the share the same rule would report, at the same design and for the
same disease signature, if the treated animals were in truth untreated
(no rescue) or healthy (complete rescue). The two reference shares are
predicted from the healthy and disease arms alone, through the deconvolved
distribution of true disease effects, so they do not use the treated arm.

An observed share is informative only to the extent that the band between
the two references is wide: where it is narrow, a therapy that did nothing
and one that did everything would be reported alike.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from calls import GATES, RULES, calls, rates, simulate_rates
from config import TABDIR
from ebayes import fit_prior
from ndd_datasets import STUDIES, build
from run_cohort_predict import deconvolve, organoid_donor_level


def observed(lx, st):
    """Observed shares with the real treated arm, same tests as predicted."""
    X = lx.to_numpy(float)
    A = {a: X[:, (st["arm"] == a).to_numpy()] for a in ("H", "D", "T")}
    nH, nD, nT = (A[a].shape[1] for a in ("H", "D", "T"))
    df = nH + nD - 2
    s2 = (((A["H"] - A["H"].mean(1, keepdims=True)) ** 2).sum(1) +
          ((A["D"] - A["D"].mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    else:
        s2, dft = np.full_like(s2, s02), 1e6
    g, r = calls(A["H"].mean(1), A["D"].mean(1), A["T"].mean(1), s2, dft,
                 nH, nD, nT)
    return rates(g, r)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    rows = []
    for study in STUDIES:
        lx, st = build(study)
        (grid, w), nH, nD, d0, _ = deconvolve(lx, st)
        nT = int((st["arm"] == "T").sum())
        pred = simulate_rates(grid, w, nH, nD, nT, d0, n_genes=60000, seed=7)
        obs = observed(lx, st)
        row = dict(study=study.key, series=study.accession,
                   disorder=study.disorder, intervention=study.intervention,
                   n_H=nH, n_D=nD, n_T=nT)
        row.update({f"obs_{k}": v for k, v in obs.items()})
        row.update({f"pred_{k}": v for k, v in pred.items()})
        rows.append(row)
    # organoid: healthy and disease lines only; the treated-arm annotations
    # of this series conflict in GEO, so no observed share is reported
    lx, st, nT = organoid_donor_level()
    (grid, w), nH, nD, d0, _ = deconvolve(lx, st)
    pred = simulate_rates(grid, w, nH, nD, nT, d0, n_genes=60000, seed=7)
    row = dict(study="sma_organoid", series="GSE290979",
               disorder="Spinal muscular atrophy (human organoid)",
               intervention="r6-morpholino", n_H=nH, n_D=nD, n_T=nT)
    row.update({f"pred_{k}": v for k, v in pred.items()})
    rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "cohort_calls.csv", index=False)

    for gate in GATES:
        print("\n" + "=" * 100)
        print(f"SHARE OF DISEASE GENES CALLED RESCUED  (gate: {gate})  --  "
              "observed with the real therapy, and predicted if the treated "
              "arm were untreated (none) or healthy (complete)")
        print("=" * 100)
        for rule in RULES:
            t = df[["study"]].copy()
            t["n_gated"] = df.get(f"obs_n_{gate}")
            t["frac_gated_pred"] = df[f"pred_frac_{gate}"]
            t["none"] = df[f"pred_{gate}_{rule}_n"]
            t["observed"] = df.get(f"obs_{gate}_{rule}")
            t["complete"] = df[f"pred_{gate}_{rule}_c"]
            t["band"] = t["complete"] - t["none"]
            print(f"\n  rule: {rule}")
            print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwritten -> {TABDIR / 'cohort_calls.csv'}")
