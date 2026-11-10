"""Where does each published rescue experiment sit?

For every rescue series in the cohort, the deconvolved distribution of true
disease effects is estimated from its healthy and disease arms alone, and the
separation a per-gene rescue call can achieve AT THAT STUDY'S OWN DESIGN
(n_H, n_D, n_T) is predicted. Only the healthy and disease arms are used, so
the prediction does not depend on the treated arm at all -- including in
GSE290979, whose treated and control-oligo annotations conflict in GEO.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scipy import stats

from config import TABDIR
from deconv import npmle, predicted_error_rates
from ebayes import bh_fdr, fit_prior
from ndd_datasets import STUDIES, build


def deconvolve(lx, st):
    X = lx.to_numpy(float)
    H = X[:, (st["arm"] == "H").to_numpy()]
    D = X[:, (st["arm"] == "D").to_numpy()]
    nH, nD = H.shape[1], D.shape[1]
    df = nH + nD - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    s2 = (d0 * s02 + df * s2) / (d0 + df) if np.isfinite(d0) else np.full_like(s2, s02)
    x = (D.mean(1) - H.mean(1)) / np.sqrt(s2)
    # observed share of genes passing the disease filter, with the same
    # moderated pooled-variance t test the prediction simulates; it checks
    # the prediction on the one quantity observable without a treated arm
    t = x / np.sqrt(1 / nH + 1 / nD)
    obs = float((bh_fdr(2 * stats.t.sf(np.abs(t), df + d0)) < 0.05).mean())
    return npmle(x, 1 / nH + 1 / nD), nH, nD, d0, obs


def organoid_donor_level():
    """GSE290979 at the line level, healthy and untreated SMA arms only."""
    from load_data import build as build_org
    logx, _, st, _ = build_org("meta")
    keep = st["arm"].isin(["H", "D"])
    st = st[keep]
    cols, rows = [], []
    for (arm, donor), sub in st.groupby(["arm", "donor"]):
        cols.append(logx[sub.index].mean(axis=1).rename(f"{arm}_{donor}"))
        rows.append(dict(name=f"{arm}_{donor}", arm=arm))
    lx = pd.concat(cols, axis=1)
    s = pd.DataFrame(rows).set_index("name")
    return lx, s, 2       # two treated lines in the original design


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    rows = []
    for study in STUDIES:
        lx, st = build(study)
        (grid, w), nH, nD, d0, obs = deconvolve(lx, st)
        nT = int((st["arm"] == "T").sum())
        r = predicted_error_rates(grid, w, nH, nD, nT, seed=1, d0=d0)
        rows.append(dict(study=study.key, series=study.accession,
                         disorder=study.disorder, intervention=study.intervention,
                         n_H=nH, n_D=nD, n_T=nT, d0=d0, obs_frac_gated=obs, **r))
    lx, st, nT = organoid_donor_level()
    (grid, w), nH, nD, d0, obs = deconvolve(lx, st)
    r = predicted_error_rates(grid, w, nH, nD, nT, seed=1, d0=d0)
    rows.append(dict(study="sma_organoid", series="GSE290979",
                     disorder="Spinal muscular atrophy (human organoid)",
                     intervention="r6-morpholino", n_H=nH, n_D=nD, n_T=nT,
                     d0=d0, obs_frac_gated=obs, **r))
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "cohort_predicted.csv", index=False)
    cols = ["study", "n_H", "n_D", "n_T", "obs_frac_gated", "frac_gated",
            "auc_ratio",
            "auc_oracle", "auc_ratio_gated", "auc_oracle_gated",
            "missed_rescue", "false_rescue"]
    print("PREDICTED SEPARATION OF PER-GENE RESCUE CALLS AT EACH STUDY'S DESIGN")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwritten -> {TABDIR / 'cohort_predicted.csv'}")
