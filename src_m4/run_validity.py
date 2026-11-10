"""When is the reported rescue fraction a valid measurement?

Consolidates every real-data null experiment -- the rescue series large
enough to split, and the independent case-control series -- and relates the
separation the rescue fraction achieves to the strength of the disease
signature in the same data. The result is a practical admissibility
criterion, and a count of how many published rescue experiments meet it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import TABDIR

LABEL = {
    "dravet_cx": ("GSE171191", "Dravet (cortex)"),
    "dravet_hip": ("GSE171191", "Dravet (hippocampus)"),
    "sma_nusinersen": ("GSE206400", "SMA (spinal cord)"),
    "sma_ms023": ("GSE206400", "SMA (spinal cord)"),
}
DISORDER = {"rett": "Rett", "fragile_x": "Fragile X", "sma": "SMA",
            "dravet": "Dravet", "tuberous_sclerosis": "Tuberous sclerosis",
            "phelan_mcdermid": "Phelan-McDermid",
            "angelman": "Angelman"}


def build_table():
    rows = []

    # case-control series
    b = pd.read_csv(TABDIR / "sham_broad.csv")
    for _, r in b.iterrows():
        rows.append(dict(series=r["gse"],
                         disorder=DISORDER.get(r["disorder"], r["disorder"]),
                         source="case-control",
                         n_DE=int(r["n_DE_fdr05"]),
                         median_dz=float(r["median_delta_over_sigma"]),
                         auc_all=float(r["auc_all"]),
                         auc_gated=float(r["auc_gated"])))

    # rescue series large enough to split
    g = pd.read_csv(TABDIR / "separation_gated.csv")
    coh = pd.read_csv(TABDIR / "ndd_cohort.csv").set_index("study")
    piv = g.pivot_table(index="study", columns="gate", values="auc")
    seen = set()
    for study in piv.index:
        acc, name = LABEL.get(study, (study, study))
        if acc in seen:          # same H and D arms: the sham is identical
            continue
        seen.add(acc)
        gated = piv.loc[study].get("FDR < 0.05", np.nan)
        if not np.isfinite(gated):
            gated = piv.loc[study].get("p < 0.05", np.nan)
        rows.append(dict(series=acc, disorder=name, source="rescue",
                         n_DE=int(coh.loc[study, "n_DE_fdr05"]),
                         median_dz=float(
                             coh.loc[study, "median_delta_over_sigma"]),
                         auc_all=float(piv.loc[study]["all genes"]),
                         auc_gated=float(gated)))
    return pd.DataFrame(rows).sort_values("n_DE").reset_index(drop=True)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = build_table()
    df.to_csv(TABDIR / "validity.csv", index=False)

    print("=" * 92)
    print("WHEN IS THE REPORTED RESCUE FRACTION A VALID MEASUREMENT?")
    print("  every real-data null experiment, ordered by disease-signature")
    print("  strength. AUC is the separation between completely rescued and")
    print("  unrescued genes achieved on that dataset.")
    print("=" * 92)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    ok = df[df["n_DE"] >= 500]
    bad = df[df["n_DE"] < 500]
    print("\n" + "-" * 92)
    print(f"  series with >= 500 disease genes : {len(ok)}, "
          f"gated AUC {ok['auc_gated'].min():.3f}-{ok['auc_gated'].max():.3f}")
    print(f"  series with <  500 disease genes : {len(bad)}, "
          f"gated AUC " +
          ("not computable (too few genes survive the filter in the split)"
           if bad["auc_gated"].isna().all()
           else f"{bad['auc_gated'].min():.3f}-{bad['auc_gated'].max():.3f}"))
    print(f"  ungated AUC, low-signature series: "
          f"{bad['auc_all'].min():.3f}-{bad['auc_all'].max():.3f}")
    fin = df.dropna(subset=["auc_gated"])
    if len(fin) > 2:
        r = np.corrcoef(np.log10(df["n_DE"] + 1), df["auc_all"])[0, 1]
        print(f"  corr(log10 disease genes, ungated AUC) : {r:+.3f}")

    print("\n" + "=" * 92)
    print("HOW MANY PUBLISHED RESCUE EXPERIMENTS MEET THE CRITERION?")
    print("=" * 92)
    coh = pd.read_csv(TABDIR / "ndd_cohort.csv")
    coh = coh[["study", "disorder", "n_DE_fdr05"]].copy()
    coh.loc[len(coh)] = ["sma_organoid", "SMA (human organoid)", 10]
    coh["admissible"] = coh["n_DE_fdr05"] >= 500
    print(coh.to_string(index=False))
    n_ok = int(coh["admissible"].sum())
    print(f"\n  {n_ok} of {len(coh)} study-arms reach 500 disease genes at the")
    print(f"  biological unit; {len(coh) - n_ok} do not, and in those the")
    print("  rescue fraction cannot be validated even in principle.")
    print(f"\nwritten -> {TABDIR / 'validity.csv'}")
