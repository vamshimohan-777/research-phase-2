"""The limma duplicateCorrelation check of the unit-of-replication analysis
(analysis plan v10, section 3.2; H3).

For every dataset with at least 3 independent units per group and replicate
libraries within units, the libraries are analysed separately with the unit
as a block (dupcor_check.R). The standardised disease effect at the unit
level is x = t * sqrt(1/n_H + 1/n_D), with n the numbers of units, and its
resolvable fractions are computed exactly as for the averaged units
(run_units.resolvability). Datasets with one library per unit are the same
in both analyses. The H3 contrast (genetic vs idiopathic, Wilcoxon on the
resolvable fraction at 6 units per group) is then repeated with the check's
values.

    python run_dupcor_check.py  -> results/tables/v10_units_dupcor.csv
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, TABDIR
from run_corpus import prepare
from run_units import resolvability

RSCRIPT = r"C:\Users\kasiv\AppData\Local\Programs\R\R-4.6.1\bin\Rscript.exe"
WORK = DATA_PROC / "v10_dupcor"


def export():
    ann = pd.read_csv(TABDIR / "v10_unit_annotation.csv")
    summ = pd.read_csv(TABDIR / "v10_unit_summary.csv").set_index("gse")
    WORK.mkdir(parents=True, exist_ok=True)
    done = []
    for gse, s in summ.iterrows():
        rep = (s["libraries_H"] > s["units_H"]) or (s["libraries_D"] > s["units_D"])
        if not (s["sufficient"] and rep):
            continue
        path = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
        z = np.load(path, allow_pickle=False)
        gsms = list(z["cols"].astype(str))
        lx, st, _, _ = prepare(path)
        a = ann[ann["gse"] == gse].set_index("gsm").loc[gsms]
        lx.columns = gsms
        lx.index = [f"g{i}" for i in range(len(lx))]
        lx.to_csv(WORK / f"{gse}_expr.csv")
        pd.DataFrame(dict(library=gsms, arm=a["arm"].to_numpy(),
                          unit=a["unit"].to_numpy())).to_csv(
            WORK / f"{gse}_design.csv", index=False)
        done.append(gse)
    return done


def main():
    sets = export()
    print(f"{len(sets)} datasets with replicate libraries: {', '.join(sets)}",
          flush=True)
    subprocess.run([RSCRIPT, str(Path(__file__).with_name("dupcor_check.R")),
                    str(WORK)], check=True)
    summ = pd.read_csv(TABDIR / "v10_unit_summary.csv").set_index("gse")
    cor = pd.concat([pd.read_csv(WORK / f"{g}_dupcor_summary.csv")
                     for g in sets]).set_index("gse")
    rows = []
    for gse in sets:
        if not bool(cor.loc[gse, "estimable"]):
            rows.append(dict(gse=gse, analysis="dupcor", estimable=False,
                             correlation=np.nan))
            continue
        r = pd.read_csv(WORK / f"{gse}_dupcor.csv")
        nH, nD = summ.loc[gse, "units_H"], summ.loc[gse, "units_D"]
        v = 1.0 / nH + 1.0 / nD
        x = r["t"].to_numpy() * np.sqrt(v)
        df_tot = float(np.median(r["df_total"]))
        rows.append(dict(gse=gse, analysis="dupcor", estimable=True,
                         n_H=nH, n_D=nD,
                         correlation=cor.loc[gse, "correlation"],
                         **resolvability(x, v, df_tot)))
    d = pd.DataFrame(rows)
    units = pd.read_csv(TABDIR / "v10_units_resolvable.csv")
    unit = units[units["analysis"] == "unit"].set_index("gse")
    d["res6_unit"] = d["gse"].map(unit["res6"])
    d.to_csv(TABDIR / "v10_units_dupcor.csv", index=False)
    print(d[["gse", "estimable", "correlation", "res6", "res6_unit"]]
          .round(3).to_string(index=False))
    # the H3 contrast with the check's values where they exist
    # datasets whose correlation is not estimable keep the averaged value
    u = unit.copy()
    est = d[d["estimable"]].set_index("gse")["res6"]
    u.loc[est.index, "res6"] = est
    gen = u[u["category"] == "genetic condition"]["res6"]
    idi = u[u["category"] == "idiopathic autism"]["res6"]
    p = stats.mannwhitneyu(gen, idi, alternative="two-sided").pvalue
    print(f"H3 with the check: genetic median {gen.median():.3f} (n={len(gen)})"
          f" vs idiopathic {idi.median():.3f} (n={len(idi)}), p = {p:.3f}")


if __name__ == "__main__":
    main()
