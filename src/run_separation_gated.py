"""Does the separation improve if we look only at established disease genes?

A fair objection to the area-under-the-curve result is that it is computed
over all genes, including the great majority whose disease effect is near
zero, where the rescue fraction is undefined in practice. Published analyses
classify only genes that passed a disease filter first. This script repeats
the separation analysis restricted to genes selected by the rules papers
actually use, so the comparison is on their terms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from estimators import summarise
from ndd_datasets import STUDIES, build
from run_separation import auc
from run_sham import sham_split


def rho_and_gate(logx, st, source_arm, rng):
    out = sham_split(logx, st, source_arm, rng)
    if out is None:
        return None
    lx, s_tab = out
    s = summarise(lx, s_tab, shrink=True, unit="donor")
    d_est, d_se = s.delta()
    r_est, _ = s.residual()
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = 1.0 - r_est / d_est
    p = 2 * stats.t.sf(np.abs(d_est / d_se), s.df_b)
    q = bh_fdr(p)
    gates = {
        "all genes": np.ones(len(rho), bool),
        "|lfc| > 1": np.abs(d_est) > 1.0,
        "p < 0.05": p < 0.05,
        "FDR < 0.05": q < 0.05,
        "FDR < 0.05 and |lfc| > 1": (q < 0.05) & (np.abs(d_est) > 1.0),
    }
    return rho, gates


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for study in STUDIES:
        try:
            logx, st = build(study)
        except Exception:
            continue
        acc = {}
        ns = {}
        for _ in range(30):
            a = rho_and_gate(logx, st, "H", rng)
            b = rho_and_gate(logx, st, "D", rng)
            if a is None or b is None:
                break
            rp, gp = a
            rn, gn = b
            for g in gp:
                # gate each arm on its own disease contrast, as a real
                # analysis would
                sp, sn = rp[gp[g]], rn[gn[g]]
                if len(sp) < 30 or len(sn) < 30:
                    continue
                acc.setdefault(g, []).append(auc(sp, sn))
                ns.setdefault(g, []).append(min(len(sp), len(sn)))
        if not acc:
            continue
        for g, v in acc.items():
            rows.append(dict(study=study.key, accession=study.accession,
                             gate=g, auc=float(np.nanmean(v)),
                             n_genes=int(np.mean(ns[g]))))
        print(f"  done {study.key}")

    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "separation_gated.csv", index=False)

    print("\n" + "=" * 88)
    print("AUC FOR SEPARATING COMPLETE FROM ABSENT RESCUE, BY GENE FILTER")
    print("=" * 88)
    piv = df.pivot_table(index="study", columns="gate", values="auc")
    order = ["all genes", "|lfc| > 1", "p < 0.05", "FDR < 0.05",
             "FDR < 0.05 and |lfc| > 1"]
    piv = piv[[c for c in order if c in piv.columns]]
    print(piv.to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nnumber of genes passing each filter (per arm)")
    pn = df.pivot_table(index="study", columns="gate", values="n_genes")
    pn = pn[[c for c in order if c in pn.columns]]
    print(pn.to_string(float_format=lambda v: f"{v:.0f}"))

    print("\n" + "-" * 88)
    best = piv.max(axis=1)
    print("  best AUC achievable under any filter, per study:")
    for k, v in best.items():
        print(f"    {k:<16} {v:.3f}")
    print(f"\n  range across studies, any filter : "
          f"{best.min():.3f}-{best.max():.3f}")
    print(f"  all-genes range                  : "
          f"{piv['all genes'].min():.3f}-{piv['all genes'].max():.3f}")
    print(f"\nwritten -> {TABDIR / 'separation_gated.csv'}")
