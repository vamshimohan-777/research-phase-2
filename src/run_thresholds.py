"""Floors, ceilings and separation by selection threshold and group size.

The main analysis selects disease genes at p < 0.05 (the most permissive rule
in use) or FDR < 0.05, with each dataset split into halves as large as it
allows (a median of three units per group). Here both choices are varied in
the same constructed experiments:

  thresholds  p < 0.05; FDR < 0.20, 0.10, 0.05 (Benjamini-Hochberg); and a
              local false sign rate below 0.10 under ashr's model (a
              zero-centred normal mixture with its null-biased prior,
              ebrescue.ash_lfsr; checked against the R package);
  group size  m = 2 to 6 units per group, wherever 2m units fit in both the
              healthy and the disease group, so that results at the sizes
              published studies use (a median of 4.5) are measured directly
              rather than extrapolated.

For every dataset, size and threshold: genes selected, the separation (AUC)
of completely rescued from unrescued genes by the rescue fraction and by the
Bayes likelihood ratio, and the floor and ceiling of each criterion.

    python run_thresholds.py [workers] [n_splits_ndd] [n_splits_general]
        -> results/tables/thresholds_raw.csv   one row per split
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import TABDIR

SIZES = (2, 3, 4, 5, 6)
N_SPLITS = 10
GATES = ("p05", "q20", "q10", "q05", "lfsr10")
RULES = ("direction", "ratio", "venn", "reversal")
MIN_GENES = 30


def one(args):
    path, which, n_splits = args
    from scipy import stats
    from calls import calls
    from deconv import npmle
    from ebayes import bh_fdr, fit_prior
    from ebrescue import ash_lfsr, components
    from run_corpus import prepare, seed_of
    from sham2 import auc

    gse = path.stem
    lx, st, nH, nD = prepare(path)
    X = lx.to_numpy(float)
    iH = np.where(st["arm"].to_numpy() == "H")[0]
    iD = np.where(st["arm"].to_numpy() == "D")[0]
    rng = np.random.default_rng(seed_of(gse) + 23)
    rows = []
    for m in SIZES:
        if 2 * m > min(len(iH), len(iD)):
            break
        for k in range(n_splits):
            pH, pD = rng.permutation(iH), rng.permutation(iD)
            H1, H2 = X[:, pH[:m]], X[:, pH[m:2 * m]]
            D1, D2 = X[:, pD[:m]], X[:, pD[m:2 * m]]
            df = 2 * (m - 1)
            s2 = (((H1 - H1.mean(1, keepdims=True)) ** 2).sum(1) +
                  ((D1 - D1.mean(1, keepdims=True)) ** 2).sum(1)) / df
            d0, s02 = fit_prior(s2, df)
            if np.isfinite(d0):
                s2m, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
            else:
                s2m, dft = np.full_like(s2, s02), 1e6
            h, d = H1.mean(1), D1.mean(1)
            sig = np.sqrt(s2m)
            x = (d - h) / sig
            p = 2 * stats.t.sf(np.abs(x) / np.sqrt(2 / m), dft)
            q = bh_fdr(p)
            grid, w = npmle(x, 2 / m, n_grid=121)
            lf, _, _ = ash_lfsr(x, np.sqrt(2 / m))
            gates = {"p05": p < 0.05, "q20": q < 0.20, "q10": q < 0.10,
                     "q05": q < 0.05, "lfsr10": lf < 0.10}
            tc, tn = H2.mean(1), D2.mean(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                rc, rn = (d - tc) / (d - h), (d - tn) / (d - h)
            # the Bayes likelihood ratio, for the genes any gate selects
            use = np.zeros(len(x), bool)
            for msk in gates.values():
                use |= msk
            llr = {}
            for name, t in (("c", tc), ("n", tn)):
                full = np.full(len(x), np.nan)
                if use.any():
                    comp = components(x[use], ((t - h) / sig)[use], grid, w,
                                      m, m, m)
                    full[use] = (np.log(np.maximum(comp["L_c"], 1e-300)) -
                                 np.log(np.maximum(comp["L_n"], 1e-300)))
                llr[name] = full
            _, r_c = calls(h, d, tc, s2m, dft, m, m, m)
            _, r_n = calls(h, d, tn, s2m, dft, m, m, m)
            for gname, mask in gates.items():
                n = int(mask.sum())
                row = dict(gse=gse, set=which, m=m, split=k, gate=gname,
                           n_genes=n, frac_genes=n / len(mask))
                if n >= MIN_GENES:
                    row["auc_ratio"] = auc(rc[mask], rn[mask])
                    row["auc_llr"] = auc(llr["c"][mask], llr["n"][mask])
                    for rule in RULES:
                        row[f"floor_{rule}"] = float(r_n[rule][mask].mean())
                        row[f"ceil_{rule}"] = float(r_c[rule][mask].mean())
                rows.append(row)
    return rows


if __name__ == "__main__":
    from analyse_v3 import load_sets
    from run_corpus import SETS
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n_ndd = int(sys.argv[2]) if len(sys.argv) > 2 else N_SPLITS
    n_gen = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    _, n, g, _ = load_sets()
    jobs = [(SETS["ndd"][0] / f"{x}.npz", "ndd", n_ndd)
            for x in sorted(n["gse"])]
    jobs += [(SETS["general"][0] / f"{x}.npz", "general", n_gen)
             for x in sorted(g["gse"])]
    print(f"{len(jobs)} datasets", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, jobs):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "thresholds_raw.csv", index=False)
    pd.set_option("display.width", 220)
    per = (df.groupby(["set", "gse", "m", "gate"])
             .median(numeric_only=True).reset_index())
    print(per[per["set"] == "ndd"].groupby(["m", "gate"])[
        ["n_genes", "auc_ratio", "auc_llr", "floor_direction",
         "floor_venn", "ceil_venn"]].median().round(3).to_string())
    print(f"written -> {TABDIR / 'thresholds_raw.csv'}")
