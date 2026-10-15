"""Export counts and fixed splits so that the count-model checks in R and in
Python test exactly the same comparisons.

For each of the 26 neurodevelopmental datasets and each mouse treatment
series with raw counts and at least four units in the smaller group:

  HH, DD  two halves of the healthy (or disease) group, where nothing should
          differ: the calibration of each test;
  HD      the reference halves of a constructed experiment, H1 against D1
          with m = min(n_H, n_D) // 2 units each: the disease genes.

Counts are those of the genes the main analysis keeps.

    python export_count_splits.py [n_null] [n_hd]
        -> data/processed/count_check/<name>_counts.tsv.gz
           data/processed/count_check/<name>_splits.tsv
           data/processed/count_check/datasets.tsv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from config import DATA_PROC

OUT = DATA_PROC / "count_check"
OUT.mkdir(parents=True, exist_ok=True)


def make_splits(arm, rng, n_null, n_hd):
    rows = []
    for a in ("H", "D"):
        idx = np.where(arm == a)[0]
        k = len(idx) // 2
        if k < 2:
            continue
        for s in range(n_null):
            p = rng.permutation(idx)
            rows.append(dict(kind=a + a, split=s, A=p[:k], B=p[k:2 * k]))
    iH, iD = np.where(arm == "H")[0], np.where(arm == "D")[0]
    m = min(len(iH), len(iD)) // 2
    if m >= 2:
        for s in range(n_hd):
            rows.append(dict(kind="HD", split=s,
                             A=rng.permutation(iH)[:m],
                             B=rng.permutation(iD)[:m]))
    for r in rows:
        r["A"] = ";".join(map(str, r["A"]))
        r["B"] = ";".join(map(str, r["B"]))
    return pd.DataFrame(rows)


def human():
    from run_null_diagnosis import load
    from run_corpus import seed_of
    from analyse_v3 import load_sets
    _, n, _, _ = load_sets()
    for gse in sorted(n["gse"]):
        counts, genes, cols, arm, keep, X = load(DATA_PROC / "ndd_corpus" /
                                                 f"{gse}.npz")
        C = np.round(counts[keep]).astype(np.int64)
        yield gse, "human", C, genes[keep], arm, seed_of(gse) + 101


def mouse():
    from run_deseq2 import mouse_sets
    for key, C, X, arm, seed in mouse_sets():
        yield key, "mouse", np.asarray(C, np.int64), \
            np.array([f"g{i}" for i in range(C.shape[0])]), arm, seed + 101


def main():
    n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    n_hd = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    meta = []
    for gen in (human(), mouse()):
        for name, species, C, genes, arm, seed in gen:
            rng = np.random.default_rng(seed)
            sp = make_splits(np.asarray(arm), rng, n_null, n_hd)
            pd.DataFrame(C, index=genes,
                         columns=[f"s{i}" for i in range(C.shape[1])]).to_csv(
                OUT / f"{name}_counts.tsv.gz", sep="\t")
            sp.to_csv(OUT / f"{name}_splits.tsv", sep="\t", index=False)
            meta.append(dict(name=name, species=species, n_genes=C.shape[0],
                             n_H=int((arm == "H").sum()),
                             n_D=int((arm == "D").sum()), n_splits=len(sp)))
            print(f"  {name}: {C.shape[0]} genes, {len(sp)} splits",
                  flush=True)
    pd.DataFrame(meta).to_csv(OUT / "datasets.tsv", sep="\t", index=False)
    print(f"written -> {OUT}")


if __name__ == "__main__":
    main()
