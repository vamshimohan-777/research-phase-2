"""The Python side of the count-model checks, on the splits that
count_check.R tests (export_count_splits.py): the moderated t test of the
main analysis (constant prior, and with the prior trended on mean
expression), and optionally PyDESeq2, so that each can be set against the
reference implementations comparison by comparison.

    python run_count_check.py <worker> <n_workers> [--deseq] [--cpus N]
                              [--max-split K] [--datasets a,b,c] [--tag T]
        -> results/tables/count_check_py[_T]_<worker>.tsv

PyDESeq2 is slow on this machine, so it is run on a subset of datasets and
splits (--deseq --max-split 4 --datasets ...) to show that it agrees with R.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

from config import DATA_PROC, TABDIR
from ebayes import bh_fdr

IN = DATA_PROC / "count_check"


def log_values(C):
    """log2(count / size factor + 1), median-of-ratios as run_corpus.prepare."""
    C = C.astype(float)
    ok = (C > 0).all(axis=1)
    if ok.sum() > 500:
        lg = np.log(C[ok])
        sf = np.exp(np.median(lg - lg.mean(axis=1, keepdims=True), axis=0))
    else:
        lib = C.sum(axis=0)
        sf = lib / lib.mean()
    sf = sf / np.exp(np.mean(np.log(sf)))
    return np.log2(C / sf + 1.0)


def summ(p, q):
    from nullcheck import inflation
    p = np.where(np.isfinite(p), p, 1.0)
    q = np.where(np.isfinite(q), q, 1.0)
    return dict(n_fdr=int((q < 0.05).sum()), p05=float((p < 0.05).mean()),
                lam=inflation(p))


def main():
    import argparse
    from nullcheck import two_group_t
    from run_deseq2 import deseq
    ap = argparse.ArgumentParser()
    ap.add_argument("worker", type=int)
    ap.add_argument("n_workers", type=int)
    ap.add_argument("--deseq", action="store_true")
    ap.add_argument("--cpus", type=int, default=2)
    ap.add_argument("--max-split", type=int, default=None)
    ap.add_argument("--datasets", default=None)
    ap.add_argument("--tag", default="")
    a_ = ap.parse_args()
    ds = pd.read_csv(IN / "datasets.tsv", sep="\t")
    names = list(ds["name"])
    if a_.datasets:
        names = [n for n in names if n in set(a_.datasets.split(","))]
    mine = [n for i, n in enumerate(names) if i % a_.n_workers == a_.worker]
    tag = f"_{a_.tag}" if a_.tag else ""
    out = TABDIR / f"count_check_py{tag}_{a_.worker}.tsv"
    n_cpus = a_.cpus
    rows = []
    for name in mine:
        C = pd.read_csv(IN / f"{name}_counts.tsv.gz", sep="\t",
                        index_col=0).to_numpy(np.int64)
        X = log_values(C)
        sp = pd.read_csv(IN / f"{name}_splits.tsv", sep="\t", dtype=str)
        if a_.max_split is not None:
            sp = sp[sp["split"].astype(int) < a_.max_split]
        for _, r in sp.iterrows():
            ia = np.array(r["A"].split(";"), int)
            ib = np.array(r["B"].split(";"), int)
            res = {}
            for meth, trend in (("modt", False), ("modt_trend", True)):
                p = two_group_t(X[:, ia], X[:, ib], trend=trend)
                res[meth] = summ(p, bh_fdr(p))
            if a_.deseq:
                lab = ["A"] * len(ia) + ["B"] * len(ib)
                f = deseq(np.hstack([C[:, ia], C[:, ib]]), lab,
                          [("B", "A")], n_cpus)
                _, p, q = f[("B", "A")]
                res["PyDESeq2"] = summ(p, q)
            for meth, v in res.items():
                rows.append(dict(name=name, kind=r["kind"],
                                 split=int(r["split"]), method=meth, **v))
        print(f"  {name}: {len(sp)} splits", flush=True)
        pd.DataFrame(rows).to_csv(out, sep="\t", index=False)
    print(f"written -> {out}")


if __name__ == "__main__":
    main()
