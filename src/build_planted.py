"""Labelled experiments with planted gene-level structure (analysis plan v10,
sections 3.7 and 5.1).

From the raw counts of the human neurodevelopmental datasets, each split
gives reference halves H1, D1 and held-out halves H2, D2 of m units. The
treated arm keeps the real biological noise of held-out samples:

  graded  binomial thinning (Gerard 2020). Each pair (H2_j, D2_j) is first
          thinned to a common depth. A gene up in disease (by the held-out
          means) takes D2_j's counts thinned by exp(-rho_g Delta_g); a gene
          down takes H2_j's counts thinned by exp(-(1 - rho_g) |Delta_g|),
          so that its expected log level recovers the fraction rho_g of the
          held-out disease effect Delta_g (natural log).
  mosaic  gene g takes H2_j's counts with probability pi_g, else D2_j's.

Planted rule: rho_g = clip(rho0 + beta s_g, 0, 1) or
pi_g = expit(logit(rho0) + 4 beta s_g) (the same slope at the centre), with
s_g a standardised real gene property (genomic span, astrocyte specificity
or SFARI score; missing values 0). beta = 0 is the null. Every experiment
then goes through rescue_lik.table exactly as a real one.

    python build_planted.py <tag> <kind> <feature> <beta> <rho0> <m> <reps> [workers]
        -> data/processed/v10_lik/planted/<tag>/<dataset>_<split>.npz, meta.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                    # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from config import DATA_PROC, TABDIR                          # noqa: E402

N_SPLITS = 8
OUT = DATA_PROC / "v10_lik" / "planted"


def _logx(C):
    """log2 of median-of-ratios normalised counts (as run_corpus.prepare)."""
    C = C.astype(float)
    ok = (C > 0).all(1)
    if ok.sum() > 500:
        lg = np.log(C[ok])
        sf = np.exp(np.median(lg - lg.mean(1, keepdims=True), axis=0))
    else:
        sf = C.sum(0) / C.sum(0).mean()
    sf = sf / np.exp(np.mean(np.log(sf)))
    return np.log2(C / sf + 1.0)


def treated(C_H2, C_D2, truth, kind, rng):
    """The treated arm from the held-out halves (genes x m)."""
    m = C_H2.shape[1]
    T = np.zeros_like(C_H2)
    for j in range(m):
        h, d = C_H2[:, j].astype(np.int64), C_D2[:, j].astype(np.int64)
        lh, ld = h.sum(), d.sum()
        depth = min(lh, ld)
        h = rng.binomial(h, depth / lh) if lh > depth else h
        d = rng.binomial(d, depth / ld) if ld > depth else d
        if kind == "mosaic":
            T[:, j] = np.where(rng.random(len(h)) < truth, h, d)
        else:
            T[:, j] = np.where(truth["up"], rng.binomial(d, truth["p_up"]),
                               rng.binomial(h, truth["p_down"]))
    return T


def one(job):
    from rescue_lik import map_genes, table
    from run_corpus import seed_of
    from sham2 import split_units
    gse, tag, kind, feature, beta, rho0, m, rep = job
    z = np.load(DATA_PROC / "ndd_corpus" / f"{gse}.npz", allow_pickle=False)
    C = z["counts"].astype(np.int64)
    arm = z["arm"].astype(str)
    lib = C.sum(0)
    keep = ((C / lib * 1e6) >= 1).sum(1) >= min((arm == "H").sum(),
                                                 (arm == "D").sum())
    C = C[keep]
    genes = z["genes"].astype(str)[keep]
    rows = map_genes(genes, "human")
    f = pd.read_csv(TABDIR / "v10_gene_features_human.csv.gz", index_col=0,
                    usecols=["ensembl", feature])[feature].to_numpy(float)
    s = np.where(rows >= 0, f[np.maximum(rows, 0)], np.nan)
    s = (s - np.nanmean(s)) / np.nanstd(s)
    s = np.nan_to_num(s, nan=0.0)
    st = pd.DataFrame({"arm": arm, "donor": np.arange(len(arm))},
                      index=[f"s{i}" for i in range(len(arm))])
    rng = np.random.default_rng(seed_of(gse) + 1000 * rep + 7)
    out = []
    for k in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            break
        H1, H2, D1, D2 = ([int(c[1:]) for c in part] for part in sp)
        if len(H1) < m:
            break
        H1, H2, D1, D2 = H1[:m], H2[:m], D1[:m], D2[:m]
        cpm = C / C.sum(0) * 1e6
        mh, md = cpm[:, H2].mean(1) + 1e-3, cpm[:, D2].mean(1) + 1e-3
        delta = np.log(md / mh)
        if kind == "mosaic":
            lo = np.log(rho0 / (1 - rho0))
            truth = 1 / (1 + np.exp(-(lo + 4 * beta * s)))
            rho_true = truth.copy()
        else:
            rho_true = np.clip(rho0 + beta * s, 0.0, 1.0)
            truth = dict(up=delta > 0,
                         p_up=np.exp(-rho_true * np.maximum(delta, 0)),
                         p_down=np.exp(-(1 - rho_true) *
                                       np.maximum(-delta, 0)))
        T = treated(C[:, H2], C[:, D2], truth, kind, rng)
        X = _logx(np.column_stack([C[:, H1], C[:, D1], T]))
        H, D, Tl = X[:, :m], X[:, m:2 * m], X[:, 2 * m:]
        tab = table(H, D, Tl, seed=k)
        d = OUT / tag
        np.savez_compressed(d / f"{gse}_{rep}_{k}.npz", genes=genes,
                            feat_row=rows, rho_true=rho_true,
                            **{q: v for q, v in tab.items()
                               if isinstance(v, np.ndarray)})
        out.append(dict(key=f"{gse}_{rep}_{k}", series=gse, rep=rep, split=k,
                        m=m, kind=kind, feature=feature, beta=beta, rho0_planted=rho0,
                        **{q: v for q, v in tab.items()
                           if not isinstance(v, np.ndarray)}))
    return out


if __name__ == "__main__":
    tag, kind, feature = sys.argv[1], sys.argv[2], sys.argv[3]
    beta, rho0, m, reps = (float(sys.argv[4]), float(sys.argv[5]),
                           int(sys.argv[6]), int(sys.argv[7]))
    workers = int(sys.argv[8]) if len(sys.argv) > 8 else 8
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    corpus = pd.read_csv(TABDIR / "v3_ndd_corpus.csv")
    ok = corpus[np.minimum(corpus["n_H"], corpus["n_D"]) >= 2 * m]["gse"]
    jobs = [(g, tag, kind, feature, beta, rho0, m, r)
            for r in range(reps) for g in ok]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for out in ex.map(one, jobs):
            rows.extend(out)
    pd.DataFrame(rows).to_csv(OUT / tag / "meta.csv", index=False)
    print(f"{tag}: {len(rows)} experiments from {len(ok)} datasets")
