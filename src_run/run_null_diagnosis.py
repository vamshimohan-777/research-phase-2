"""Why do two halves of one group differ? A diagnosis of the within-group null.

The DESeq2 check compared two halves of one group, where nothing should
differ, and found at least one gene at FDR < 0.05 in 23-27% of human and 42%
of mouse comparisons with the moderated t test (BH would allow about 5%).
Three explanations are distinguished here:

  test      the check took the variance from the reference halves H1 and D1
            rather than from the two halves compared, and used a prior
            variance that ignores the mean-variance trend of log counts;
  structure the halves differ for real reasons: sex, donor or line, batch;
  outliers  one sample with an extreme value in a gene.

Every human dataset (26 neurodevelopmental, 134 replication) is split many
times within each group. Each split is tested three ways (ref: as in the
check; two: moderated t on the two halves; trend: the same with the prior
variance trended on mean expression, as limma-trend), on random halves and
on halves balanced for sex inferred from expression. For each comparison the
number of FDR genes, the share at p < 0.05, the inflation factor, and what
the FDR genes are (sex-linked, low expression, single-sample outliers) are
recorded.

    python run_null_diagnosis.py [n_workers] [n_splits]
        -> results/tables/null_diagnosis.csv          one row per comparison
           results/tables/null_diagnosis_genes.csv.gz genes passing, by dataset
           results/tables/null_diagnosis_sex.csv      inferred sex per sample
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import DATA_PROC, TABDIR

N_SPLITS = 40


def load(path):
    """Counts, gene IDs, GSMs and arms after run_corpus.prepare's filter, with
    the same log values."""
    from run_corpus import prepare
    z = np.load(path, allow_pickle=False)
    counts = z["counts"].astype(np.float64)
    arm = z["arm"].astype(str)
    genes = z["genes"].astype(str)
    cols = z["cols"].astype(str)
    nH, nD = int((arm == "H").sum()), int((arm == "D").sum())
    lib = counts.sum(axis=0)
    keep = (counts / lib * 1e6 >= 1).sum(axis=1) >= min(nH, nD)
    lx, st, _, _ = prepare(path)
    assert lx.shape[0] == int(keep.sum())
    return counts, genes, cols, arm, keep, lx.to_numpy(float)


def metadata(gse, cols):
    from build_corpus import sample_table, series_matrix
    try:
        meta = sample_table(series_matrix(gse))
    except Exception:                                     # noqa: BLE001
        return pd.DataFrame(index=cols)
    if meta is None:
        return pd.DataFrame(index=cols)
    return meta.reindex(cols)


def describe_hits(X, idx_a, idx_b, q, genes_kept, amean_q):
    """What the FDR genes of one comparison are."""
    from nullcheck import SEX_GENES
    hit = np.where(q < 0.05)[0]
    if hit.size == 0:
        return dict(n_sex=0, n_low=0, n_outlier=0), []
    sub = X[hit][:, np.concatenate([idx_a, idx_b])]
    med = np.median(sub, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(sub - med), axis=1, keepdims=True)
    rz = np.abs(sub - med) / np.maximum(mad, 0.05)
    gid = genes_kept[hit]
    sexy = np.isin(gid, [str(k) for k in SEX_GENES])
    low = amean_q[hit] < 0.25
    outl = rz.max(axis=1) > 5
    return (dict(n_sex=int(sexy.sum()), n_low=int(low.sum()),
                 n_outlier=int((outl & ~sexy).sum())), list(gid))


def analyse(path, n_splits=N_SPLITS):
    from nullcheck import (grouping_factors, infer_sex,
                           inflation, two_group_t, balanced_halves)
    from ebayes import fit_prior
    from run_corpus import seed_of
    gse = path.stem
    counts, genes, cols, arm, keep, X = load(path)
    gk = genes[keep]
    amean = X.mean(axis=1)
    amean_q = pd.Series(amean).rank(pct=True).to_numpy()
    sex, ycpm, xcpm = infer_sex(counts, genes)
    meta = metadata(gse, cols)
    factors = grouping_factors(meta)
    sex_rows = pd.DataFrame(dict(gse=gse, gsm=cols, arm=arm, sex=sex,
                                 y_cpm=ycpm, xist_cpm=xcpm))
    rng = np.random.default_rng(seed_of(gse) + 11)
    rows, hits = [], []

    def record(kind, test, a_lab, k, ia, ib, p, A_sex, B_sex):
        from ebayes import bh_fdr
        q = bh_fdr(p)
        info, gid = describe_hits(X, ia, ib, q, gk, amean_q)
        nf = int((q < 0.05).sum())
        rows.append(dict(gse=gse, arm=a_lab, split=kind, test=test, k=k,
                         n_fdr=nf, any_fdr=nf > 0,
                         p05=float((p < 0.05).mean()), lam=inflation(p),
                         sex_imbalance=int(abs((A_sex == "M").sum() -
                                               (B_sex == "M").sum())),
                         **info))
        if test == "trend":
            hits.extend(dict(gse=gse, arm=a_lab, split=kind, gene=g)
                        for g in gid)

    for a_lab in ("H", "D"):
        idx = np.where(arm == a_lab)[0]
        k = len(idx) // 2
        if k < 2:
            continue
        for kind in ("random", "sex"):
            for s in range(n_splits):
                if kind == "random":
                    perm = rng.permutation(idx)
                    ia, ib = perm[:k], perm[k:2 * k]
                else:
                    hv = balanced_halves(sex[idx], rng, k)
                    if hv is None:
                        break
                    ia, ib = idx[hv[0]], idx[hv[1]]
                A, B = X[:, ia], X[:, ib]
                for test, trend in (("two", False), ("trend", True)):
                    p = two_group_t(A, B, trend=trend)
                    record(kind, test, a_lab, k, ia, ib, p, sex[ia], sex[ib])

    # the check as run in run_deseq2.py: halves of m = min(nH, nD) // 2, the
    # variance from the reference halves H1 and D1 only
    from scipy import stats
    iH, iD = np.where(arm == "H")[0], np.where(arm == "D")[0]
    m = min(len(iH), len(iD)) // 2
    if m >= 2:
        for s in range(n_splits):
            pH, pD = rng.permutation(iH), rng.permutation(iD)
            H1, H2, D1, D2 = pH[:m], pH[m:2 * m], pD[:m], pD[m:2 * m]
            A1, B1 = X[:, H1], X[:, D1]
            df = 2 * (m - 1)
            s2 = (((A1 - A1.mean(1, keepdims=True)) ** 2).sum(1) +
                  ((B1 - B1.mean(1, keepdims=True)) ** 2).sum(1)) / df
            d0, s02 = fit_prior(s2, df)
            if np.isfinite(d0):
                s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
            else:
                s2, dft = np.full_like(s2, s02), 1e6
            se = np.sqrt(s2 * 2 / m)
            for a_lab, r1, r2 in (("H", H1, H2), ("D", D1, D2)):
                p = 2 * stats.t.sf(np.abs(X[:, r2].mean(1) -
                                          X[:, r1].mean(1)) / se, dft)
                record("random", "ref", a_lab, m, r1, r2, p, sex[r1],
                       sex[r2])
    out = pd.DataFrame(rows)
    out["n_factors"] = len(factors)
    out["factors"] = ";".join(factors)
    return out, pd.DataFrame(hits), sex_rows


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    n_splits = int(sys.argv[2]) if len(sys.argv) > 2 else N_SPLITS
    from run_corpus import SETS
    jobs = []
    for which in ("ndd", "general"):
        src, _, res_name = SETS[which]
        res = pd.read_csv(TABDIR / res_name)
        for g in res.loc[res["status"] == "ok", "gse"]:
            jobs.append((src / f"{g}.npz", which))
    # a series in both sets is analysed once, as neurodevelopmental
    seen, uniq = set(), []
    for p, w in jobs:
        if p.stem not in seen:
            seen.add(p.stem)
            uniq.append((p, w))
    t0 = time.time()
    outs, hits, sexes = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(analyse, p, n_splits): (p, w) for p, w in uniq}
        for i, f in enumerate(as_completed(futs), 1):
            p, w = futs[f]
            try:
                o, h, s = f.result()
            except Exception as e:                        # noqa: BLE001
                print(f"  {p.stem}: {type(e).__name__}: {e}", flush=True)
                continue
            o["set"] = w
            outs.append(o)
            hits.append(h)
            sexes.append(s)
            if i % 10 == 0:
                print(f"  {i}/{len(uniq)} ({time.time() - t0:.0f}s)",
                      flush=True)
    df = pd.concat(outs, ignore_index=True)
    df.to_csv(TABDIR / "null_diagnosis.csv", index=False)
    # genes passing FDR < 0.05 (trended test), counted over the splits of
    # each dataset, group and kind of split
    hits = pd.concat(hits, ignore_index=True)
    (hits.groupby(["gse", "arm", "split", "gene"]).size()
         .rename("n_splits").reset_index()
         .to_csv(TABDIR / "null_diagnosis_genes.csv.gz", index=False))
    pd.concat(sexes, ignore_index=True).to_csv(
        TABDIR / "null_diagnosis_sex.csv", index=False)
    pd.set_option("display.width", 200)
    summ = (df.groupby(["set", "split", "test"])
              .agg(any_fdr=("any_fdr", "mean"), n_fdr=("n_fdr", "median"),
                   p05=("p05", "median"), lam=("lam", "median"))
              .round(3))
    print(summ.to_string())
    print(f"written -> {TABDIR / 'null_diagnosis.csv'} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
