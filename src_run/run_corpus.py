"""Symmetric real-data nulls and predicted separation, over the whole corpus.

For every series built by build_corpus.py:
  * normalise, estimate residual SD with empirical-Bayes shrinkage;
  * full-design summary: disease genes at FDR < 0.05, and the deconvolved
    distribution G of true standardised effects (NPMLE);
  * EMPIRICAL separation: symmetric nulls scored by the ratio and by
    non-ratio statistics, over all genes and over gated genes;
  * PREDICTED separation at the same design, from G alone.

The two are computed independently: the prediction never sees the null
experiment, so their agreement across series is an out-of-sample test of the
diagnostic. The same nulls also give the share of disease genes that the
published call rules report as rescued when the treated arm is in truth
healthy tissue or untreated disease tissue, observed and predicted.

Run with:  python run_corpus.py [n_workers] [general|ndd]
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, TABDIR

SETS = {"general": (DATA_PROC / "corpus", DATA_PROC / "corpus_deconv",
                    "corpus_results.csv"),
        "ndd": (DATA_PROC / "ndd_corpus", DATA_PROC / "ndd_corpus_deconv",
                "ndd_corpus_results.csv")}
CORPUS, DECONV, _ = SETS["general"]
for _c, _d, _ in SETS.values():
    _d.mkdir(parents=True, exist_ok=True)


def seed_of(gse):
    """Deterministic per-series seed (str hash is salted per process)."""
    return int(gse[3:]) % 2**31


def call_rate_nulls(lx, st, n_splits, seed):
    """Observed call rates in the symmetric nulls, both truths.

    The residual variance comes from the reference arms H1 and D1 only, is
    moderated across genes, and is shared by both designs, as in sham2.
    """
    from calls import calls, rates
    from ebayes import fit_prior
    from sham2 import split_units
    rng = np.random.default_rng(seed)
    acc = []
    for _ in range(n_splits):
        sp = split_units(st, rng)
        if sp is None:
            return None
        H1, H2, D1, D2 = sp
        m = len(H1)
        A = {k: lx[c].to_numpy(float) for k, c in
             (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
        ss = sum(((A[k] - A[k].mean(1, keepdims=True)) ** 2).sum(1)
                 for k in ("H1", "D1"))
        df = 2 * (m - 1)
        s2 = ss / df
        d0, s02 = fit_prior(s2, df)
        if np.isfinite(d0):
            s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
        else:
            s2, dft = np.full_like(s2, s02), 1e6
        h, d = A["H1"].mean(1), A["D1"].mean(1)
        row = {}
        for name, key in (("c", "H2"), ("n", "D2")):
            g, r = calls(h, d, A[key].mean(1), s2, dft, m, m, m)
            for k, v in rates(g, r).items():
                row[k if k.startswith("n_") else f"{k}_{name}"] = v
        row["d0"] = d0
        acc.append(row)
    return pd.DataFrame(acc).mean(numeric_only=True).to_dict()


def prepare(path):
    z = np.load(path, allow_pickle=False)
    counts = z["counts"].astype(np.float64)
    arm = z["arm"].astype(str)
    nH, nD = int((arm == "H").sum()), int((arm == "D").sum())
    lib = counts.sum(axis=0)
    cpm = counts / lib * 1e6
    keep = (cpm >= 1).sum(axis=1) >= min(nH, nD)
    counts = counts[keep]
    ok = (counts > 0).all(axis=1)
    if ok.sum() > 500:
        lg = np.log(counts[ok])
        sf = np.exp(np.median(lg - lg.mean(axis=1, keepdims=True), axis=0))
    else:
        sf = lib / lib.mean()
    sf = sf / np.exp(np.mean(np.log(sf)))
    logx = np.log2(counts / sf + 1.0)
    cols = [f"s{i}" for i in range(logx.shape[1])]
    lx = pd.DataFrame(logx, columns=cols)
    st = pd.DataFrame({"arm": arm}, index=cols)
    st["donor"] = st.index
    return lx, st, nH, nD


def analyse(path, deconv_dir=None):
    from calls import simulate_rates
    from ebayes import bh_fdr, fit_prior
    from deconv import mixture_summary, npmle, predict_sham
    from sham2 import run_series
    deconv_dir = deconv_dir or DECONV

    gse = path.stem
    t0 = time.time()
    lx, st, nH, nD = prepare(path)
    if lx.shape[0] < 3000:
        return dict(gse=gse, status="skipped", reason="too few genes")

    X = lx.to_numpy()
    H = X[:, (st["arm"] == "H").to_numpy()]
    D = X[:, (st["arm"] == "D").to_numpy()]
    df = nH + nD - 2
    s2 = ((H - H.mean(1, keepdims=True)) ** 2).sum(1) + \
        ((D - D.mean(1, keepdims=True)) ** 2).sum(1)
    s2 = s2 / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2 = (d0 * s02 + df * s2) / (d0 + df)
        df_tot = df + d0
    else:
        s2, df_tot = np.full_like(s2, s02), np.inf
    sig = np.sqrt(s2)
    delta = D.mean(1) - H.mean(1)
    v = 1 / nH + 1 / nD
    tstat = delta / (sig * np.sqrt(v))
    p = 2 * (stats.t.sf(np.abs(tstat), df_tot) if np.isfinite(df_tot)
             else stats.norm.sf(np.abs(tstat)))
    n_de = int((bh_fdr(p) < 0.05).sum())

    x = delta / sig
    grid, w = npmle(x, v)
    np.savez_compressed(deconv_dir / f"{gse}.npz", grid=grid, w=w,
                        nH=nH, nD=nD, d0=d0)
    gsum = mixture_summary(grid, w)

    m = min(nH, nD) // 2
    emp = run_series(lx, st, n_splits=15, seed=seed_of(gse))
    if emp is None or emp.empty:
        return dict(gse=gse, status="skipped", reason="split too small")
    cr_emp = call_rate_nulls(lx, st, n_splits=15, seed=seed_of(gse) + 1)
    cr_pred = simulate_rates(grid, w, m, m, m, d0, n_genes=30000,
                             seed=seed_of(gse))
    e_all = emp[emp["gene_set"] == "all"].groupby("stat")["auc"].mean()
    # separation among FDR genes is reported only where most splits give at
    # least 30 of them: at two units per group a single atypical sample can
    # produce thousands of spurious FDR genes in one split
    gat = emp[emp["gene_set"] == "gated"]
    e_gat = (gat.groupby("stat")["auc"].mean()
             if gat["split"].nunique() > emp["split"].nunique() / 2
             else pd.Series(dtype=float))
    pr = predict_sham(grid, w, m, n_genes=16000, n_rep=2,
                      seed=seed_of(gse), d0=d0)

    row = dict(gse=gse, status="ok", n_H=nH, n_D=nD, m=m,
               n_genes=int(lx.shape[0]), n_DE=n_de,
               median_abs_x=float(np.median(np.abs(x))),
               **{f"G_{k}": v_ for k, v_ in gsum.items()},
               oracle=pr["oracle"], frac_gated_pred=pr["frac_gated"],
               seconds=round(time.time() - t0, 1))
    for s in ("ratio", "signed_tau", "z_tau", "nearest_arm", "eb_ratio"):
        row[f"emp_{s}"] = float(e_all.get(s, np.nan))
        row[f"emp_{s}_gated"] = float(e_gat.get(s, np.nan))
    for s in ("ratio", "signed_tau", "z_tau", "nearest_arm"):
        row[f"pred_{s}"] = pr[s]
    row["pred_ratio_gated"] = pr["ratio_gated"]
    row["pred_nearest_arm_gated"] = pr["nearest_arm_gated"]
    row["d0"] = d0
    row.update({f"emp_cr_{k}": v for k, v in (cr_emp or {}).items()})
    row.update({f"pred_cr_{k}": v for k, v in cr_pred.items()})
    return row


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    which = sys.argv[2] if len(sys.argv) > 2 else "general"
    src, dec, out_name = SETS[which]
    paths = sorted(src.glob("GSE*.npz"))
    print(f"{len(paths)} series in {which} corpus; {workers} workers",
          flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(analyse, p, dec): p for p in paths}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:
                rows.append(dict(gse=futs[f].stem, status="error",
                                 reason=f"{type(e).__name__}: {e}"))
            if k % 20 == 0:
                print(f"  {k}/{len(paths)} ({time.time()-t0:.0f}s)",
                      flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / out_name, index=False)
    ok = df[df["status"] == "ok"]
    print(f"\n{len(ok)} analysed, {len(df) - len(ok)} skipped/error "
          f"({time.time()-t0:.0f}s)")
    print(f"written -> {TABDIR / out_name}")
