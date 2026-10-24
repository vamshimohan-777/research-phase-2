"""GC and length robustness of the gene-model result (amendment 2; post hoc).

  tables  R1 and R2a: for every treatment experiment, the technical GC and
          length drift of the treated group (treated minus disease, genes
          not affected by disease, regressed on standardised GC content and
          log transcript length); then each sample's smooth GC and length
          trend relative to the gene means (additive bin means, 25 quantile
          bins, two passes) is removed, and the likelihood table rebuilt
          from the corrected data
          -> data/processed/v10_lik/real_gccorr/<key>.npz
             results/tables/v10_lik_experiments_gccorr.csv
  model   R2b: H1 on the corrected tables (the primary model's experiments,
          its most frequent hyperparameters, B refits), and G1 and G6 each
          against its own per-group null (B refits)
          -> results/tables/v10_gccorr_model.csv
  drift   R4: across experiments, the Spearman correlation of each GC (and
          length) rescue gradient with the experiment's technical drift,
          permutation P
          -> results/tables/v10_gccorr_drift.csv

    python run_gc_robustness.py tables|model|drift [workers] [B]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json                                                   # noqa: E402
import sys                                                    # noqa: E402
import time                                                   # noqa: E402
from collections import Counter                               # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
from scipy import stats                                       # noqa: E402

from config import DATA_PROC, RANDOM_SEED, TABDIR             # noqa: E402

REAL = DATA_PROC / "v10_lik" / "real"
OUT = DATA_PROC / "v10_lik" / "real_gccorr"
N_BINS = 25
SEED = RANDOM_SEED + 121


def _bin_means(v, cov_bins, n):
    s = np.bincount(cov_bins, weights=v, minlength=n)
    c = np.bincount(cov_bins, minlength=n)
    return np.where(c > 0, s / np.maximum(c, 1), 0.0)


def correct(X, gc, loglen, passes=2):
    """Each sample's additive GC and length trend, relative to the gene
    means, removed (genes without both properties are left as they are)."""
    ok = np.isfinite(gc) & np.isfinite(loglen)
    if ok.sum() < 500:
        return X
    bins = []
    for v in (gc[ok], loglen[ok]):
        edges = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)))
        bins.append(np.clip(np.searchsorted(edges, v, side="right") - 1, 0,
                            len(edges) - 2))
    R = (X - X.mean(axis=1, keepdims=True))[ok]
    Xc = X.copy()
    for s in range(X.shape[1]):
        f = [np.zeros(ok.sum()), np.zeros(ok.sum())]
        for _ in range(passes):
            for j in (0, 1):
                part = R[:, s] - f[1 - j]
                n = bins[j].max() + 1
                f[j] = _bin_means(part, bins[j], n)[bins[j]]
        Xc[ok, s] = X[ok, s] - (f[0] + f[1])
    return Xc


def drift(H, D, T, unaffected, gc, loglen):
    """Treated-minus-disease difference on unaffected genes regressed on
    standardised GC and log length: slopes and SEs."""
    ok = unaffected & np.isfinite(gc) & np.isfinite(loglen)
    y = (T.mean(1) - D.mean(1))[ok]
    z = np.column_stack([np.ones(ok.sum()),
                         (gc[ok] - gc[ok].mean()) / gc[ok].std(),
                         (loglen[ok] - loglen[ok].mean()) / loglen[ok].std()])
    beta, res, *_ = np.linalg.lstsq(z, y, rcond=None)
    sigma2 = float(((y - z @ beta) ** 2).sum() / max(1, len(y) - 3))
    cov = sigma2 * np.linalg.inv(z.T @ z)
    return dict(drift_gc=float(beta[1]), drift_gc_se=float(np.sqrt(cov[1, 1])),
                drift_len=float(beta[2]),
                drift_len_se=float(np.sqrt(cov[2, 2])), drift_genes=int(ok.sum()))


def one(key):
    from ndd_datasets import STUDIES, build, build_frame
    from ndd_v10_datasets import V10_LOADERS, V10_STUDIES
    from rescue_lik import map_genes, table
    reg = {s.key: s for s in STUDIES + V10_STUDIES}
    s = reg[key]
    if key in V10_LOADERS:
        df, arm = V10_LOADERS[key]()
        lx, st = build_frame(df, arm, s.normalised, name=key)
    else:
        lx, st = build(s)
    sp = s.species if s.species in ("human", "mouse") else "mouse"
    F = pd.read_csv(TABDIR / f"v10_gene_features_{sp}.csv.gz", index_col=0,
                    usecols=["ensembl", "gc", "log_tx_len"])
    rows = map_genes(lx.index, sp)
    gc = np.where(rows >= 0, F["gc"].to_numpy(float)[np.maximum(rows, 0)],
                  np.nan)
    ln = np.where(rows >= 0,
                  F["log_tx_len"].to_numpy(float)[np.maximum(rows, 0)], np.nan)
    X = lx.to_numpy(float)
    a = st["arm"].to_numpy()
    z0 = np.load(REAL / f"{key}.npz", allow_pickle=False)
    unaff = z0["p_aff"] < 0.2
    dr = drift(X[:, a == "H"], X[:, a == "D"], X[:, a == "T"], unaff, gc, ln)
    Xc = correct(X, gc, ln)
    tab = table(Xc[:, a == "H"], Xc[:, a == "D"], Xc[:, a == "T"],
                with_band=True, seed=17)
    np.savez_compressed(OUT / f"{key}.npz", genes=np.asarray(lx.index, str),
                        feat_row=rows,
                        **{k: v for k, v in tab.items()
                           if isinstance(v, np.ndarray)})
    return dict(key=key, **dr,
                **{f"{k}_gccorr": v for k, v in tab.items()
                   if not isinstance(v, np.ndarray)})


def tables(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(TABDIR / "v10_lik_experiments.csv")
    keys = list(meta["key"])
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(one, keys))
    r = pd.DataFrame(res)
    out = meta.merge(r, on="key", how="left")
    # the corrected run reads its own tables: their offsets are the ones
    # the model starts from
    out["rho0"] = out["rho0_gccorr"]
    out.to_csv(TABDIR / "v10_lik_experiments_gccorr.csv", index=False)
    print(r[["key", "drift_gc", "drift_gc_se", "drift_len",
             "drift_len_se"]].round(4).to_string(index=False))


def model(workers, B):
    import gene_model as gm
    import run_gene_model as rgm
    meta = rgm.load_meta(TABDIR / "v10_lik_experiments_gccorr.csv")
    prim = pd.read_csv(TABDIR / "v10_gene_model_primary_summary.csv").iloc[0]
    c = Counter((p["num_leaves"], p["min_data_in_leaf"])
                for p in json.loads(prim["params"]))
    nl, md = c.most_common(1)[0][0]
    params = dict(num_leaves=int(nl), min_data_in_leaf=int(md))
    rows = rgm.assemble(OUT, meta)
    summ, cv_n, cv_f = rgm.h1(rows, "gccorr", B, workers, params=params)
    imp = rgm.test_importance(cv_f["models"], rows, rgm.SEED)
    _, _, allc = rgm.columns(rows)
    path = rgm.save_cache(rows, "gccorr_groups")
    k = len(cv_f["params"])
    out = dict(summ)
    for i, g in enumerate(("G1_architecture", "G6_cell_type")):
        jobs = [(k, cv_f["params"], rows.groups[g], allc,
                 SEED + 1000 * i + b, True) for b in range(B)]
        res = rgm.run_pool(path, jobs, workers, time.time(), f"{g} refits")
        null = np.array([r["importance"][g] for r in res])
        out[f"imp_{g}"] = imp[g]
        out[f"null_mean_{g}"] = float(null.mean())
        out[f"p_{g}"] = float((1 + (null >= imp[g]).sum()) / (B + 1))
    path.unlink(missing_ok=True)
    pd.DataFrame([out]).to_csv(TABDIR / "v10_gccorr_model.csv", index=False)
    print(pd.Series(out).to_string())


def drift_corr():
    m = pd.read_csv(TABDIR / "v10_lik_experiments_gccorr.csv").set_index("key")
    g = pd.read_csv(TABDIR / "v10_gradients_experiments.csv")
    g = g[g["ok"]]
    rng = np.random.default_rng(SEED + 7)
    rows = []
    for feat, col in (("gc", "drift_gc"), ("log_tx_len", "drift_len")):
        b = g[g["feature"] == feat].set_index("key")["b"]
        j = pd.concat([b, m[col]], axis=1, keys=["b", "drift"]).dropna()
        if len(j) < 5:
            continue
        r = stats.spearmanr(j["b"], j["drift"])[0]
        null = [stats.spearmanr(rng.permutation(j["b"].to_numpy()),
                                j["drift"])[0] for _ in range(10000)]
        rows.append(dict(feature=feat, experiments=len(j), spearman=float(r),
                         p=float((1 + (np.abs(null) >= abs(r)).sum()) /
                                 (1 + len(null)))))
    out = pd.DataFrame(rows)
    out.to_csv(TABDIR / "v10_gccorr_drift.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    if cmd == "tables":
        tables(workers)
    elif cmd == "model":
        model(workers, B)
    elif cmd == "drift":
        drift_corr()
