"""Two learning diagnostics for the gene-level classifiers (run_ml_calls.py).

1. Transfer across biology. Boosted trees trained only on the replication
   datasets (other conditions) score the neurodevelopmental datasets; the
   same model trained within neurodevelopmental datasets, leaving the scored
   one out, is the comparison. If rescue calls were limited by something
   specific to neurodevelopmental biology, training on it should help.
2. Learning curve. Models trained on 5 to 120 datasets score the same
   held-out datasets. If the limit is the information in each experiment
   (the Bayes limit, theory.py) and not the amount of training data, the
   curve is flat from few datasets on.

Rows are rebuilt with run_ml_calls.build (same features, same seeds).

    python run_ml_transfer.py  ->  results/tables/ml_transfer.csv
                                   results/tables/ml_learning_curve.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA_PROC, RANDOM_SEED, TABDIR
from run_ml_calls import FEATURES, MAX_TRAIN, auc, build, models

SIZES = (5, 10, 20, 40, 80, 120)
N_REPEAT = 5


def per_dataset_auc(te, score):
    rows = []
    for (g, s), sub in te.groupby(["gse", "split"]):
        a, b = sub[sub["label"] == 1], sub[sub["label"] == 0]
        rows.append(dict(gse=g, split=s, auc=auc(a[score], b[score]),
                         rho=auc(a["rho"], b["rho"])))
    return pd.DataFrame(rows).groupby("gse")[["auc", "rho"]].mean()


def fit_score(tr, te, seed=RANDOM_SEED):
    if len(tr) > MAX_TRAIN:
        tr = tr.sample(MAX_TRAIN, random_state=seed)
    mdl = models(seed)["boosted trees"]
    mdl.fit(tr[FEATURES], tr["label"])
    te = te.copy()
    te["score"] = mdl.predict_proba(te[FEATURES])[:, 1]
    return per_dataset_auc(te, "score")


if __name__ == "__main__":
    from analyse_v3 import load_sets
    _, _nd, _gn, _both = load_sets()
    keep = set(_both["gse"])
    paths = [("ndd", p) for p in sorted((DATA_PROC / "ndd_corpus")
                                        .glob("*.npz")) if p.stem in keep]
    paths += [("general", p) for p in sorted((DATA_PROC / "corpus")
                                             .glob("*.npz")) if p.stem in keep]
    X = build(paths)
    # a dataset is neurodevelopmental if it is one of the curated 26, not
    # because of the folder it was built from: a few datasets of other
    # conditions sit in both folders and would otherwise be built twice
    nd_ids = set(_nd["gse"])
    X["set"] = np.where(X["gse"].isin(nd_ids), "ndd", "general")
    X = X.drop_duplicates(["gse", "split", "label", "gene"])
    ndd = X[X["set"] == "ndd"]
    gen = X[X["set"] == "general"]
    print(f"{X['gse'].nunique()} datasets: {ndd['gse'].nunique()} NDD, "
          f"{gen['gse'].nunique()} other", flush=True)

    # 1. transfer: trained on other conditions only, or within NDD (LODO)
    out = fit_score(gen, ndd).rename(columns={"auc": "trained_other"})
    lodo = []
    for g in sorted(ndd["gse"].unique()):
        r = fit_score(ndd[ndd["gse"] != g], ndd[ndd["gse"] == g])
        lodo.append(r.rename(columns={"auc": "trained_ndd"}))
    out = out.join(pd.concat(lodo)[["trained_ndd"]])
    out.reset_index().to_csv(TABDIR / "ml_transfer.csv", index=False)
    print("\nNDD datasets, median AUC:")
    print(out.median().round(3).to_string())
    print("trained on other conditions minus within NDD: median "
          f"{(out['trained_other'] - out['trained_ndd']).median():+.3f}")

    # 2. learning curve: fixed held-out datasets, training sets of growing
    # size drawn from the rest
    rng = np.random.default_rng(RANDOM_SEED)
    gses = np.array(sorted(X["gse"].unique()))
    rows = []
    for rep in range(N_REPEAT):
        held = rng.choice(gses, 30, replace=False)
        pool = np.setdiff1d(gses, held)
        te = X[X["gse"].isin(held)]
        for n in SIZES:
            tr_g = rng.choice(pool, min(n, len(pool)), replace=False)
            r = fit_score(X[X["gse"].isin(tr_g)], te, seed=RANDOM_SEED + rep)
            rows.append(dict(repeat=rep, n_train=n,
                             auc_median=float(r["auc"].median()),
                             rho_median=float(r["rho"].median()),
                             gain_median=float((r["auc"] - r["rho"])
                                               .median())))
            print(f"  repeat {rep}, {n} training datasets: AUC "
                  f"{r['auc'].median():.3f} (rescue fraction "
                  f"{r['rho'].median():.3f})", flush=True)
    lc = pd.DataFrame(rows)
    lc.to_csv(TABDIR / "ml_learning_curve.csv", index=False)
    print(lc.groupby("n_train")[["auc_median", "rho_median", "gain_median"]]
          .median().round(3).to_string())
    print(f"written -> {TABDIR / 'ml_transfer.csv'}, ml_learning_curve.csv")
