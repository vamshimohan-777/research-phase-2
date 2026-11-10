"""Likelihood tables of every treatment experiment for the gene-level model
(analysis plan v10, section 3.5).

Must run after freeze_fit_rule.py: the fit rule is read from
results/tables/v10_fit_rule.json, and the script refuses to run without it.
For each experiment (version 9 and version 10 registries) it tabulates the
gene likelihoods (rescue_lik.table), predicts the band from the healthy and
disease groups, maps genes to the species' feature table, and records the
experiment features of treatment_classes.py and whether the power rule
(band >= 0.25) and the fit rule (tau <= frozen threshold) let it be
answered.

    python build_lik_tables.py [workers]
        -> data/processed/v10_lik/real/<key>.npz
           results/tables/v10_lik_experiments.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json                                                   # noqa: E402
import sys                                                    # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from config import DATA_PROC, TABDIR                          # noqa: E402

OUT = DATA_PROC / "v10_lik" / "real"
POWER_BAND = 0.25


def one(key):
    from ndd_datasets import STUDIES, build, build_frame
    from ndd_v10_datasets import V10_LOADERS, V10_STUDIES
    from rescue_lik import map_genes, table
    from treatment_classes import features
    reg = {s.key: s for s in STUDIES + V10_STUDIES}
    s = reg[key]
    if key in V10_LOADERS:
        df, arm = V10_LOADERS[key]()
        lx, st = build_frame(df, arm, s.normalised, name=key)
    else:
        lx, st = build(s)
    X = lx.to_numpy(float)
    a = st["arm"].to_numpy()
    H, D, T = X[:, a == "H"], X[:, a == "D"], X[:, a == "T"]
    tab = table(H, D, T, with_band=True, seed=17)
    rows = map_genes(lx.index, s.species if s.species in ("human", "mouse")
                     else "mouse")
    np.savez_compressed(OUT / f"{key}.npz", genes=np.asarray(lx.index, str),
                        feat_row=rows,
                        **{k: v for k, v in tab.items()
                           if isinstance(v, np.ndarray)})
    meta = dict(key=key, series=s.accession, disorder=s.disorder,
                intervention=s.intervention, **features(s),
                **{k: v for k, v in tab.items() if not isinstance(v, np.ndarray)},
                n_genes=int(len(lx.index)), mapped=float((rows >= 0).mean()))
    return meta


if __name__ == "__main__":
    rule = TABDIR / "v10_fit_rule.json"
    if not rule.exists():
        sys.exit("v10_fit_rule.json missing: run freeze_fit_rule.py first")
    tau_star = json.loads(rule.read_text())["threshold"]
    OUT.mkdir(parents=True, exist_ok=True)
    from ndd_datasets import STUDIES
    from ndd_v10_datasets import V10_STUDIES
    keys = [s.key for s in STUDIES + V10_STUDIES]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for meta in ex.map(one, keys):
            meta["power_ok"] = bool(meta["band"] >= POWER_BAND)
            meta["fit_ok"] = bool(meta["tau"] <= tau_star)
            rows.append(meta)
            print(f"  {meta['key']:<18} tau {meta['tau']:5.2f} band "
                  f"{meta['band']:.2f} rho0 {meta['rho0']:+.2f} mapped "
                  f"{meta['mapped']:.2f}", flush=True)
    out = pd.DataFrame(rows)
    out["tau_threshold"] = tau_star
    out.to_csv(TABDIR / "v10_lik_experiments.csv", index=False)
    print(f"written -> {TABDIR / 'v10_lik_experiments.csv'}")
