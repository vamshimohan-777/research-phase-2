"""Sensitivity analyses of H1 (analysis plan v10, section 3.5), each with the
primary pipeline (nested grouped cross-validation, joint permutation of
G1-G6 within experiments) on a variant of the data:

  two_state       gene rescued with probability expit(eta0_e + f): the
                  likelihood (1 - p) L(0) + p L(1) from the same tables
  answered        experiments passing the power rule as well
  series_balanced every series given the same total weight, in fitting and
                  in the held-out gain
  mouse_only      mouse experiments only
  unconfounded    experiments flagged as confounded removed
  no_largest      the series with the most training rows removed
  composition     (amendment 1, N4c) each in vivo experiment's cell-
                  composition shifts, disease and treatment, six classes
                  (run_composition.py), added to G8 in Mn and Mfull; H1
                  with B refits and G6 against its own per-group null
                  (B refits)

    python run_gene_model_sens.py <tables dir> <meta csv> <variant|all> [B] [workers]
        -> results/tables/v10_gene_model_sensitivity.csv (one row per variant)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                    # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

import run_gene_model as rgm                                  # noqa: E402
from config import TABDIR                                     # noqa: E402

VARIANTS = ("two_state", "answered", "series_balanced", "mouse_only",
            "unconfounded", "no_largest")
COMP = [f"comp_{k}_{c}" for k in ("dis", "trt")
        for c in ("spec_exc", "spec_inh", "spec_astro", "spec_oligo",
                  "spec_micro", "spec_vasc")]
OUT = TABDIR / "v10_gene_model_sensitivity.csv"


def variant_rows(name, tab_dir, meta):
    if name == "composition":
        E = pd.read_csv(TABDIR / "v10_composition_experiments.csv")
        meta = meta.merge(E[["key"] + COMP], on="key", how="left")
        meta[COMP] = meta[COMP].fillna(0.0)
        return rgm.assemble(tab_dir, meta, extra_num=COMP)
    if name == "two_state":
        return rgm.assemble(tab_dir, meta, kind="two")
    if name == "series_balanced":
        return rgm.assemble(tab_dir, meta, balance=True)
    if name == "answered":
        meta = meta[meta["power_ok"].astype(bool)]
    elif name == "mouse_only":
        meta = meta[meta["species"] == "mouse"]
    elif name == "unconfounded":
        meta = meta[~meta["confounded"].astype(bool)]
    elif name == "no_largest":
        rows = rgm.assemble(tab_dir, meta)
        s = pd.Series(rows.series).value_counts()
        meta = meta[meta["series"].astype(str) != s.index[0]]
        print(f"largest series removed: {s.index[0]} ({s.iloc[0]} rows)",
              flush=True)
    return rgm.assemble(tab_dir, meta)


def g6_test(rows, cv_f, B, workers):
    """G6 importance against its own per-group null (that group permuted
    within experiments, refitted), with the composition features in G8."""
    import time
    _, _, allc = rgm.columns(rows)
    imp = rgm.test_importance(cv_f["models"], rows, rgm.SEED)
    path = rgm.save_cache(rows, "sens_composition_g6")
    k = len(cv_f["params"])
    jobs = [(k, cv_f["params"], rows.groups["G6_cell_type"], allc,
             rgm.SEED + 8000 + b, True) for b in range(B)]
    res = rgm.run_pool(path, jobs, workers, time.time(), "G6 refits")
    path.unlink(missing_ok=True)
    null = np.array([r["importance"]["G6_cell_type"] for r in res])
    obs = imp["G6_cell_type"]
    return dict(g6_importance=obs, g6_null_mean=float(null.mean()),
                g6_p=float((1 + (null >= obs).sum()) / (B + 1)))


def main():
    tab_dir, meta_csv, which = sys.argv[1], sys.argv[2], sys.argv[3]
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 7
    meta = rgm.load_meta(meta_csv)
    # every variant uses the primary model's most frequently chosen
    # hyperparameters, not a nested search of its own (deviation 17)
    import json
    from collections import Counter
    prim = pd.read_csv(TABDIR / "v10_gene_model_primary_summary.csv").iloc[0]
    c = Counter((p["num_leaves"], p["min_data_in_leaf"])
                for p in json.loads(prim["params"]))
    nl, md = c.most_common(1)[0][0]
    params = dict(num_leaves=int(nl), min_data_in_leaf=int(md))
    print(f"hyperparameters from the primary model: {params}", flush=True)
    names = VARIANTS if which == "all" else which.split(",")
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    for name in names:
        rows = variant_rows(name, tab_dir, meta)
        summ, cv_n, cv_f = rgm.h1(rows, f"sens_{name}", B, workers,
                                  params=params)
        summ["variant"] = name
        if name == "composition":
            summ.update(g6_test(rows, cv_f, B, workers))
        done = pd.concat([done[done.get("variant", pd.Series(dtype=str))
                               != name] if len(done) else done,
                          pd.DataFrame([summ])], ignore_index=True)
        done.to_csv(OUT, index=False)
        print(pd.Series(summ).to_string(), flush=True)


if __name__ == "__main__":
    main()
