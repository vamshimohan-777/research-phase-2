"""Validation of the gene-level model on planted structure (analysis plan v10,
section 5.1).

For each planted setting (build_planted.py: kind, feature, beta, rho0, m and
replicate), the model of run_gene_model.py is fitted to the labelled
experiments exactly as to real ones (series = dataset), and scored on:

  detection   Delta = gain(Mfull) - gain(Mn) above the 95th percentile of B
              refits with G1-G6 permuted within experiments
  ranking     whether the planted feature's group has the largest SHAP group
              importance among G1-G6, and each group's importance relative to
              its value in the permuted refits
  recovery    correlation and slope of the fitted deviation f on the planted
              deviation rho_true - rho0 over disease-affected genes (slope 1:
              the effect size is recovered without bias)

A subset of splits (e.g. "0,1") makes a smaller corpus from the same build:
the replicates of a matched-size design. Once the fit rule is frozen
(v10_fit_rule.json), planted experiments it would abstain on are left out,
as real ones are.

    python run_planted_model.py <tag> [B] [workers] [splits] [B2]

With B2 > 0, every group is also tested against its own null (that group
alone permuted within experiments, B2 refits), as the real H2 test does.
        -> results/tables/v10_planted_<tag>[_s<splits>].csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json                                                   # noqa: E402
import sys                                                    # noqa: E402
import time                                                   # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

import run_gene_model as rgm                                  # noqa: E402
from build_gene_features import GROUPS                        # noqa: E402
from config import DATA_PROC, TABDIR                          # noqa: E402
from run_gene_model import SEED, assemble, test_importance    # noqa: E402

PLANTED = DATA_PROC / "v10_lik" / "planted"
GROUP_OF = {"log_span": "G1_architecture", "spec_astro": "G6_cell_type",
            "sfari_score": "G3_autism_genetics"}
PARAMS = dict(num_leaves=15, min_data_in_leaf=200)
K_MAX = 5


def main():
    tag = sys.argv[1]
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 7
    splits = sys.argv[4] if len(sys.argv) > 4 else "all"
    B2 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    t0 = time.time()
    meta = pd.read_csv(PLANTED / tag / "meta.csv")
    if splits != "all":
        meta = meta[meta["split"].isin([int(v) for v in splits.split(",")])]
    # the fit rule, as for real experiments: planted experiments whose
    # treated group shows extra variance (unbalanced splits of replicate
    # libraries) are not used
    rule = TABDIR / "v10_fit_rule.json"
    n_built = len(meta)
    if rule.exists():
        tau_star = float(json.loads(rule.read_text())["threshold"])
        meta = meta[meta["tau"] <= tau_star]
    meta = meta.copy()
    meta["species"] = "human"
    meta["in_vitro"] = 0.0
    meta["band"] = np.nan
    rows = assemble(PLANTED / tag, meta)
    truth = []
    for key in meta["key"]:
        z = np.load(PLANTED / tag / f"{key}.npz")
        truth.append(z["rho_true"][z["info"] >= rgm.INFO_MIN])
    truth = np.concatenate(truth)
    rho0_planted = float(meta["rho0_planted"].iloc[0])
    k = min(K_MAX, len(np.unique(rows.series)))
    bio, nuis, allc = rgm.columns(rows)
    cv_n, cv_f = rgm.fit_pair(rows, k, PARAMS)
    print(f"[{tag} {splits}] {len(rows.rho0)} rows; Mn {cv_n['gain']:.1f}, "
          f"Mfull {cv_f['gain']:.1f} ({time.time() - t0:.0f}s)", flush=True)
    imp = test_importance(cv_f["models"], rows, SEED)
    run_tag = f"planted_{tag}" + ("" if splits == "all" else
                                  f"_s{splits.replace(',', '-')}")
    path = rgm.save_cache(rows, run_tag)
    jobs = [(k, PARAMS, bio, allc, SEED + 7000 + b, True) for b in range(B)]
    # the per-group nulls of the real H2 test: one group permuted at a time
    jobs += [(k, PARAMS, rows.groups[g], allc, SEED + 9000 + 1000 * i + b,
              True) for i, g in enumerate(GROUPS) for b in range(B2)]
    res_all = rgm.run_pool(path, jobs, workers, t0)
    res, res_g = res_all[:B], res_all[B:]
    path.unlink(missing_ok=True)
    null_delta = np.array([r["gain"] - cv_n["gain"] for r in res])
    delta = cv_f["gain"] - cv_n["gain"]
    m = rows.affected
    fit_dev = cv_f["rho_hat"][m] - rows.rho0[m]
    planted_dev = truth[m] - rho0_planted
    if np.std(planted_dev) > 0:
        r = float(np.corrcoef(fit_dev, planted_dev)[0, 1])
        slope = float(np.polyfit(planted_dev, fit_dev, 1)[0])
    else:
        r = slope = np.nan
    bio_groups = list(GROUPS)
    top = max(bio_groups, key=lambda g: imp[g])
    first = meta.iloc[0]
    out = dict(tag=tag, splits=splits, kind=first["kind"],
               feature=first["feature"], beta=first["beta"],
               rho0_planted=rho0_planted, m=first["m"],
               experiments=len(meta), experiments_built=n_built,
               fit_rule=rule.exists(),
               series=int(len(np.unique(rows.series))),
               rows=len(rows.rho0), affected=int(m.sum()), K=k,
               offset_bias=float(meta["rho0"].mean() - rho0_planted),
               offset_sd=float(meta["rho0"].std()),
               gain_n=cv_n["gain"], gain_full=cv_f["gain"], delta=delta,
               null_q95=float(np.quantile(null_delta, 0.95)),
               p_h1=float((1 + (null_delta >= delta).sum()) / (B + 1)), B=B,
               recovery_r=r, recovery_slope=slope, top_group=top,
               planted_group=GROUP_OF.get(first["feature"], ""),
               seconds=round(time.time() - t0))
    out["B2"] = B2
    for i, g in enumerate(bio_groups):
        null_g = np.array([res_b["importance"][g] for res_b in res])
        out[f"imp_{g}"] = imp[g]
        out[f"p_{g}"] = float((1 + (null_g >= imp[g]).sum()) / (B + 1))
        if B2:
            own = np.array([r["importance"][g]
                            for r in res_g[i * B2:(i + 1) * B2]])
            out[f"p2_{g}"] = float((1 + (own >= imp[g]).sum()) / (B2 + 1))
    pd.DataFrame([out]).to_csv(TABDIR / f"v10_{run_tag}.csv", index=False)
    print(pd.Series(out).to_string())


if __name__ == "__main__":
    main()
