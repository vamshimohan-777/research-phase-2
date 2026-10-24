"""The gene biology of rescue: which gene properties predict how much of a
gene's disease effect a treatment reverses (analysis plan v10, section 3.5;
H1 and H2).

  1. rows: genes of every NDD treatment experiment passing the fit rule
     (build_lik_tables.py), with gene properties G1-G6 (species' feature
     table), the experiment's own G7 features and experiment features G8;
  2. nested grouped cross-validation over series (outer K = min(10, series),
     inner 3) for the nuisance model Mn (G7 + G8) and the full model Mfull
     (G1-G8); held-out log-likelihood gain over each experiment's offset on
     disease-affected genes;
  3. H1: Delta = gain(Mfull) - gain(Mn) against B refits with G1-G6
     permuted jointly across genes within experiments (fold hyperparameters
     fixed at those chosen on the real data);
  4. SHAP (interventional TreeSHAP of the out-of-fold models) and group
     importances; H2: each group against B2 refits with that group
     permuted within experiments, Benjamini-Hochberg across G1-G6.

    python run_gene_model.py <tables dir> <meta csv> <out tag> [B] [B2] [workers]
        -> results/tables/v10_gene_model_<tag>_*.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json                                                   # noqa: E402
import sys                                                    # noqa: E402
import time                                                   # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402
from pathlib import Path                                      # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

import gene_model as gm                                       # noqa: E402
from build_gene_features import GROUPS                        # noqa: E402
from config import RANDOM_SEED, TABDIR                        # noqa: E402

INFO_MIN = 0.5          # rows: log-likelihood varies by >= 0.5 (deviation 12)
MAIN_THREADS = 14      # LightGBM threads of the real fits (workers use 2)
SEED = RANDOM_SEED + 50
G7 = ["expr", "log_sd", "abs_delta", "direction"]
G8_CAT = {"treatment_class": ["causal", "pharmacological", "other"],
          "tissue_class": ["cortex", "hippocampus", "cerebellum",
                           "other_brain", "neural_cells"],
          "species": ["mouse", "human"],
          "disease_group": ["autism_associated", "other_ndd"]}
G8_NUM = ["in_vitro", "band"]
CACHE = TABDIR.parent / "cache"


def _two_state_offset(logL, iters=200):
    """Each experiment's two-state offset: logit of the share of genes
    rescued that maximises its likelihood (EM)."""
    p = 0.5
    for _ in range(iters):
        _, r, _ = gm.two_state(logL, np.full(len(logL), np.log(p / (1 - p))))
        new = float(np.clip(r.mean(), 1e-4, 1 - 1e-4))
        if abs(new - p) < 1e-7:
            break
        p = new
    return float(np.log(p / (1 - p)))


def assemble(tab_dir, meta, kind="graded", balance=False, extra_num=()):
    """Rows of the model from the experiments in meta (one npz each).
    kind "two" gives the two-state rows; balance gives every series the same
    total weight; extra_num are further numeric experiment columns of meta,
    added to G8 (the composition sensitivity analysis)."""
    feats = {sp: pd.read_csv(TABDIR / f"v10_gene_features_{sp}.csv.gz",
                             index_col=0, low_memory=False)
             for sp in ("human", "mouse")}
    gcols = sum(GROUPS.values(), [])
    coding_of = {sp: (f["gene_type"] == "protein_coding").to_numpy()
                 for sp, f in feats.items()}
    values = {sp: f[gcols].to_numpy(float) for sp, f in feats.items()}
    blocks = []
    for _, e in meta.iterrows():
        z = np.load(Path(tab_dir) / f"{e['key']}.npz", allow_pickle=False)
        sp = e.get("species", "human")
        sp = sp if sp in feats else "human"
        # protein-coding genes of the feature table only (deviation 11):
        # G2-G6 are undefined for most other genes, whose missing values
        # would stand in for gene class
        fr_all = z["feat_row"]
        coding = (fr_all >= 0) & (coding_of[sp][np.maximum(fr_all, 0)])
        keep = (z["info"] >= INFO_MIN) & coding
        n = int(keep.sum())
        if n == 0:
            continue
        F = values[sp]
        fr = z["feat_row"][keep]
        G = np.where((fr >= 0)[:, None], F[np.maximum(fr, 0)], np.nan)
        own = np.column_stack([z[c][keep] for c in G7])
        exp_cols = []
        for c, levels in G8_CAT.items():
            for lv in levels:
                exp_cols.append(np.full(n, float(str(e.get(c, "")) == lv)))
        for c in list(G8_NUM) + list(extra_num):
            exp_cols.append(np.full(n, float(e.get(c, np.nan))))
        X = np.column_stack([G, own] + exp_cols)
        L = z["logL"][keep].astype(np.float32)
        L -= L.max(axis=1, keepdims=True)
        off = (_two_state_offset(L) if kind == "two" else float(e["rho0"]))
        blocks.append(dict(logL=L, rho0=np.full(n, off), X=X,
                           series=np.full(n, str(e["series"]), dtype=object),
                           experiment=np.full(n, str(e["key"]), dtype=object),
                           affected=z["p_aff"][keep] >= 0.5))
    names = gcols + G7 + [f"{c}={lv}" for c, lv_ in G8_CAT.items()
                          for lv in lv_] + G8_NUM + list(extra_num)
    groups = {g: [names.index(c) for c in cols] for g, cols in GROUPS.items()}
    groups["G7_nuisance"] = [names.index(c) for c in G7]
    groups["G8_experiment"] = [i for i, c in enumerate(names)
                               if "=" in c or c in G8_NUM or
                               c in extra_num]
    cat = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    w = None
    if balance:
        s = pd.Series(cat["series"])
        w = (len(s) / s.nunique() / s.map(s.value_counts())).to_numpy()
    return gm.Rows(cat["logL"], cat["rho0"], cat["X"], cat["series"],
                   cat["experiment"], cat["affected"], names, groups,
                   kind=kind, w=w)


def columns(rows):
    """Column sets: biological (G1-G6), nuisance (G7 + G8), all."""
    bio = sorted(sum((rows.groups[g] for g in GROUPS), []))
    nuis = sorted(rows.groups["G7_nuisance"] + rows.groups["G8_experiment"])
    return bio, nuis, sorted(bio + nuis)


def save_cache(rows, tag):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"v10_rows_{tag}.npz"
    np.savez(path, logL=rows.logL, rho0=rows.rho0, X=rows.X,
             series=rows.series.astype(str),
             experiment=rows.experiment.astype(str), affected=rows.affected,
             names=np.array(rows.feature_names), groups=json.dumps(rows.groups),
             kind=rows.kind, w=rows.w)
    return path


# --------------------------------------------------------- worker processes
_ROWS = None


def _init(path):
    global _ROWS
    z = np.load(path, allow_pickle=True)
    _ROWS = gm.Rows(z["logL"], z["rho0"], z["X"], z["series"],
                    z["experiment"], z["affected"], list(z["names"]),
                    json.loads(str(z["groups"])),
                    kind=str(z["kind"]) if "kind" in z else "graded",
                    w=z["w"] if "w" in z else None)


SHAP_TEST_ROWS = 5000   # held-out affected rows scored in every group test
SHAP_TEST_BG = 200      # background rows of those tests (real and null alike)


def test_rows(models, rows):
    """The fixed subset of held-out affected rows scored in every test: the
    same rows (chosen by seed, not by the data) for the real model and every
    permutation refit."""
    rng = np.random.default_rng(SEED + 99)
    keep = np.zeros(len(rows.rho0), bool)
    aff = np.where(rows.affected)[0]
    keep[rng.choice(aff, min(SHAP_TEST_ROWS, len(aff)), replace=False)] = True
    return [(bst, te[keep[te]]) for bst, te in models]


def test_importance(models, rows, seed, features=False):
    """Group importances (and, with features, each feature's mean |SHAP|)
    under the fixed settings shared by the real model and every refit."""
    idx, sv = gm.shap_values(test_rows(models, rows), rows,
                             background_n=SHAP_TEST_BG, seed=seed)
    out = gm.group_importance(sv, rows, rows.groups)
    if features:
        out.update({f"f:{n}": float(np.abs(sv[:, j]).mean())
                    for j, n in enumerate(rows.feature_names)})
    return out


def _perm_job(args):
    k, params, columns_permuted, cols_used, seed, want_shap = args[:6]
    want_features = args[6] if len(args) > 6 else False
    rng = np.random.default_rng(seed)
    rows = gm.permute_within(_ROWS, columns_permuted, rng)
    cv = gm.cross_validate(rows, k, SEED, params=params, columns=cols_used,
                           threads=2, return_models=want_shap)
    out = dict(gain=cv["gain"])
    if want_shap:
        out["importance"] = test_importance(cv["models"], rows, seed,
                                            features=want_features)
    return out


def run_pool(path, jobs, workers, t0, label="permutations"):
    res = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(str(path),)) as ex:
        for j, r in enumerate(ex.map(_perm_job, jobs)):
            res.append(r)
            if (j + 1) % 20 == 0:
                print(f"  {label} {j + 1}/{len(jobs)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return res


def fit_pair(rows, k, params=None):
    """Mn and Mfull by grouped cross-validation (nested unless params)."""
    bio, nuis, allc = columns(rows)
    cv_n = gm.cross_validate(rows, k, SEED, params=params, columns=nuis,
                             threads=MAIN_THREADS)
    cv_f = gm.cross_validate(rows, k, SEED, params=params, columns=allc,
                             threads=MAIN_THREADS, return_models=True)
    return cv_n, cv_f


def h1(rows, tag, B, workers, params=None, t0=None):
    """The H1 test alone (sensitivity analyses): Delta and its null."""
    t0 = t0 or time.time()
    k = min(10, len(np.unique(rows.series)))
    cv_n, cv_f = fit_pair(rows, k, params)
    delta = cv_f["gain"] - cv_n["gain"]
    print(f"[{tag}] gain Mn {cv_n['gain']:.1f}, Mfull {cv_f['gain']:.1f}, "
          f"Delta {delta:.1f} ({time.time() - t0:.0f}s)", flush=True)
    bio, _, allc = columns(rows)
    path = save_cache(rows, tag)
    jobs = [(k, cv_f["params"], bio, allc, SEED + 1000 + b, False)
            for b in range(B)]
    res = run_pool(path, jobs, workers, t0)
    path.unlink(missing_ok=True)
    null = np.array([r["gain"] - cv_n["gain"] for r in res])
    return dict(tag=tag, experiments=int(len(np.unique(rows.experiment))),
                series=int(len(np.unique(rows.series))),
                rows=int(len(rows.rho0)), affected=int(rows.affected.sum()),
                K=k, gain_n=cv_n["gain"], gain_full=cv_f["gain"], delta=delta,
                null_q95=float(np.quantile(null, 0.95)),
                p_h1=float((1 + (null >= delta).sum()) / (B + 1)), B=B,
                seconds=round(time.time() - t0)), cv_n, cv_f


def load_meta(meta_csv):
    meta = pd.read_csv(meta_csv)
    if "fit_ok" in meta:
        from treatment_classes import EXCLUDED_FROM_MODEL
        meta = meta[meta["fit_ok"] & ~meta["key"].isin(EXCLUDED_FROM_MODEL)]
    return meta


def main():
    tab_dir, meta_csv, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    B = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    B2 = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 7
    meta = load_meta(meta_csv)
    t0 = time.time()
    rows = assemble(tab_dir, meta)
    n_series = len(np.unique(rows.series))
    k = min(10, n_series)
    print(f"{len(meta)} experiments, {n_series} series, {len(rows.rho0)} "
          f"training rows, {int(rows.affected.sum())} affected; K = {k}",
          flush=True)
    path = save_cache(rows, tag)
    bio, nuis, allc = columns(rows)
    cv_n, cv_f = fit_pair(rows, k)
    delta = cv_f["gain"] - cv_n["gain"]
    print(f"gain Mn {cv_n['gain']:.1f}, Mfull {cv_f['gain']:.1f}, Delta "
          f"{delta:.1f} ({time.time() - t0:.0f}s)", flush=True)
    # reported SHAP: interventional, 1,000 background genes, every held-out
    # affected gene (plan 3.5); group tests use test_importance on both sides
    idx, sv = gm.shap_values(cv_f["models"], rows, background_n=1000)
    imp_report = gm.group_importance(sv, rows, rows.groups)
    imp = test_importance(cv_f["models"], rows, SEED, features=True)
    print(f"SHAP done ({time.time() - t0:.0f}s)", flush=True)
    # per-experiment held-out gains
    per = []
    for e in np.unique(rows.experiment):
        m = (rows.experiment == e) & rows.affected
        per.append(dict(experiment=e, n_affected=int(m.sum()),
                        gain_n=gm.gain(rows, cv_n["rho_hat"], m),
                        gain_full=gm.gain(rows, cv_f["rho_hat"], m)))
    pd.DataFrame(per).to_csv(TABDIR / f"v10_gene_model_{tag}_per_experiment.csv",
                             index=False)
    # feature table: mean |SHAP|, and the sign of the Spearman correlation of
    # value and SHAP fold by fold (the feature-level claim needs the same
    # sign in at least two thirds of folds)
    fold_of = cv_f["folds"][idx]
    frows = []
    for j, name in enumerate(rows.feature_names):
        signs = []
        for f in np.unique(fold_of):
            s = fold_of == f
            r = pd.Series(rows.X[idx[s], j]).corr(pd.Series(sv[s, j]),
                                                  method="spearman")
            if np.isfinite(r):
                signs.append(np.sign(r))
        signs = np.array(signs)
        main_sign = np.sign(signs.sum()) if len(signs) else 0.0
        frows.append(dict(
            feature=name, mean_abs_shap=float(np.abs(sv[:, j]).mean()),
            mean_abs_shap_test=imp.get(f"f:{name}", np.nan),
            spearman_value_shap=pd.Series(rows.X[idx, j]).corr(
                pd.Series(sv[:, j]), method="spearman"),
            folds_with_sign=int(len(signs)),
            share_folds_main_sign=(float((signs == main_sign).mean())
                                   if len(signs) else np.nan)))
    feat = pd.DataFrame(frows)
    feat.to_csv(TABDIR / f"v10_gene_model_{tag}_features.csv", index=False)
    CACHE.mkdir(exist_ok=True)
    np.save(CACHE / f"v10_shap_{tag}.npy", sv)
    np.save(CACHE / f"v10_shap_idx_{tag}.npy", idx)
    np.save(CACHE / f"v10_rho_hat_{tag}.npy",
            np.vstack([cv_n["rho_hat"], cv_f["rho_hat"], cv_f["folds"]]))
    # H1: joint permutation of G1-G6; H2: one group at a time
    jobs = [(k, cv_f["params"], bio, allc, SEED + 1000 + b, False)
            for b in range(B)]
    jobs += [(k, cv_f["params"], rows.groups[g], allc,
              SEED + 5000 + 1000 * i + b, True)
             for i, g in enumerate(GROUPS) for b in range(B2)]
    res = run_pool(path, jobs, workers, t0)
    null_delta = np.array([r["gain"] - cv_n["gain"] for r in res[:B]])
    p_h1 = (1 + (null_delta >= delta).sum()) / (B + 1)
    grp = []
    for i, g in enumerate(GROUPS):
        rr = res[B + i * B2: B + (i + 1) * B2]
        null_imp = np.array([r["importance"][g] for r in rr])
        grp.append(dict(group=g, importance=imp[g],
                        importance_reported=imp_report[g],
                        null_mean=float(null_imp.mean()),
                        null_q95=float(np.quantile(null_imp, 0.95)),
                        p=(1 + (null_imp >= imp[g]).sum()) / (B2 + 1)))
    grp = pd.DataFrame(grp)
    from ebayes import bh_fdr
    grp["q_bh"] = bh_fdr(grp["p"].to_numpy())
    grp.to_csv(TABDIR / f"v10_gene_model_{tag}_groups.csv", index=False)
    pd.DataFrame(dict(null_delta=null_delta)).to_csv(
        TABDIR / f"v10_gene_model_{tag}_null.csv", index=False)
    summ = dict(tag=tag, experiments=int(len(meta)), series=int(n_series),
                rows=int(len(rows.rho0)), affected=int(rows.affected.sum()),
                K=k, gain_n=cv_n["gain"], gain_full=cv_f["gain"], delta=delta,
                null_q95=float(np.quantile(null_delta, 0.95)),
                p_h1=float(p_h1), B=B, B2=B2,
                params=json.dumps(cv_f["params"]),
                importance_nuisance=imp["G7_nuisance"],
                importance_experiment=imp["G8_experiment"],
                seconds=round(time.time() - t0))
    pd.DataFrame([summ]).to_csv(TABDIR / f"v10_gene_model_{tag}_summary.csv",
                                index=False)
    print(json.dumps(summ, indent=1))
    print(grp.to_string(index=False))


if __name__ == "__main__":
    main()
