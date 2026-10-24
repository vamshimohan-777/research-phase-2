"""Follow-up analyses of the primary gene model (analysis plan v10, sections
3.5 and 5.2), from the rows, models and SHAP values that run_gene_model.py
saved for a tag.

  features      feature-level tests inside every group declared predictive
                (q_BH < 0.05): each feature permuted within experiments and
                refitted (B refits), its importance under the test settings
                against that null, BH within the group; a claim also needs
                the same sign of the value-SHAP Spearman correlation in at
                least two thirds of folds
  pd            partial dependence, in rescue-fraction units, of the features
                of predictive groups and of the pre-specified long-gene
                feature (log_span), with a bootstrap over series (B refits of
                Mfull with the modal fold hyperparameters)
  strata        generalisation across NDDs: Mn and Mfull refitted separately
                in autism-associated and other-NDD experiments; feature-
                stratum interaction from the pooled out-of-fold SHAP values,
                stratum labels permuted across series
  interactions  pre-specified interactions (G1 x treatment class, G6 x
                treatment class, G1 x treatment class within MECP2 models),
                from the pooled out-of-fold SHAP values, labels permuted
                across series (exploratory)
  topotecan     negative control (section 5.2): Mn and Mfull fitted on every
                primary experiment, applied to the topotecan experiment (drug
                target absent); G1-G6 permuted within its genes at prediction

    python run_gene_model_followup.py <command> <tag> <tables dir> <meta csv> [B] [workers]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json                                                   # noqa: E402
import sys                                                    # noqa: E402
import time                                                   # noqa: E402
from collections import Counter                               # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

import gene_model as gm                                       # noqa: E402
import run_gene_model as rgm                                  # noqa: E402
from build_gene_features import GROUPS                        # noqa: E402
from config import TABDIR                                     # noqa: E402
from ebayes import bh_fdr                                     # noqa: E402

SEED = rgm.SEED + 300
N_LABEL_PERM = 2000


def load(tag):
    path = rgm.CACHE / f"v10_rows_{tag}.npz"
    rgm._init(str(path))
    rows = rgm._ROWS
    summ = pd.read_csv(TABDIR / f"v10_gene_model_{tag}_summary.csv").iloc[0]
    params = json.loads(summ["params"])
    sv = np.load(rgm.CACHE / f"v10_shap_{tag}.npy")
    idx = np.load(rgm.CACHE / f"v10_shap_idx_{tag}.npy")
    rho = np.load(rgm.CACHE / f"v10_rho_hat_{tag}.npy")
    return path, rows, params, sv, idx, rho


def modal(params):
    c = Counter((p["num_leaves"], p["min_data_in_leaf"]) for p in params)
    nl, md = c.most_common(1)[0][0]
    return dict(num_leaves=nl, min_data_in_leaf=md)


def predictive_groups(tag):
    g = pd.read_csv(TABDIR / f"v10_gene_model_{tag}_groups.csv")
    return list(g.loc[g["q_bh"] < 0.05, "group"])


# ------------------------------------------------------------- features
def features(tag, B, workers):
    path, rows, params, _, _, _ = load(tag)
    groups = predictive_groups(tag)
    feat = pd.read_csv(TABDIR / f"v10_gene_model_{tag}_features.csv")
    feat = feat.set_index("feature")
    if not groups:
        print("no group declared predictive: no feature-level tests")
        pd.DataFrame().to_csv(TABDIR / f"v10_gene_model_{tag}_feature_tests.csv")
        return
    bio, _, allc = rgm.columns(rows)
    k = len(params)
    jobs, which = [], []
    for g in groups:
        for j in rows.groups[g]:
            name = rows.feature_names[j]
            for b in range(B):
                jobs.append((k, params, [j], allc,
                             SEED + 100000 + 1000 * j + b, True, True))
                which.append((g, name))
    res = rgm.run_pool(path, jobs, workers, time.time(), "feature refits")
    out = []
    for g in groups:
        for j in rows.groups[g]:
            name = rows.feature_names[j]
            null = np.array([r["importance"][f"f:{name}"]
                             for r, w in zip(res, which) if w == (g, name)])
            obs = float(feat.loc[name, "mean_abs_shap_test"])
            out.append(dict(group=g, feature=name, importance=obs,
                            null_mean=float(null.mean()),
                            p=(1 + (null >= obs).sum()) / (len(null) + 1),
                            spearman=float(feat.loc[name,
                                                    "spearman_value_shap"]),
                            share_folds_main_sign=float(
                                feat.loc[name, "share_folds_main_sign"])))
    out = pd.DataFrame(out)
    out["q_bh_within_group"] = np.nan
    for g, s in out.groupby("group"):
        out.loc[s.index, "q_bh_within_group"] = bh_fdr(s["p"].to_numpy())
    out["claim"] = ((out["q_bh_within_group"] < 0.05) &
                    (out["share_folds_main_sign"] >= 2 / 3))
    out.to_csv(TABDIR / f"v10_gene_model_{tag}_feature_tests.csv", index=False)
    print(out.round(4).to_string(index=False))


# ------------------------------------------------------------------- pd
def _fit_one(rows, idx, p, seed):
    """One Mfull fit on the rows idx, a third of its series stopping it."""
    rng = np.random.default_rng(seed)
    ser = np.unique(rows.series[idx])
    stop = set(rng.choice(ser, max(1, len(ser) // 3), replace=False))
    is_stop = np.array([s in stop for s in rows.series[idx]])
    _, _, allc = rgm.columns(rows)
    return gm.fit(rows.take(idx[~is_stop]), rows.take(idx[is_stop]), p,
                  seed=seed, columns=allc)


def _pd_curve(bst, rows, j, grid, eval_idx):
    X = rows.X[eval_idx][:, bst._cols].copy()
    c = bst._cols.index(j)
    out = []
    for v in grid:
        X[:, c] = v
        out.append(float(bst.predict(X, num_iteration=bst.best_iteration)
                         .mean()))
    return np.array(out)


def _boot_job(args):
    seed, p, feats, grids, eval_idx = args
    rows = rgm._ROWS
    rng = np.random.default_rng(seed)
    ser = np.unique(rows.series)
    pick = rng.choice(ser, len(ser), replace=True)
    by = {s: np.where(rows.series == s)[0] for s in ser}
    idx = np.concatenate([by[s] for s in pick])
    # a third of the drawn series stops the boosting, with every copy of a
    # series on the same side
    uniq = np.unique(pick)
    stop = set(rng.choice(uniq, max(1, len(uniq) // 3), replace=False))
    is_stop = np.array([s in stop for s in rows.series[idx]])
    _, _, allc = rgm.columns(rows)
    bst = gm.fit(rows.take(idx[~is_stop]), rows.take(idx[is_stop]),
                 dict(p, threads=2), seed=seed, columns=allc)
    return {f: _pd_curve(bst, rows, j, grids[f], eval_idx)
            for f, j in feats.items()}


def pdp(tag, B, workers):
    from concurrent.futures import ProcessPoolExecutor
    path, rows, params, _, _, rho = load(tag)
    groups = predictive_groups(tag)
    feats = {rows.feature_names[j]: j for g in groups for j in rows.groups[g]}
    feats.setdefault("log_span", rows.feature_names.index("log_span"))
    rng = np.random.default_rng(SEED + 7)
    aff = np.where(rows.affected)[0]
    eval_idx = np.sort(rng.choice(aff, min(20000, len(aff)), replace=False))
    grids = {}
    for f, j in feats.items():
        v = rows.X[aff, j]
        v = v[np.isfinite(v)]
        grids[f] = np.unique(np.quantile(v, np.linspace(0.05, 0.95, 19)))
    # point estimate: one fit on every row with the modal hyperparameters
    p = modal(params)
    bst = _fit_one(rows, np.arange(len(rows.rho0)),
                   dict(p, threads=rgm.MAIN_THREADS), SEED)
    point = {f: _pd_curve(bst, rows, j, grids[f], eval_idx)
             for f, j in feats.items()}
    jobs = [(SEED + 20000 + b, p, feats, grids, eval_idx) for b in range(B)]
    boots = []
    with ProcessPoolExecutor(max_workers=workers, initializer=rgm._init,
                             initargs=(str(path),)) as ex:
        for i, r in enumerate(ex.map(_boot_job, jobs)):
            boots.append(r)
            if (i + 1) % 20 == 0:
                print(f"  bootstrap {i + 1}/{B}", flush=True)
    out = []
    for f in feats:
        Bm = np.vstack([b[f] for b in boots])
        rng_pd = Bm.max(1) - Bm.min(1)
        for i, v in enumerate(grids[f]):
            out.append(dict(feature=f, value=float(v), pd=point[f][i],
                            lo=float(np.quantile(Bm[:, i], 0.025)),
                            hi=float(np.quantile(Bm[:, i], 0.975)),
                            range_point=float(point[f].max() - point[f].min()),
                            range_lo=float(np.quantile(rng_pd, 0.025)),
                            range_hi=float(np.quantile(rng_pd, 0.975))))
    out = pd.DataFrame(out)
    out.to_csv(TABDIR / f"v10_gene_model_{tag}_pd.csv", index=False)
    print(out.groupby("feature")[["range_point", "range_lo", "range_hi"]]
          .first().round(4).to_string())


# ----------------------------------------------- SHAP-based label tests
def _directions(sv, X, idx, labels, cols):
    """Spearman correlation of value and SHAP per label, per feature."""
    out = {}
    for lab in np.unique(labels):
        s = labels == lab
        out[lab] = np.array([pd.Series(X[idx[s], j]).corr(
            pd.Series(sv[s, j]), method="spearman") for j in cols])
    return out


def _label_test(sv, rows, idx, labels, pairs, cols, seed):
    """Differences in direction between label pairs, against the same
    differences with labels permuted across series."""
    series = rows.series[idx]
    ser = pd.unique(series)
    lab_of = pd.Series(labels).groupby(series).first()
    obs = _directions(sv, rows.X, idx, labels, cols)
    rng = np.random.default_rng(seed)
    null = {pr: [] for pr in pairs}
    for _ in range(N_LABEL_PERM):
        perm = pd.Series(rng.permutation(lab_of.loc[ser].to_numpy()),
                         index=ser)
        lp = perm.loc[series].to_numpy()
        d = _directions(sv, rows.X, idx, lp, cols)
        for a, b in pairs:
            if a in d and b in d:
                null[(a, b)].append(d[a] - d[b])
    out = []
    for a, b in pairs:
        if a not in obs or b not in obs:
            continue
        nd = np.abs(np.vstack(null[(a, b)]))
        diff = obs[a] - obs[b]
        for i, j in enumerate(cols):
            out.append(dict(feature=rows.feature_names[j], label_a=a,
                            label_b=b, direction_a=obs[a][i],
                            direction_b=obs[b][i], difference=diff[i],
                            p=float((1 + (nd[:, i] >= abs(diff[i])).sum()) /
                                    (len(nd) + 1))))
    return pd.DataFrame(out)


def _meta_labels(rows, meta_csv, column):
    meta = pd.read_csv(meta_csv).set_index("key")
    return meta[column].reindex(rows.experiment).to_numpy().astype(str)


def strata(tag, tab_dir, meta_csv, workers):
    path, rows, params, sv, idx, _ = load(tag)
    lab = _meta_labels(rows, meta_csv, "disease_group")[idx]
    bio, _, _ = rgm.columns(rows)
    test = _label_test(sv, rows, idx, lab,
                       [("autism_associated", "other_ndd")], bio, SEED + 11)
    # separate refits in each stratum (modal hyperparameters)
    p = modal(params)
    meta = rgm.load_meta(meta_csv)
    fits = []
    for s in ("autism_associated", "other_ndd"):
        m = meta[meta["disease_group"] == s]
        if m["series"].nunique() < 3:
            continue
        r = rgm.assemble(tab_dir, m)
        k = min(10, len(np.unique(r.series)))
        cv_n, cv_f = rgm.fit_pair(r, k, p)
        imp = rgm.test_importance(cv_f["models"], r, SEED)
        i2, s2 = gm.shap_values(cv_f["models"], r, background_n=1000)
        dirs = [pd.Series(r.X[i2, j]).corr(pd.Series(s2[:, j]),
                                           method="spearman") for j in bio]
        fits.append(dict(stratum=s, experiments=len(m),
                         series=int(m["series"].nunique()),
                         delta=cv_f["gain"] - cv_n["gain"],
                         **{f"imp_{g}": imp[g] for g in GROUPS},
                         **{f"dir_{r.feature_names[j]}": d
                            for j, d in zip(bio, dirs)}))
    pd.DataFrame(fits).to_csv(TABDIR / f"v10_gene_model_{tag}_strata.csv",
                              index=False)
    test.to_csv(TABDIR / f"v10_gene_model_{tag}_strata_interaction.csv",
                index=False)
    print(pd.DataFrame(fits).T.to_string())
    print(test.round(4).to_string(index=False))


def interactions(tag, meta_csv):
    _, rows, _, sv, idx, _ = load(tag)
    cls = _meta_labels(rows, meta_csv, "treatment_class")[idx]
    dis = _meta_labels(rows, meta_csv, "disorder")[idx]
    g1, g6 = rows.groups["G1_architecture"], rows.groups["G6_cell_type"]
    pairs = [("causal", "pharmacological"), ("causal", "other"),
             ("pharmacological", "other")]
    a = _label_test(sv, rows, idx, cls, pairs, g1 + g6, SEED + 21)
    a["scope"] = "all experiments"
    mecp2 = np.array(["MECP2" in d.upper() or "RETT" in d.upper()
                      for d in dis])
    out = [a]
    if mecp2.sum() > 0 and len(np.unique(cls[mecp2])) > 1:
        b = _label_test(sv[mecp2], rows, idx[mecp2], cls[mecp2],
                        [("causal", "pharmacological"), ("causal", "other")],
                        g1, SEED + 22)
        b["scope"] = "MECP2 models"
        out.append(b)
    out = pd.concat(out, ignore_index=True)
    out.to_csv(TABDIR / f"v10_gene_model_{tag}_interactions.csv", index=False)
    print(out.round(4).to_string(index=False))


# ------------------------------------------------------------ topotecan
def topotecan(tag, tab_dir, meta_csv, B):
    _, rows, params, _, _, _ = load(tag)
    p = dict(modal(params), threads=rgm.MAIN_THREADS)
    meta = pd.read_csv(meta_csv)
    top = rgm.assemble(tab_dir, meta[meta["key"] == "top1_topotecan"])
    bio, nuis, allc = rgm.columns(rows)
    rng = np.random.default_rng(SEED + 31)
    ser = np.unique(rows.series)
    stop = set(rng.choice(ser, max(1, len(ser) // 3), replace=False))
    is_stop = np.array([s in stop for s in rows.series])
    fit_r, stop_r = rows.take(np.where(~is_stop)[0]), rows.take(
        np.where(is_stop)[0])
    m_n = gm.fit(fit_r, stop_r, p, seed=SEED, columns=nuis)
    m_f = gm.fit(fit_r, stop_r, p, seed=SEED, columns=allc)
    delta = (gm.gain(top, gm.predict(m_f, top)) -
             gm.gain(top, gm.predict(m_n, top)))
    null = []
    for _ in range(B):
        t = gm.permute_within(top, bio, rng)
        null.append(gm.gain(t, gm.predict(m_f, t)) -
                    gm.gain(t, gm.predict(m_n, t)))
    null = np.array(null)
    imp = rgm.test_importance([(m_f, np.arange(len(top.rho0)))], top, SEED)
    out = dict(experiment="top1_topotecan", rows=len(top.rho0),
               affected=int(top.affected.sum()), delta=delta,
               null_q95=float(np.quantile(null, 0.95)),
               p=float((1 + (null >= delta).sum()) / (B + 1)),
               **{f"imp_{g}": imp[g] for g in GROUPS})
    pd.DataFrame([out]).to_csv(TABDIR / f"v10_gene_model_{tag}_topotecan.csv",
                               index=False)
    print(pd.Series(out).to_string())


if __name__ == "__main__":
    cmd, tag, tab_dir, meta_csv = sys.argv[1:5]
    B = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 7
    if cmd == "features":
        features(tag, B, workers)
    elif cmd == "pd":
        pdp(tag, B, workers)
    elif cmd == "strata":
        strata(tag, tab_dir, meta_csv, workers)
    elif cmd == "interactions":
        interactions(tag, meta_csv)
    elif cmd == "topotecan":
        topotecan(tag, tab_dir, meta_csv, B)
