"""Can a trained model call rescue better than the published statistics?

The paper argues that what limits gene-level rescue calls is the information
in the design, not the statistic used, and supports this with four hand-made
statistics and an oracle that is given the true group means. The obvious
objection is that only simple statistics were tried.

The constructed experiments answer it directly, because they label every gene:
in the complete-rescue experiment every disease gene is rescued, in the
no-rescue experiment none is, and the two share reference groups. That gives a
supervised problem with millions of labelled genes across datasets. We train

    logistic regression          (a linear baseline)
    gradient-boosted trees       (HistGradientBoostingClassifier)
    a neural network             (MLPClassifier, two hidden layers)

on features an analyst really has --- the three group means, the moderated
variance, the standardised contrasts, expression level, group size and
summaries of the dataset's own signature --- and score them exactly as the
paper scores the rescue fraction: the area under the curve separating the
same gene's score under complete and under absent rescue, among the genes a
study would classify.

Models are evaluated by grouped ten-fold cross-validation over datasets, so a
dataset's own genes never train the model that scores it. The comparison is
against the rescue fraction and against each dataset's oracle at the same
design.

    python run_ml_calls.py [n_datasets]  ->  results/tables/ml_calls.csv
                                             results/tables/ml_calls_pred.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_PROC, RANDOM_SEED, TABDIR
from ebayes import bh_fdr, fit_prior
from run_corpus import prepare, seed_of
from sham2 import split_units

N_SPLIT = 2                 # constructed experiments per dataset
MAX_GENES = 2500            # genes kept per experiment, to bound memory
N_FOLDS = 10                # grouped folds over datasets
MAX_TRAIN = 300_000         # rows sampled to fit one fold

FEATURES = ["rho", "t_vs_d", "t_vs_h", "d_vs_h", "abs_d_vs_h",
            "log_s2", "expr", "m", "sig_median", "sig_frac1", "d0"]


def features_for(lx, st, rng):
    """One constructed pair: features and labels for every selected gene.

    Each gene appears twice, once with the treated group drawn from the
    held-out healthy half (label 1, rescued) and once from the held-out
    disease half (label 0). Features never use the label.
    """
    sp = split_units(st, rng)
    if sp is None:
        return None
    H1, H2, D1, D2 = sp
    m = len(H1)
    A = {k: lx[c].to_numpy(float) for k, c in
         (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
    df = 2 * (m - 1)
    s2 = sum(((A[k] - A[k].mean(1, keepdims=True)) ** 2).sum(1)
             for k in ("H1", "D1")) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    else:
        s2, dft, d0 = np.full_like(s2, s02), 1e6, 0.0
    h, d = A["H1"].mean(1), A["D1"].mean(1)
    se = np.sqrt(s2 * 2 / m)
    d_vs_h = (d - h) / se
    p_d = 2 * stats.t.sf(np.abs(d_vs_h), dft)
    sel = p_d < 0.05
    if sel.sum() < 50:
        return None
    idx = np.where(sel)[0]
    if len(idx) > MAX_GENES:
        idx = rng.choice(idx, MAX_GENES, replace=False)
    # dataset-level summaries of the signature, as the tool would compute
    sig = np.abs(d_vs_h) * np.sqrt(2 / m)          # standardised effect
    sig_median = float(np.median(sig))
    sig_frac1 = float((sig >= 1).mean())
    expr = lx.to_numpy(float)[:, :].mean(1)

    out = []
    for label, key in ((1, "H2"), (0, "D2")):
        t = A[key].mean(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = (d - t) / (d - h)
        f = pd.DataFrame({
            "rho": np.clip(rho[idx], -10, 10),
            "t_vs_d": ((d - t) / se)[idx] * np.sign(d_vs_h[idx]),
            "t_vs_h": ((t - h) / se)[idx] * np.sign(d_vs_h[idx]),
            "d_vs_h": d_vs_h[idx],
            "abs_d_vs_h": np.abs(d_vs_h[idx]),
            "log_s2": np.log(s2[idx]),
            "expr": expr[idx],
            "m": float(m), "sig_median": sig_median,
            "sig_frac1": sig_frac1, "d0": float(min(d0, 100.0)),
        })
        f["label"] = label
        f["gene"] = idx
        out.append(f)
    return pd.concat(out, ignore_index=True)


def build(paths, n_split=N_SPLIT):
    rows = []
    for which, p in paths:
        try:
            lx, st, nH, nD = prepare(p)
        except Exception as e:                       # noqa: BLE001
            print(f"{p.stem}: skipped ({e!r})", flush=True)
            continue
        if lx.shape[0] < 3000 or min(nH, nD) < 4:
            continue
        rng = np.random.default_rng(seed_of(p.stem) + 5)
        for s in range(n_split):
            f = features_for(lx, st, rng)
            if f is None:
                continue
            f["gse"] = p.stem
            f["set"] = which
            f["split"] = s
            rows.append(f)
        print(f"  {p.stem}: {sum(len(r) for r in rows[-n_split:])} rows",
              flush=True)
    return pd.concat(rows, ignore_index=True)


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    ok_p, ok_n = np.isfinite(pos), np.isfinite(neg)
    if ok_p.sum() < 30 or ok_n.sum() < 30:
        return np.nan
    return float(stats.mannwhitneyu(pos[ok_p], neg[ok_n]).statistic
                 / (ok_p.sum() * ok_n.sum()))


def models(seed=RANDOM_SEED):
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0, random_state=seed)),
        "boosted trees": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_depth=6,
            min_samples_leaf=50, l2_regularization=1.0, random_state=seed),
        "neural network": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                          max_iter=120, early_stopping=True,
                          n_iter_no_change=8, random_state=seed)),
    }


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    # the curated analysis set, not every series ever built, so that this
    # shares its denominator with the rest of the paper
    from analyse_v3 import load_sets
    _, _nd, _gn, _both = load_sets()
    keep = set(_both["gse"])
    paths = [("ndd", p) for p in sorted((DATA_PROC / "ndd_corpus")
                                        .glob("*.npz")) if p.stem in keep]
    paths += [("general", p) for p in sorted((DATA_PROC / "corpus")
                                             .glob("*.npz")) if p.stem in keep]
    if limit:
        paths = paths[:limit]
    print(f"building features from {len(paths)} datasets")
    X = build(paths)
    print(f"{len(X)} rows, {X['gse'].nunique()} datasets")

    # grouped cross-validation: a dataset's genes never train the model
    # that scores them
    from sklearn.model_selection import GroupKFold
    names = list(models())
    scored = []
    gkf = GroupKFold(n_splits=min(N_FOLDS, X["gse"].nunique()))
    for k, (itr, ite) in enumerate(gkf.split(X, X["label"], X["gse"]), 1):
        tr, te = X.iloc[itr], X.iloc[ite].copy()
        if len(tr) > MAX_TRAIN:
            tr = tr.sample(MAX_TRAIN, random_state=RANDOM_SEED)
        for name, mdl in models().items():
            mdl.fit(tr[FEATURES], tr["label"])
            te[name] = mdl.predict_proba(te[FEATURES])[:, 1]
        scored.append(te)
        print(f"  fold {k}: {te['gse'].nunique()} datasets, "
              f"{len(tr)} training rows", flush=True)
    S = pd.concat(scored, ignore_index=True)

    rows = []
    for (g, s), sub in S.groupby(["gse", "split"]):
        a = sub[sub["label"] == 1]
        b = sub[sub["label"] == 0]
        row = dict(gse=g, set=sub["set"].iloc[0], split=s, n_genes=len(a),
                   m=float(sub["m"].iloc[0]), rho=auc(a["rho"], b["rho"]))
        for name in names:
            row[name] = auc(a[name], b[name])
        rows.append(row)
    preds = [S[["gse", "split", "label", "rho"] + names]]

    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "ml_calls.csv", index=False)
    P = pd.concat(preds, ignore_index=True)
    P.sample(min(150_000, len(P)), random_state=0).to_csv(
        TABDIR / "ml_calls_pred.csv", index=False)

    per = t.groupby("gse")[["rho", *names]].mean()
    per.to_csv(TABDIR / "ml_calls_by_dataset.csv")
    print("\nmedian AUC over datasets (grouped cross-validation)")
    print(per.median().round(3).to_string())
    print("\ndoes a trained model beat the published rescue fraction?")
    for name in names:
        gain = per[name] - per["rho"]
        print(f"  {name}: better by >0.01 in {(gain > 0.01).sum()} of "
              f"{len(per)} datasets, worse in {(gain < -0.01).sum()}, "
              f"median change {gain.median():+.3f} "
              f"(95% range {gain.quantile(.025):+.3f} to "
              f"{gain.quantile(.975):+.3f})")

    # negative control: the same pipeline with labels shuffled inside each
    # dataset must score 0.5, or the features leak the answer
    print("\nnegative control (labels shuffled within dataset)")
    rng = np.random.default_rng(RANDOM_SEED)
    Xp = X.copy()
    Xp["label"] = Xp.groupby("gse")["label"].transform(
        lambda v: rng.permutation(v.to_numpy()))
    perm_rows = []
    for k, (itr, ite) in enumerate(gkf.split(Xp, Xp["label"], Xp["gse"]), 1):
        tr, te = Xp.iloc[itr], Xp.iloc[ite].copy()
        if len(tr) > MAX_TRAIN:
            tr = tr.sample(MAX_TRAIN, random_state=RANDOM_SEED)
        mdl = models()["boosted trees"]
        mdl.fit(tr[FEATURES], tr["label"])
        te["score"] = mdl.predict_proba(te[FEATURES])[:, 1]
        for (g, sp), sub in te.groupby(["gse", "split"]):
            perm_rows.append(dict(gse=g, split=sp, auc=auc(
                sub.loc[sub["label"] == 1, "score"],
                sub.loc[sub["label"] == 0, "score"])))
    pm = pd.DataFrame(perm_rows)
    pm.to_csv(TABDIR / "ml_calls_permuted.csv", index=False)
    print(f"  boosted trees on shuffled labels: median AUC "
          f"{pm['auc'].median():.3f} (should be 0.50)")
