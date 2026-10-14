"""Constructed experiments in mouse brain, and validation of the headline metric.

Two gaps this fills.

1. The constructed experiments of the main analysis are built from human
   datasets, because the archive's uniformly processed counts cover only human
   samples, while 26 of the 33 treatment experiments are in mice. The
   treatment series themselves carry healthy and untreated disease groups of
   deposited mouse brain, so the same construction can be run in them: split
   each group in half, use one half of each as the reference groups, and take
   the treated group from the other healthy half (complete rescue) or the
   other disease half (no rescue). Series with at least four units in the
   smaller group qualify.

2. The headline metric is the separation among the genes studies classify
   (disease genes at p < 0.05), but the prediction was validated on the
   all-gene AUC. Here the predicted and observed p < 0.05 AUC are compared
   directly, across the whole corpus and on disjoint samples, where the
   effect distribution is estimated from one half of the samples and the
   constructed experiments are built from the other.

    python run_mouse_nulls.py  ->  results/tables/mouse_nulls.csv
                                   results/tables/p05_validation.csv
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from calls import RULES, calls, rates
from config import DATA_PROC, TABDIR
from deconv import npmle, predicted_error_rates
from ebayes import fit_prior
from sham2 import auc, split_units

N_SPLIT = 15


def _moderate(H, D):
    df = H.shape[1] + D.shape[1] - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0, d0
    return np.full_like(s2, s02), 1e6, np.inf


def score(lx, st, n_split=N_SPLIT, seed=0):
    """Observed separation and call rates in the constructed experiments of
    one dataset, with the reference groups and moderated variance shared by
    both truths, exactly as in the main analysis."""
    rng = np.random.default_rng(seed)
    acc = []
    for _ in range(n_split):
        sp = split_units(st, rng)
        if sp is None:
            return None
        H1, H2, D1, D2 = sp
        m = len(H1)
        A = {k: lx[c].to_numpy(float) for k, c in
             (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
        s2, dft, _ = _moderate(A["H1"], A["D1"])
        h, d = A["H1"].mean(1), A["D1"].mean(1)
        row = {"m": m}
        with np.errstate(divide="ignore", invalid="ignore"):
            rc = (d - A["H2"].mean(1)) / (d - h)
            rn = (d - A["D2"].mean(1)) / (d - h)
        g, r_c = calls(h, d, A["H2"].mean(1), s2, dft, m, m, m)
        _, r_n = calls(h, d, A["D2"].mean(1), s2, dft, m, m, m)
        row["auc_all"] = auc(rc, rn)
        for gate in ("p05", "fdr05"):
            sel = g[gate]
            row[f"n_{gate}"] = int(sel.sum())
            row[f"auc_{gate}"] = (auc(rc[sel], rn[sel]) if sel.sum() >= 30
                                  else np.nan)
        for k, v in rates(g, r_c).items():
            if not k.startswith("n_"):
                row[f"{k}_c"] = v
        for k, v in rates(g, r_n).items():
            if not k.startswith("n_"):
                row[f"{k}_n"] = v
        acc.append(row)
    return pd.DataFrame(acc).mean(numeric_only=True).to_dict()


def predict(lx, st, m, seed=1):
    """Predicted separation and call rates at a design of m per group, from
    the healthy and disease groups alone."""
    X = lx.to_numpy(float)
    H = X[:, (st["arm"] == "H").to_numpy()]
    D = X[:, (st["arm"] == "D").to_numpy()]
    s2, _, d0 = _moderate(H, D)
    x = (D.mean(1) - H.mean(1)) / np.sqrt(s2)
    grid, w = npmle(x, 1 / H.shape[1] + 1 / D.shape[1])
    d0 = 0.0 if not np.isfinite(d0) else d0
    from calls import simulate_rates
    out = predicted_error_rates(grid, w, m, m, m, seed=seed, d0=d0)
    out.update(simulate_rates(grid, w, m, m, m, d0, n_genes=60000, seed=seed))
    return out


# ------------------------------------------------------- mouse brain series
def mouse_nulls():
    from ndd_datasets import STUDIES, build
    rows = []
    for s in STUDIES:
        if s.species != "mouse":
            continue
        try:
            lx, st = build(s)
        except Exception as e:                         # noqa: BLE001
            print(f"{s.key}: skipped ({e!r})")
            continue
        st = st[st["arm"].isin(["H", "D"])]
        lx = lx[st.index]
        nH = int((st["arm"] == "H").sum())
        nD = int((st["arm"] == "D").sum())
        if min(nH, nD) < 4:
            continue
        obs = score(lx, st, seed=int(s.accession[3:]))
        if obs is None:
            continue
        m = int(obs.pop("m"))
        pred = predict(lx, st, m)
        rows.append(dict(study=s.key, series=s.accession, disorder=s.disorder,
                         tissue=s.tissue or s.system, n_H=nH, n_D=nD, m=m,
                         n_genes=int(lx.shape[0]), **obs,
                         pred_auc_all=pred["auc_ratio"],
                         pred_auc_p05=pred["auc_ratio_p05"],
                         pred_auc_fdr=pred["auc_ratio_gated"],
                         **{f"pred_{k}": pred[k] for k in
                            [f"{g}_{r}_{t}" for g in ("p05", "fdr05")
                             for r in RULES for t in ("c", "n")]}))
        print(f"{s.key:<16} m={m} auc_all={obs['auc_all']:.3f} "
              f"p05={obs.get('auc_p05', float('nan')):.3f} "
              f"(pred {pred['auc_ratio_p05']:.3f})", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------- validation of the p05 metric
def _one_corpus(args):
    path, which = args
    from run_corpus import prepare, seed_of
    lx, st, nH, nD = prepare(path)
    if lx.shape[0] < 3000 or min(nH, nD) < 4:
        return None
    obs = score(lx, st, seed=seed_of(path.stem) + 1)
    if obs is None or not np.isfinite(obs.get("auc_p05", np.nan)):
        return None
    pred = predict(lx, st, int(obs["m"]))
    return dict(gse=path.stem, set=which, m=int(obs["m"]), n_H=nH, n_D=nD,
                obs_auc_p05=obs["auc_p05"], pred_auc_p05=pred["auc_ratio_p05"],
                obs_auc_all=obs["auc_all"], pred_auc_all=pred["auc_ratio"],
                n_p05=obs["n_p05"])


def _one_disjoint(args):
    """Effect distribution from half the samples, constructed experiments
    from the other half; the p < 0.05 AUC compared on disjoint samples."""
    path, which = args
    from run_corpus import prepare, seed_of
    lx, st, nH, nD = prepare(path)
    if min(nH, nD) < 8:
        return None
    cols = np.array(lx.columns)
    H = np.where(st["arm"].to_numpy() == "H")[0]
    D = np.where(st["arm"].to_numpy() == "D")[0]
    rng = np.random.default_rng(seed_of(path.stem) + 23)
    out = []
    for k in range(8):
        hp, dp = rng.permutation(H), rng.permutation(D)
        kh, kd = len(H) // 2, len(D) // 2
        Ha, Hb = hp[:kh], hp[kh:2 * kh]
        Da, Db = dp[:kd], dp[kd:2 * kd]
        stA = pd.DataFrame({"arm": ["H"] * len(Ha) + ["D"] * len(Da)},
                           index=list(cols[Ha]) + list(cols[Da]))
        m = min(len(Hb), len(Db)) // 2
        if m < 2:
            continue
        pred = predict(lx[stA.index], stA, m, seed=k)
        stB = pd.DataFrame({"arm": ["H"] * len(Hb) + ["D"] * len(Db)},
                           index=list(cols[Hb]) + list(cols[Db]))
        obs = score(lx[stB.index], stB, n_split=3,
                    seed=seed_of(path.stem) + 100 + k)
        if obs is None or not np.isfinite(obs.get("auc_p05", np.nan)):
            continue
        out.append(dict(gse=path.stem, set=which, part=k, m=m,
                        pred_auc_p05=pred["auc_ratio_p05"],
                        obs_auc_p05=obs["auc_p05"]))
    return out or None


def corpus_paths():
    """The curated analysis set only, so that the validation shares its
    denominator with the rest of the paper."""
    from analyse_v3 import load_sets
    _, _, _, both = load_sets()
    keep = set(both["gse"])
    for which, d in (("ndd", DATA_PROC / "ndd_corpus"),
                     ("general", DATA_PROC / "corpus")):
        for p in sorted(d.glob("*.npz")):
            if p.stem in keep:
                yield p, which


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    m = mouse_nulls()
    m.to_csv(TABDIR / "mouse_nulls.csv", index=False)
    print(f"\n{len(m)} mouse experiments -> mouse_nulls.csv")

    jobs = list(corpus_paths())
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_one_corpus, jobs):
            if r:
                rows.append(r)
    v = pd.DataFrame(rows)
    v.to_csv(TABDIR / "p05_validation.csv", index=False)
    r = np.corrcoef(v["pred_auc_p05"], v["obs_auc_p05"])[0, 1]
    print(f"p05 AUC predicted vs observed: n={len(v)} r={r:.3f} "
          f"mae={np.mean(np.abs(v.pred_auc_p05 - v.obs_auc_p05)):.3f}")

    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_one_disjoint, jobs):
            if r:
                rows.extend(r)
    dj = pd.DataFrame(rows)
    dj.to_csv(TABDIR / "p05_validation_disjoint.csv", index=False)
    if len(dj):
        a = dj.groupby("gse")[["pred_auc_p05", "obs_auc_p05"]].mean()
        rr = np.corrcoef(a["pred_auc_p05"], a["obs_auc_p05"])[0, 1]
        print(f"disjoint samples: {len(a)} datasets r={rr:.3f} "
              f"mae={np.mean(np.abs(a.pred_auc_p05 - a.obs_auc_p05)):.3f}")
