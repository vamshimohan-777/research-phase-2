"""How much of each neurodevelopmental dataset's apparent resolvability is
the unit of replication, and how much survives adjustment for known
covariates (analysis plan v10, sections 3.2 and 3.3).

For each of the 26 datasets the effect distribution is deconvolved exactly
as in version 9 (run_corpus.analyse: moderated residual SD from the healthy
and disease groups, NPMLE of the standardised effects) in four ways:

  library    every library a unit, as in version 9 (reproduces it);
  unit       libraries of one independent unit (individual, or
             independently derived clone; ndd_units.py) averaged first, so
             the residual SD is that between independent units; only for
             datasets with at least three units per group;
  covariate  known covariates recorded in GEO (age, sex, RNA integrity,
             ancestry, batch) in the gene-wise model, the residual SD taken
             from that model, for the datasets that record them;
  +k PCs     the covariate model plus k principal components of its
             residuals (k = 2, 5).

The resolvable fraction (theory.resolvable_fraction) is reported at 3, 6
and 12 units per group. For datasets with covariates the labelled
experiments of version 9 are also rebuilt with the covariates fitted on the
reference halves only and applied to the held-out halves, to see whether
the version-9 separations below 0.5 persist.

    python run_units.py  ->  results/tables/v10_units_resolvable.csv
                             results/tables/v10_units_auc.csv
"""
from __future__ import annotations

import gzip
import re

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, TABDIR
from deconv import npmle
from ebayes import fit_prior
from run_corpus import prepare, seed_of
from sham2 import split_units
from theory import bayes_auc_selected, resolvable_fraction

NS = (3, 6, 12)
N_SPLITS = 15


def moderated(s2, df):
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0
    return np.full_like(s2, s02), np.inf


def resolvability(x, v, df_tot):
    grid, w = npmle(x, v)
    out = {f"res{n}": resolvable_fraction(grid, w, n) for n in NS}
    for n in NS:
        _, share = bayes_auc_selected(grid, w, n,
                                      df=df_tot if np.isfinite(df_tot) else None)
        out[f"res{n}_selected"] = share
    out["median_abs_x"] = float(np.median(np.abs(x)))
    return out


def two_group(H, D):
    """Version-9 estimate from two groups (genes x samples)."""
    nH, nD = H.shape[1], D.shape[1]
    df = nH + nD - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    s2m, df_tot = moderated(s2, df)
    x = (D.mean(1) - H.mean(1)) / np.sqrt(s2m)
    return x, 1.0 / nH + 1.0 / nD, df_tot


def linear(Y, group, C):
    """Gene-wise least squares on the design [1, group, C]: the standardised
    group effect, its sampling variance in residual-variance units, and the
    moderated degrees of freedom."""
    n = Y.shape[1]
    X = np.column_stack([np.ones(n), group] + ([C] if C is not None and
                                                  C.size else []))
    XtX_inv = np.linalg.pinv(X.T @ X)
    B = Y @ X @ XtX_inv                           # genes x p
    R = Y - B @ X.T
    df = n - np.linalg.matrix_rank(X)
    s2m, df_tot = moderated((R ** 2).sum(1) / df, df)
    return B[:, 1] / np.sqrt(s2m), float(XtX_inv[1, 1]), df_tot, R, X


# ---------------------------------------------------------------- covariates
def _chars(gse):
    path = DATA_PROC / "corpus_matrix" / f"{gse}_series_matrix.txt.gz"
    rows, chars = {}, []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            vals = [v.strip().strip('"') for v in line.rstrip("\n").split("\t")]
            if vals[0] == "!Sample_characteristics_ch1":
                chars.append(vals[1:])
            elif vals[0] in ("!Sample_geo_accession", "!Sample_description",
                             "!Sample_title") and vals[0] not in rows:
                rows[vals[0]] = vals[1:]
    acc = rows["!Sample_geo_accession"]
    out = {}
    for j, g in enumerate(acc):
        d = {}
        for c in chars:
            if j < len(c) and ":" in c[j]:
                k, v = c[j].split(":", 1)
                d[k.strip().lower()] = v.strip()
        d["_description"] = rows.get("!Sample_description", [""] * len(acc))[j]
        d["_title"] = rows.get("!Sample_title", [""] * len(acc))[j]
        out[g] = d
    return out


def covariates(gse, gsms):
    """Known covariates of the samples, as a standardised matrix, or None.
    Age enters on the log scale (cortical expression changes most in
    childhood); categorical covariates as indicators."""
    ch = _chars(gse)
    if gse == "GSE102741":
        age = np.log([float(ch[g]["age"]) for g in gsms])
        rin = np.array([float(ch[g]["rin"]) for g in gsms])
        sex = np.array([ch[g]["sex"].lower().startswith("m") for g in gsms],
                       float)
        race = np.array([ch[g]["race"].upper() == "AA" for g in gsms], float)
        C = np.column_stack([age, rin, sex, race])
        names = ["log_age", "rin", "male", "race_AA"]
    elif gse == "GSE222259":
        b = [re.search(r"Batch\s*(\S+)", ch[g]["_description"]).group(1)
             for g in gsms]
        levels = sorted(set(b))[1:]
        C = np.column_stack([[x == lv for x in b] for lv in levels]).astype(float)
        names = [f"batch_{lv}" for lv in levels]
    elif gse == "GSE133615":
        s = np.array([ch[g]["_title"].startswith("iN_") for g in gsms], float)
        C, names = s[:, None], ["library_set"]
    else:
        return None, []
    C = C - C.mean(0)
    sd = C.std(0)
    keep = sd > 0
    return C[:, keep] / sd[keep], [n for n, k in zip(names, keep) if k]


# ------------------------------------------------------------ labelled AUCs
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.concatenate([pos, neg])
    r = stats.rankdata(allv)
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (
        len(pos) * len(neg))


def split_aucs(lx, st, C, k_pcs, seed):
    """Separation of complete from absent rescue among disease genes
    (p < 0.05), covariates and k residual components fitted on the
    reference halves and applied to the held-out halves."""
    rng = np.random.default_rng(seed)
    X = lx.to_numpy(float)
    cols = list(lx.columns)
    res = []
    for _ in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            break
        H1, H2, D1, D2 = ([cols.index(c) for c in part] for part in sp)
        ref = H1 + D1
        grp = np.r_[np.zeros(len(H1)), np.ones(len(D1))]
        Cref = C[ref] if C is not None else None
        n = len(ref)
        base = [np.ones(n), grp] + ([Cref] if Cref is not None else [])
        Xd = np.column_stack(base)
        Yr = X[:, ref]
        Bi = np.linalg.pinv(Xd.T @ Xd)
        B = Yr @ Xd @ Bi
        R = Yr - B @ Xd.T
        P_ref, load = None, None
        if k_pcs:
            U, S, Vt = np.linalg.svd(R - R.mean(1, keepdims=True),
                                     full_matrices=False)
            load = U[:, :k_pcs]                  # genes x k
            P_ref = Vt[:k_pcs].T * S[:k_pcs]     # samples x k
            Xd = np.column_stack([Xd, P_ref])
            Bi = np.linalg.pinv(Xd.T @ Xd)
            B = Yr @ Xd @ Bi
            R = Yr - B @ Xd.T
        df = n - np.linalg.matrix_rank(Xd)
        if df < 2:
            return np.nan
        s2m, df_tot = moderated((R ** 2).sum(1) / df, df)
        sig = np.sqrt(s2m)
        bc = B[:, 2:]                            # covariate (and PC) effects

        def adjusted(idx):
            Y = X[:, idx].copy()
            Z = []
            if C is not None:
                Z.append(C[idx])
            if k_pcs:
                # held-out samples' component scores, from their residuals
                # after the group-free reference fit, on the reference loadings
                cen = Y - B[:, [0]] - (B[:, 2:2 + (C.shape[1] if C is not None
                                                   else 0)] @ C[idx].T
                                       if C is not None else 0)
                Z.append((load.T @ (cen - cen.mean(1, keepdims=True))).T)
            if Z:
                Y = Y - bc @ np.column_stack(Z).T
            return Y.mean(1)

        h = adjusted(H1)
        d = adjusted(D1)
        tstat = (d - h) / (sig * np.sqrt(Bi[1, 1]))
        p = 2 * stats.t.sf(np.abs(tstat), df_tot if np.isfinite(df_tot)
                           else 1e6)
        sel = p < 0.05
        if sel.sum() < 30:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            r_c = ((d - adjusted(H2)) / (d - h))[sel]
            r_n = ((d - adjusted(D2)) / (d - h))[sel]
        res.append(auc(r_c, r_n))
    return float(np.mean(res)) if res else np.nan


def main():
    ann = pd.read_csv(TABDIR / "v10_unit_annotation.csv")
    summ = pd.read_csv(TABDIR / "v10_unit_summary.csv").set_index("gse")
    cat = pd.read_csv(TABDIR / "v3_ndd_categories.csv").set_index("gse")
    rows, aucs = [], []
    for gse in summ.index:
        z = np.load(DATA_PROC / "ndd_corpus" / f"{gse}.npz", allow_pickle=False)
        gsms = list(z["cols"].astype(str))
        lx, st, nH, nD = prepare(DATA_PROC / "ndd_corpus" / f"{gse}.npz")
        X = lx.to_numpy(float)
        arm = st["arm"].to_numpy()
        base = dict(gse=gse, category=cat.loc[gse, "category"],
                    unit_type=summ.loc[gse, "unit_type"],
                    sufficient=bool(summ.loc[gse, "sufficient"]))
        # library: version 9
        x, v, dft = two_group(X[:, arm == "H"], X[:, arm == "D"])
        rows.append(dict(**base, analysis="library", n_H=nH, n_D=nD,
                         **resolvability(x, v, dft)))
        # unit
        a = ann[ann["gse"] == gse].set_index("gsm").loc[gsms]
        units = a["unit"].to_numpy()
        if summ.loc[gse, "sufficient"]:
            uniq = pd.unique(units)
            U = np.column_stack([X[:, units == u].mean(1) for u in uniq])
            ua = np.array([u.split(":")[0] for u in uniq])
            x, v, dft = two_group(U[:, ua == "H"], U[:, ua == "D"])
            rows.append(dict(**base, analysis="unit",
                             n_H=int((ua == "H").sum()),
                             n_D=int((ua == "D").sum()),
                             **resolvability(x, v, dft)))
        # covariates (one library per unit in every dataset that has them,
        # except GSE133615, whose library set varies within donors)
        C, names = covariates(gse, gsms)
        if C is not None:
            grp = (arm == "D").astype(float)
            for k in (0, 2, 5):
                Cc = C
                if k:
                    _, _, _, R, _ = linear(X, grp, C)
                    Uu, S, Vt = np.linalg.svd(R - R.mean(1, keepdims=True),
                                              full_matrices=False)
                    Cc = np.column_stack([C, Vt[:k].T * S[:k]])
                x, v, dft, _, _ = linear(X, grp, Cc)
                rows.append(dict(**base, analysis=("covariate" if not k else
                                                   f"covariate+{k}pc"),
                                 n_H=nH, n_D=nD, covariates=";".join(names),
                                 **resolvability(x, v, dft)))
            for label, Cc, k in (("none", None, 0), ("covariate", C, 0),
                                 ("covariate+2pc", C, 2)):
                aucs.append(dict(gse=gse, analysis=label,
                                 auc=split_aucs(lx, st, Cc, k,
                                                seed_of(gse) + 31)))
        print(f"  {gse} done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABDIR / "v10_units_resolvable.csv", index=False)
    pd.DataFrame(aucs).to_csv(TABDIR / "v10_units_auc.csv", index=False)
    pd.set_option("display.width", 220)
    print(out[["gse", "category", "analysis", "n_H", "n_D", "res3", "res6",
               "res12"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(pd.DataFrame(aucs).to_string(index=False))


if __name__ == "__main__":
    main()
