"""The main analysis rerun with an established differential-expression package.

Every test in the paper is a moderated t test on log-transformed normalised
values (limma's model, implemented here in Python), and the count-model check
in run_stress.py fits its own negative-binomial model. This script reruns the
analysis with PyDESeq2, the Python implementation of DESeq2 (median-of-ratios
size factors, negative-binomial GLM, dispersion trend with empirical-Bayes
shrinkage, Wald tests, Benjamini-Hochberg adjustment with independent
filtering), on the same splits and the same genes as the moderated t test, so
the two are compared experiment by experiment rather than median to median.

1. human   constructed experiments in the 26 neurodevelopmental datasets;
2. mouse   constructed experiments inside the mouse treatment series that
           deposited raw counts and have at least four units in the smaller
           group, as in run_mouse_nulls.py;
3. cohort  the treatment experiments that deposited raw counts: the share of
           genes passing FDR < 0.05 in the disease contrast, and the shares
           called rescued with the real treated group.

Disease genes come from a DESeq2 fit of the reference healthy and disease
groups alone, so that they are shared by both truths as in the main analysis;
the treated-group criteria come from a fit of all three groups, as a study
would analyse its own experiment. A gene whose p value DESeq2 withholds (all
zero, or a Cook's outlier) counts as not significant.

    python run_deseq2.py [human|mouse|cohort] [n_cpus] [n_splits]
        -> results/tables/deseq2_human.csv, deseq2_mouse.csv,
           deseq2_cohort.csv

Run with one BLAS thread per process (OMP_NUM_THREADS=1); PyDESeq2
parallelises over genes itself, and nested threading slows it many-fold.
"""
from __future__ import annotations

import os
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

from calls import RULES, calls, rates
from config import DATA_PROC, TABDIR
from ebayes import bh_fdr, fit_prior
from sham2 import auc, split_units

N_SPLIT = 5
MIN_GENES = 30
warnings.filterwarnings("ignore")


# ----------------------------------------------------------------- DESeq2
def deseq(C, labels, contrasts, n_cpus):
    """Fit DESeq2 with design ~group to a genes x samples integer matrix and
    return {(a, b): (log2 fold change, p value, adjusted p value)}."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    from pydeseq2.ds import DeseqStats
    inf = DefaultInference(n_cpus=n_cpus)
    names = [f"s{i}" for i in range(C.shape[1])]
    cdf = pd.DataFrame(np.asarray(C, dtype=np.int64).T, index=names,
                       columns=[f"g{i}" for i in range(C.shape[0])])
    meta = pd.DataFrame({"group": list(labels)}, index=names)
    try:
        dds = DeseqDataSet(counts=cdf, metadata=meta, design="~group",
                           refit_cooks=True, inference=inf, quiet=True)
        dds.deseq2()
    except Exception:                                   # noqa: BLE001
        # every gene has a zero somewhere: DESeq2's poscounts estimator
        dds = DeseqDataSet(counts=cdf, metadata=meta, design="~group",
                           size_factors_fit_type="poscounts",
                           refit_cooks=True, inference=inf, quiet=True)
        dds.deseq2()
    out = {}
    for a, b in contrasts:
        ds = DeseqStats(dds, contrast=["group", a, b], inference=inf,
                        quiet=True)
        ds.summary()
        r = ds.results_df
        out[(a, b)] = (r["log2FoldChange"].to_numpy(float),
                       r["pvalue"].fillna(1.0).to_numpy(float),
                       r["padj"].fillna(1.0).to_numpy(float))
    return out


def deseq_select(C_H, C_D, n_cpus):
    """Disease contrast from the healthy and disease groups alone."""
    m = deseq(np.hstack([C_H, C_D]),
              ["H"] * C_H.shape[1] + ["D"] * C_D.shape[1], [("D", "H")],
              n_cpus)
    return m[("D", "H")]


def deseq_rules(C_H, C_D, C_T, n_cpus):
    """The four criteria and the rescue fraction from a three-group fit,
    with the treated-group tests themselves (for the calibration check)."""
    lab = (["H"] * C_H.shape[1] + ["D"] * C_D.shape[1] + ["T"] * C_T.shape[1])
    f = deseq(np.hstack([C_H, C_D, C_T]), lab,
              [("D", "H"), ("T", "H"), ("T", "D")], n_cpus)
    l_dh = f[("D", "H")][0]
    _, p_th, q_th = f[("T", "H")]
    l_td, p_td, q_td = f[("T", "D")]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = -l_td / l_dh
    toward = -l_td * np.where(l_dh >= 0, 1.0, -1.0) > 0
    rules = {"direction": rho > 0, "ratio": rho >= 0.5,
             "venn": p_th >= 0.05, "reversal": (p_td < 0.05) & toward}
    return rho, rules, dict(p_th=p_th, q_th=q_th, p_td=p_td, q_td=q_td)


# -------------------------------------------------------- moderated t test
def _moderate(H, D):
    df = H.shape[1] + D.shape[1] - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0
    return np.full_like(s2, s02), 1e6


# ------------------------------------------------- constructed experiments
def constructed(name, C, X, arm, seed, n_cpus, n_split=N_SPLIT):
    """Both pipelines on the same splits. C: raw counts, X: the log values
    the main analysis uses, both genes x samples over the same genes."""
    st = pd.DataFrame({"arm": arm}, index=[f"c{i}" for i in range(len(arm))])
    col = {c: i for i, c in enumerate(st.index)}
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_split):
        sp = split_units(st, rng)
        if sp is None:
            return rows
        idx = [np.array([col[c] for c in part]) for part in sp]
        H1, H2, D1, D2 = idx
        m = len(H1)
        row = dict(dataset=name, split=k, m=m, n_genes=int(C.shape[0]))

        # moderated t test, as in the main analysis
        A = {key: X[:, ix] for key, ix in zip(("H1", "H2", "D1", "D2"), idx)}
        s2, dft = _moderate(A["H1"], A["D1"])
        h, d = A["H1"].mean(1), A["D1"].mean(1)
        g, r_c = calls(h, d, A["H2"].mean(1), s2, dft, m, m, m)
        _, r_n = calls(h, d, A["D2"].mean(1), s2, dft, m, m, m)
        with np.errstate(divide="ignore", invalid="ignore"):
            rc = (d - A["H2"].mean(1)) / (d - h)
            rn = (d - A["D2"].mean(1)) / (d - h)
        t_sel = {"p05": g["p05"], "fdr05": g["fdr05"]}
        t_rules = {"c": r_c, "n": r_n}
        t_rho = {"c": rc, "n": rn}

        # DESeq2: selection from the reference groups, criteria per truth
        l_dh, p_dh, q_dh = deseq_select(C[:, H1], C[:, D1], n_cpus)
        d_sel = {"p05": p_dh < 0.05, "fdr05": q_dh < 0.05}
        d_rho, d_rules, d_tests = {}, {}, {}
        for truth, T in (("c", H2), ("n", D2)):
            d_rho[truth], d_rules[truth], d_tests[truth] = deseq_rules(
                C[:, H1], C[:, D1], C[:, T], n_cpus)

        # calibration: two comparisons in which nothing differs, the second
        # healthy half against the first (complete rescue, T against H) and
        # the second disease half against the first (no rescue, T against
        # D). Over all genes about 5% should reach p < 0.05 and almost none
        # FDR < 0.05; more means the test is anti-conservative here.
        se = np.sqrt(s2 * (2 / m))
        t_null = {"hh": 2 * stats.t.sf(np.abs(A["H2"].mean(1) - h) / se, dft),
                  "dd": 2 * stats.t.sf(np.abs(A["D2"].mean(1) - d) / se, dft)}
        d_null = {"hh": (d_tests["c"]["p_th"], d_tests["c"]["q_th"]),
                  "dd": (d_tests["n"]["p_td"], d_tests["n"]["q_td"])}
        for key in ("hh", "dd"):
            row[f"t_null_{key}_p05"] = float((t_null[key] < 0.05).mean())
            row[f"t_null_{key}_fdr05"] = int((bh_fdr(t_null[key]) < 0.05)
                                             .sum())
            row[f"deseq2_null_{key}_p05"] = float((d_null[key][0] < 0.05)
                                                  .mean())
            row[f"deseq2_null_{key}_fdr05"] = int((d_null[key][1] < 0.05)
                                                  .sum())

        for tag, sel, rules, rho in (("t", t_sel, t_rules, t_rho),
                                     ("deseq2", d_sel, d_rules, d_rho)):
            for gate, mask in sel.items():
                n = int(mask.sum())
                row[f"{tag}_n_{gate}"] = n
                ok = n >= MIN_GENES
                row[f"{tag}_auc_{gate}"] = (
                    auc(rho["c"][mask], rho["n"][mask]) if ok else np.nan)
                for rule in RULES:
                    for truth in ("c", "n"):
                        row[f"{tag}_{gate}_{rule}_{truth}"] = (
                            float(rules[truth][rule][mask].mean()) if ok
                            else np.nan)
        # overlap of the two disease-gene lists
        a, b = t_sel["p05"], d_sel["p05"]
        row["jaccard_p05"] = float((a & b).sum() / max((a | b).sum(), 1))
        rows.append(row)
        print(f"  {name} split {k}: m={m} p05 genes t {row['t_n_p05']} / "
              f"DESeq2 {row['deseq2_n_p05']}; FDR genes t "
              f"{row['t_n_fdr05']} / DESeq2 {row['deseq2_n_fdr05']}; AUC "
              f"{row['t_auc_p05']:.3f} / {row['deseq2_auc_p05']:.3f}; "
              f"venn floor {row['t_p05_venn_n']:.3f} / "
              f"{row['deseq2_p05_venn_n']:.3f}; null p<.05 t "
              f"{row['t_null_dd_p05']:.3f} / DESeq2 "
              f"{row['deseq2_null_dd_p05']:.3f}", flush=True)
    return rows


def human_sets():
    """The 26 neurodevelopmental datasets, filtered and normalised exactly
    as run_corpus.prepare does, with the raw counts of the same genes."""
    from run_corpus import prepare, seed_of
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    for gse in cur.loc[cur["decision"] == "include", "gse"]:
        p = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        counts = z["counts"].astype(np.float64)
        arm = z["arm"].astype(str)
        lib = counts.sum(axis=0)
        cpm = counts / lib * 1e6
        nH, nD = int((arm == "H").sum()), int((arm == "D").sum())
        keep = (cpm >= 1).sum(axis=1) >= min(nH, nD)
        lx, st, _, _ = prepare(p)
        assert lx.shape[0] == int(keep.sum())
        yield (gse, np.round(counts[keep]).astype(np.int64),
               lx.to_numpy(float), st["arm"].to_numpy(), seed_of(gse) + 1)


def study_counts(study):
    """Raw counts of a treatment series over the genes and samples that
    build() keeps, or None where only normalised values were deposited."""
    from ndd_datasets import LOADERS, build_frame
    if study.normalised:
        return None
    df, arm = LOADERS[study.key]()
    lx, st = build_frame(df, arm, False, study.unit_is_sample, 1.0,
                         name=study.key)
    raw = df[[c for c, a in arm.items() if a in ("H", "D", "T")]]
    raw = raw.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if raw.index.duplicated().any():
        raw = raw.groupby(level=0).sum()
    C = raw.loc[lx.index, st.index].round().clip(lower=0).astype(np.int64)
    return C, lx, st


def mouse_sets():
    from ndd_datasets import STUDIES
    for s in STUDIES:
        if s.species != "mouse":
            continue
        got = study_counts(s)
        if got is None:
            print(f"  {s.key}: normalised values only, skipped")
            continue
        C, lx, st = got
        hd = st["arm"].isin(["H", "D"]).to_numpy()
        arm = st["arm"].to_numpy()[hd]
        if min((arm == "H").sum(), (arm == "D").sum()) < 4:
            continue
        yield (s.key, C.to_numpy()[:, hd], lx.to_numpy(float)[:, hd], arm,
               int(s.accession[3:]))


# ----------------------------------------------------- treatment experiments
def cohort(n_cpus):
    from ndd_datasets import STUDIES
    rows = []
    for s in STUDIES:
        got = study_counts(s)
        if got is None:
            continue
        C, lx, st = got
        arm = st["arm"].to_numpy()
        if not {"H", "D", "T"} <= set(arm):
            continue
        X = lx.to_numpy(float)
        Cm = C.to_numpy()
        A = {a: X[:, arm == a] for a in ("H", "D", "T")}
        n = {a: int((arm == a).sum()) for a in ("H", "D", "T")}
        s2, dft = _moderate(A["H"], A["D"])
        g, r = calls(A["H"].mean(1), A["D"].mean(1), A["T"].mean(1), s2,
                     dft, n["H"], n["D"], n["T"])
        t_rates = rates(g, r)
        l_dh, p_dh, q_dh = deseq_select(Cm[:, arm == "H"], Cm[:, arm == "D"],
                                        n_cpus)
        _, d_rules, _ = deseq_rules(Cm[:, arm == "H"],
                                    Cm[:, arm == "D"],
                                    Cm[:, arm == "T"], n_cpus)
        d_sel = {"p05": p_dh < 0.05, "fdr05": q_dh < 0.05}
        row = dict(study=s.key, series=s.accession, species=s.species,
                   group=s.group, n_H=n["H"], n_D=n["D"], n_T=n["T"],
                   n_genes=int(X.shape[0]),
                   t_n_p05=t_rates["n_p05"], t_n_fdr05=t_rates["n_fdr05"],
                   deseq2_n_p05=int(d_sel["p05"].sum()),
                   deseq2_n_fdr05=int(d_sel["fdr05"].sum()))
        for gate in ("p05", "fdr05"):
            mask = d_sel[gate]
            for rule in RULES:
                row[f"t_{gate}_{rule}"] = t_rates[f"{gate}_{rule}"]
                row[f"deseq2_{gate}_{rule}"] = (
                    float(d_rules[rule][mask].mean())
                    if mask.sum() >= 10 else np.nan)
        rows.append(row)
        print(f"  {s.key}: FDR genes t {row['t_n_fdr05']} / DESeq2 "
              f"{row['deseq2_n_fdr05']} of {row['n_genes']}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "human"
    cpus = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_split = int(sys.argv[3]) if len(sys.argv) > 3 else N_SPLIT
    if what == "cohort":
        out = cohort(cpus)
    else:
        sets = human_sets() if what == "human" else mouse_sets()
        rows = []
        for name, C, X, arm, seed in sets:
            rows.extend(constructed(name, C, X, arm, seed, cpus, n_split))
        out = pd.DataFrame(rows)
    f = TABDIR / f"deseq2_{what}.csv"
    out.to_csv(f, index=False)
    print(f"written -> {f}")
