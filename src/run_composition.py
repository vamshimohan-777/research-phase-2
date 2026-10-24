"""Cell composition of the in vivo brain treatment experiments (amendment 1,
N4).

Reference: the six classes of the G6 features (Allen Institute mouse cortex
and hippocampus SMART-seq trimmed means, build_gene_features.cell_types):
excitatory and inhibitory neurons, astrocytes, oligodendrocyte lineage,
microglia, vascular cells. For each in vivo experiment, each sample is
deconvolved by non-negative least squares on the 50 most specific genes of
each class present in the experiment, on the linear scale of normalised
counts; proportions are normalised to sum to 1 (cultured and progenitor cells
are not described by adult classes and are left out).

  (a) per class: disease shift D - H, treatment shift T - D, and the
      composition rescue (D - T) / (D - H) when the disease shift exceeds
      twice its standard error;
  (b) mediation check: across experiments, Spearman correlation between the
      rescue gradient of class-c specificity (run_rescue_gradients.py) and
      the composition rescue of class c, permutation p;
  (c) the per-experiment shifts as features for the H1/H2 sensitivity run
      (written to the experiment table used by run_gene_model.py).

    python run_composition.py estimate     -> v10_composition_samples.csv,
                                              v10_composition_experiments.csv
    python run_composition.py mediation    -> v10_composition_mediation.csv
    python run_composition.py meta <in> <out>   adds comp_* columns
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import optimize, stats

from config import DATA_RAW, RANDOM_SEED, TABDIR

CLASSES = ["spec_exc", "spec_inh", "spec_astro", "spec_oligo", "spec_micro",
           "spec_vasc"]
N_MARKERS = 50
SEED = RANDOM_SEED + 71


def class_profiles():
    """Mouse gene symbol x class, linear-scale class means."""
    v10 = DATA_RAW / "v10" / "allen_ctx_hpf_smartseq"
    tm = pd.read_csv(v10 / "trimmed_means.csv", index_col=0)
    meta = pd.read_csv(v10 / "metadata.csv",
                       usecols=["cluster_label", "subclass_label",
                                "class_label"]).drop_duplicates("cluster_label")
    lin = np.power(2.0, tm) - 1.0 if float(np.nanmax(tm.to_numpy())) < 50 \
        else tm
    cls = {}
    for _, r in meta.iterrows():
        if r["class_label"] == "Glutamatergic":
            cls[r["cluster_label"]] = "spec_exc"
        elif r["class_label"] == "GABAergic":
            cls[r["cluster_label"]] = "spec_inh"
        else:
            cls[r["cluster_label"]] = {
                "Astro": "spec_astro", "Oligo": "spec_oligo",
                "Micro-PVM": "spec_micro", "Endo": "spec_vasc",
                "SMC-Peri": "spec_vasc", "VLMC": "spec_vasc"}.get(
                r["subclass_label"])
    return pd.DataFrame({c: lin[[k for k, v in cls.items()
                                 if v == c and k in lin.columns]].mean(axis=1)
                         for c in CLASSES})


def deconvolve(expr_lin, prof):
    """NNLS proportions per sample (columns of expr_lin) on marker genes."""
    spec = prof.div(prof.sum(axis=1).where(prof.sum(axis=1) > 0), axis=0)
    markers = []
    for c in CLASSES:
        s = spec[c][prof[c] > 1].sort_values(ascending=False)
        markers += list(s.index[:N_MARKERS])
    markers = [g for g in dict.fromkeys(markers) if g in expr_lin.index]
    A = prof.loc[markers, CLASSES].to_numpy()
    # each gene scaled to unit mean in the reference, so no gene dominates
    scale = A.mean(axis=1, keepdims=True)
    A = A / scale
    out = {}
    for col in expr_lin.columns:
        b = expr_lin.loc[markers, col].to_numpy() / scale[:, 0]
        x, _ = optimize.nnls(A, b)
        out[col] = x / x.sum() if x.sum() > 0 else x
    return pd.DataFrame(out, index=CLASSES).T, len(markers)


def estimate():
    from ndd_datasets import STUDIES, build, build_frame
    from ndd_v10_datasets import V10_LOADERS, V10_STUDIES
    from treatment_classes import EXCLUDED_FROM_MODEL, features
    prof = class_profiles()
    samples, exps = [], []
    for s in STUDIES + V10_STUDIES:
        f = features(s)
        if f["in_vitro"] or s.key in EXCLUDED_FROM_MODEL:
            continue
        if s.key in V10_LOADERS:
            df, arm = V10_LOADERS[s.key]()
            lx, st = build_frame(df, arm, s.normalised, name=s.key)
        else:
            lx, st = build(s)
        sym = _symbols(lx.index, s.species)
        lin = pd.DataFrame(np.power(2.0, lx.to_numpy()) - 1.0,
                           index=sym, columns=lx.columns)
        lin = lin[~lin.index.isna()].groupby(level=0).mean()
        P, n_mark = deconvolve(lin, prof)
        P["arm"] = st["arm"].reindex(P.index).to_numpy()
        P["key"] = s.key
        samples.append(P)
        row = dict(key=s.key, markers=n_mark)
        for c in CLASSES:
            h, d, t = (P.loc[P["arm"] == a, c] for a in ("H", "D", "T"))
            dis = d.mean() - h.mean()
            se = np.sqrt(d.var(ddof=1) / len(d) + h.var(ddof=1) / len(h))
            row[f"{c}_H"], row[f"{c}_D"], row[f"{c}_T"] = (h.mean(), d.mean(),
                                                         t.mean())
            row[f"comp_dis_{c}"] = dis
            row[f"comp_trt_{c}"] = t.mean() - d.mean()
            row[f"comp_rescue_{c}"] = ((d.mean() - t.mean()) / dis
                                       if abs(dis) > 2 * se else np.nan)
            row[f"comp_dis_se_{c}"] = se
        exps.append(row)
        print(f"  {s.key:<20} markers {n_mark}", flush=True)
    pd.concat(samples).to_csv(TABDIR / "v10_composition_samples.csv")
    E = pd.DataFrame(exps)
    E.to_csv(TABDIR / "v10_composition_experiments.csv", index=False)
    show = ["key"] + [f"comp_rescue_{c}" for c in CLASSES]
    print(E[show].round(2).to_string(index=False))


def _symbols(index, species):
    """Gene symbols (mouse) for the experiment's gene identifiers."""
    from rescue_lik import map_genes
    sp = species if species in ("human", "mouse") else "mouse"
    F = pd.read_csv(TABDIR / f"v10_gene_features_{sp}.csv.gz", index_col=0,
                    usecols=["ensembl", "symbol"] + (["mouse_ensembl"]
                                                     if sp == "human" else []))
    rows = map_genes(index, sp)
    if sp == "mouse":
        sym = F["symbol"].to_numpy()
        return pd.Index(np.where(rows >= 0, sym[np.maximum(rows, 0)], None))
    # human genes: the mouse ortholog's symbol
    M = pd.read_csv(TABDIR / "v10_gene_features_mouse.csv.gz", index_col=0,
                    usecols=["ensembl", "symbol"])["symbol"]
    me = F["mouse_ensembl"].to_numpy()
    out = [M.get(me[r]) if r >= 0 and isinstance(me[r], str) else None
           for r in rows]
    return pd.Index(out)


def mediation():
    E = pd.read_csv(TABDIR / "v10_composition_experiments.csv").set_index("key")
    G = pd.read_csv(TABDIR / "v10_gradients_experiments.csv")
    G = G[G["ok"]].set_index(["key", "feature"])["b"]
    rng = np.random.default_rng(SEED)
    rows = []
    for c in ["spec_exc", "spec_inh", "spec_astro", "spec_oligo",
              "spec_micro"]:
        b = G.xs(c, level="feature") if c in G.index.get_level_values(1) \
            else pd.Series(dtype=float)
        j = pd.concat([b, E[f"comp_rescue_{c}"]], axis=1,
                      keys=["b", "comp"]).dropna()
        if len(j) < 5:
            rows.append(dict(cls=c, experiments=len(j)))
            continue
        r, _ = stats.spearmanr(j["b"], j["comp"])
        null = [stats.spearmanr(rng.permutation(j["b"].to_numpy()),
                                j["comp"])[0] for _ in range(10000)]
        p = (1 + (np.abs(null) >= abs(r)).sum()) / (1 + len(null))
        rows.append(dict(cls=c, experiments=len(j), spearman=float(r),
                         p=float(p)))
    out = pd.DataFrame(rows)
    out.to_csv(TABDIR / "v10_composition_mediation.csv", index=False)
    print(out.round(4).to_string(index=False))


def add_to_meta(src, dst):
    """The experiment table with comp_dis_* and comp_trt_* columns (zero for
    in vitro experiments, which have no adult composition)."""
    m = pd.read_csv(src)
    E = pd.read_csv(TABDIR / "v10_composition_experiments.csv")
    cols = [f"comp_{k}_{c}" for k in ("dis", "trt") for c in CLASSES]
    m = m.merge(E[["key"] + cols], on="key", how="left")
    m[cols] = m[cols].fillna(0.0)
    m.to_csv(dst, index=False)
    print(f"{dst}: {len(m)} experiments, {len(cols)} composition columns")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "estimate":
        estimate()
    elif cmd == "mediation":
        mediation()
    elif cmd == "meta":
        add_to_meta(sys.argv[2], sys.argv[3])
