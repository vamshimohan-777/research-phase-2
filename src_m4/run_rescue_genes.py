"""Consensus rescue-resistant genes and rescue similarity across experiments
(amendment 1, N2 and N3).

Per gene and experiment, from the experiment's tabulated likelihood:
- rho_hat is the maximum (parabolic refinement); its SE comes from the
  curvature there;
- genes whose maximum is at the grid edge or not concave are dropped;
- d = rho_hat - rho0_e, the gene's rescue relative to its experiment's
  overall rescue.

Genes kept: disease-affected, protein-coding, information >= 0.5. Mouse genes
are mapped to human one-to-one orthologs.

  genes       per human gene, experiments of one series combined (inverse
              variance), then DerSimonian-Laird random effects over series
              (>= 3); BH over genes. d < 0: rescued less than its
              experiments overall (resistant); d > 0: more (prone). Null
              check: gene identities permuted within every experiment.
  enrich      gene properties (G1-G6) of resistant and prone genes against
              all tested genes; Gene Ontology enrichment (Fisher exact,
              terms with 10-500 tested genes, BH within ontology). If no gene
              reaches q < 0.05, a rank test of the gene z-scores per GO term
              is reported instead, labelled as not pre-specified.
  similarity  weighted correlation of d between experiments of different
              series sharing >= 300 genes; same vs different treatment class
              and disease group, labels permuted across series (B = 10,000);
              null check with genes permuted within experiments.

    python run_rescue_genes.py genes|enrich|similarity <tables dir> <meta csv>
"""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_RAW, RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from rescue_lik import RHO

STEP = float(RHO[1] - RHO[0])
INFO = 0.5
MIN_SERIES = 3
MIN_SHARED = 300
SEED = RANDOM_SEED + 61
FEATS = ["log_span", "log_tx_len", "exon_n", "n_tx", "gc", "loeuf", "pli",
         "g2p_ndd", "clingen_hi", "sfari_score", "sfari_synd", "fmrp_target",
         "mecp2_repressed", "chd8_target", "syngo_any", "syngo_pre",
         "syngo_post", "spec_exc", "spec_inh", "spec_astro", "spec_oligo",
         "spec_micro", "spec_vasc", "brain_expr"]


def gene_estimates(L):
    """Maximum and its SE per row of a log-likelihood table; NaN where the
    maximum is at the edge or the curvature is not negative."""
    k = L.argmax(1)
    ok = (k > 0) & (k < L.shape[1] - 1)
    kk = np.clip(k, 1, L.shape[1] - 2)
    r = np.arange(len(L))
    a, b, c = L[r, kk - 1], L[r, kk], L[r, kk + 1]
    den = a - 2 * b + c
    ok &= den < 0
    shift = np.where(ok, 0.5 * (a - c) / np.where(den < 0, den, -1), 0.0)
    rho = RHO[kk] + shift * STEP
    se = np.where(ok, 1 / np.sqrt(np.where(den < 0, -den, 1) / STEP ** 2),
                  np.nan)
    return np.where(ok, rho, np.nan), se


def load_long(tab_dir, meta):
    """One row per informative gene and experiment: human gene, d, SE."""
    feats = {sp: pd.read_csv(TABDIR / f"v10_gene_features_{sp}.csv.gz",
                             index_col=0, low_memory=False)
             for sp in ("human", "mouse")}
    human_of = {"human": feats["human"].index.to_numpy(),
                "mouse": feats["mouse"]["human_ensembl"].to_numpy()}
    parts = []
    for _, e in meta.iterrows():
        z = np.load(Path(tab_dir) / f"{e['key']}.npz", allow_pickle=False)
        sp = e["species"] if e["species"] in feats else "human"
        fr = z["feat_row"]
        F = feats[sp]
        coding = (fr >= 0) & (F["gene_type"].to_numpy()[np.maximum(fr, 0)]
                              == "protein_coding")
        keep = coding & (z["p_aff"] >= 0.5) & (z["info"] >= INFO)
        if keep.sum() == 0:
            continue
        rho, se = gene_estimates(z["logL"][keep].astype(np.float64))
        hg = human_of[sp][fr[keep]]
        d = pd.DataFrame(dict(key=e["key"], series=str(e["series"]),
                              treatment_class=e["treatment_class"],
                              disease_group=e["disease_group"],
                              gene=hg, d=rho - float(e["rho0"]), se=se))
        d = d[d["gene"].notna() & (d["gene"].astype(str) != "nan") &
              np.isfinite(d["d"])]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def combine_series(x):
    w = 1 / x["se"] ** 2
    x = x.assign(w=w, wd=w * x["d"])
    g = x.groupby(["gene", "series"]).agg(w=("w", "sum"), wd=("wd", "sum"))
    g["d"] = g["wd"] / g["w"]
    g["v"] = 1 / g["w"]
    return g.reset_index()[["gene", "series", "d", "v"]]


def dersimonian_laird(g):
    """Per gene: random-effects pooled d over series, SE, z, p, tau^2."""
    out = []
    for gene, s in g.groupby("gene"):
        k = len(s)
        if k < MIN_SERIES:
            continue
        y, v = s["d"].to_numpy(), s["v"].to_numpy()
        w = 1 / v
        mu_f = (w * y).sum() / w.sum()
        q = (w * (y - mu_f) ** 2).sum()
        c = w.sum() - (w ** 2).sum() / w.sum()
        t2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
        ws = 1 / (v + t2)
        mu = (ws * y).sum() / ws.sum()
        se = np.sqrt(1 / ws.sum())
        out.append(dict(gene=gene, series=k, d=mu, se=se, z=mu / se,
                        p=2 * stats.norm.sf(abs(mu / se)), tau2=t2))
    r = pd.DataFrame(out)
    r["q"] = bh_fdr(r["p"].to_numpy())
    return r


def permute_genes(x, rng):
    x = x.copy()
    for key, i in x.groupby("key").indices.items():
        x.iloc[i, x.columns.get_loc("gene")] = rng.permutation(
            x["gene"].to_numpy()[i])
    return x


def genes(tab_dir, meta):
    x = load_long(tab_dir, meta)
    r = dersimonian_laird(combine_series(x))
    sym = pd.read_csv(TABDIR / "v10_gene_features_human.csv.gz", index_col=0,
                      usecols=["ensembl", "symbol"])["symbol"]
    r["symbol"] = r["gene"].map(sym)
    r["call"] = np.where(r["q"] < 0.05, np.where(r["d"] < 0, "resistant",
                                                 "prone"), "")
    r.sort_values("p").to_csv(TABDIR / "v10_rescue_genes.csv", index=False)
    rng = np.random.default_rng(SEED)
    nulls = []
    for b in range(5):
        rn = dersimonian_laird(combine_series(permute_genes(x, rng)))
        nulls.append(dict(rep=b, tested=len(rn),
                          q05=int((rn["q"] < 0.05).sum()),
                          p05_share=float((rn["p"] < 0.05).mean())))
    pd.DataFrame(nulls).to_csv(TABDIR / "v10_rescue_genes_null.csv",
                               index=False)
    print(f"{x['key'].nunique()} experiments, {x['series'].nunique()} series, "
          f"{x['gene'].nunique()} human genes; tested {len(r)} "
          f"(>= {MIN_SERIES} series)")
    print(f"q < 0.05: {int((r['q'] < 0.05).sum())} (resistant "
          f"{int((r['call'] == 'resistant').sum())}, prone "
          f"{int((r['call'] == 'prone').sum())}); p < 0.05 share "
          f"{(r['p'] < 0.05).mean():.3f}")
    print("null (genes permuted):", pd.DataFrame(nulls).to_dict("records"))
    print(r.sort_values("p").head(25)[["symbol", "series", "d", "se", "p",
                                       "q"]].round(4).to_string(index=False))


def go_sets(min_size=10, max_size=500, universe=None):
    path = DATA_RAW / "v10" / "go" / "human_go.tsv.gz"
    with gzip.open(path, "rt") as fh:
        g = pd.read_csv(fh, sep="\t")
    g.columns = ["gene", "go", "ontology"]
    g = g.dropna()
    if universe is not None:
        g = g[g["gene"].isin(universe)]
    sizes = g.groupby("go")["gene"].nunique()
    ok = sizes[(sizes >= min_size) & (sizes <= max_size)].index
    g = g[g["go"].isin(ok)]
    with gzip.open(DATA_RAW / "v10" / "go" / "go_terms.tsv.gz", "rt") as fh:
        t = pd.read_csv(fh, sep="\t")
    t.columns = ["go", "name", "ontology"]
    names = t.dropna().drop_duplicates("go").set_index("go")["name"]
    return g, names


def enrich():
    r = pd.read_csv(TABDIR / "v10_rescue_genes.csv")
    F = pd.read_csv(TABDIR / "v10_gene_features_human.csv.gz", index_col=0,
                    low_memory=False)
    out = []
    for call in ("resistant", "prone"):
        inset = r["call"] == call
        if inset.sum() == 0:
            continue
        for f in FEATS:
            v = r["gene"].map(F[f])
            a, b = v[inset].dropna(), v[~inset].dropna()
            if len(a) < 5 or len(b) < 5:
                continue
            binary = set(np.unique(v.dropna())) <= {0, 1}
            if binary:
                tab = [[int(a.sum()), int(len(a) - a.sum())],
                       [int(b.sum()), int(len(b) - b.sum())]]
                odds, p = stats.fisher_exact(tab)
                eff = float(odds)
            else:
                p = stats.mannwhitneyu(a, b).pvalue
                eff = float(a.median() - b.median())
            out.append(dict(set=call, feature=f, n=len(a), effect=eff,
                            p=float(p)))
    # continuous association of every tested gene's z with each property
    for f in FEATS:
        v = r["gene"].map(F[f])
        ok = v.notna()
        rho_s, p = stats.spearmanr(v[ok], r.loc[ok, "z"])
        out.append(dict(set="all (Spearman with z)", feature=f, n=int(ok.sum()),
                        effect=float(rho_s), p=float(p)))
    P = pd.DataFrame(out)
    P["q_bh"] = np.nan
    for s_, g in P.groupby("set"):
        P.loc[g.index, "q_bh"] = bh_fdr(g["p"].to_numpy())
    P.to_csv(TABDIR / "v10_rescue_genes_properties.csv", index=False)
    print(P.sort_values("p").head(20).round(4).to_string(index=False))
    # Gene Ontology
    go, names = go_sets(universe=set(r["gene"]))
    rows = []
    any_set = (r["call"] != "").any()
    for ont, g in go.groupby("ontology"):
        members = g.groupby("go")["gene"].apply(set)
        for term, mem in members.items():
            inside = r["gene"].isin(mem)
            if any_set:
                for call in ("resistant", "prone"):
                    hit = r["call"] == call
                    if hit.sum() == 0:
                        continue
                    a = int((inside & hit).sum())
                    tab = [[a, int(hit.sum()) - a],
                           [int(inside.sum()) - a,
                            int((~inside).sum() - (hit.sum() - a))]]
                    odds, p = stats.fisher_exact(tab, alternative="greater")
                    rows.append(dict(ontology=ont, go=term,
                                     name=names.get(term, ""), set=call,
                                     size=int(inside.sum()), hits=a,
                                     effect=float(odds), p=float(p),
                                     prespecified=True))
            else:
                zin, zout = r.loc[inside, "z"], r.loc[~inside, "z"]
                p = stats.mannwhitneyu(zin, zout).pvalue
                rows.append(dict(ontology=ont, go=term,
                                 name=names.get(term, ""), set="rank of z",
                                 size=int(inside.sum()), hits=np.nan,
                                 effect=float(zin.median() - zout.median()),
                                 p=float(p), prespecified=False))
    G = pd.DataFrame(rows)
    G["q_bh"] = np.nan
    for key, g in G.groupby(["ontology", "set"]):
        G.loc[g.index, "q_bh"] = bh_fdr(g["p"].to_numpy())
    G.sort_values("p").to_csv(TABDIR / "v10_rescue_genes_go.csv", index=False)
    print(G.sort_values("p").head(25)[["ontology", "name", "set", "size",
                                       "effect", "p", "q_bh"]]
          .round(4).to_string(index=False))


def _wcorr(a, b, w):
    w = w / w.sum()
    ma, mb = (w * a).sum(), (w * b).sum()
    cov = (w * (a - ma) * (b - mb)).sum()
    return cov / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())


def pair_matrix(x):
    keys = sorted(x["key"].unique())
    piv = {k: g.groupby("gene").agg(d=("d", "mean"), se=("se", "mean"))
           for k, g in x.groupby("key")}
    ser = x.groupby("key")["series"].first()
    rows = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if ser[a] == ser[b]:
                continue
            j = piv[a].join(piv[b], lsuffix="_a", rsuffix="_b", how="inner")
            if len(j) < MIN_SHARED:
                continue
            w = 1 / (j["se_a"] ** 2 + j["se_b"] ** 2)
            rows.append(dict(a=a, b=b, shared=len(j),
                             r=float(_wcorr(j["d_a"].to_numpy(),
                                            j["d_b"].to_numpy(),
                                            w.to_numpy()))))
    return pd.DataFrame(rows)


def similarity(tab_dir, meta):
    x = load_long(tab_dir, meta)
    M = pair_matrix(x)
    lab = x.groupby("key")[["series", "treatment_class",
                            "disease_group"]].first()
    rng = np.random.default_rng(SEED + 1)
    M_null = pair_matrix(permute_genes(x, rng))
    out = []
    for col in ("treatment_class", "disease_group"):
        same = (M["a"].map(lab[col]) == M["b"].map(lab[col])).to_numpy()
        obs = M["r"][same].mean() - M["r"][~same].mean()
        ser_lab = lab.groupby("series")[col].first()
        null = []
        for _ in range(10000):
            perm = pd.Series(rng.permutation(ser_lab.to_numpy()),
                             index=ser_lab.index)
            la = M["a"].map(lab["series"]).map(perm).to_numpy()
            lb = M["b"].map(lab["series"]).map(perm).to_numpy()
            s_ = la == lb
            if s_.all() or (~s_).all():
                continue
            null.append(M["r"][s_].mean() - M["r"][~s_].mean())
        null = np.array(null)
        out.append(dict(label=col, pairs=len(M), same_pairs=int(same.sum()),
                        mean_r_same=float(M["r"][same].mean()),
                        mean_r_diff=float(M["r"][~same].mean()),
                        difference=float(obs),
                        p=float((1 + (np.abs(null) >= abs(obs)).sum()) /
                                (1 + len(null)))))
    M.to_csv(TABDIR / "v10_rescue_similarity_pairs.csv", index=False)
    S = pd.DataFrame(out)
    S["null_check_mean_r"] = float(M_null["r"].mean()) if len(M_null) else np.nan
    S["mean_r_all"] = float(M["r"].mean())
    S.to_csv(TABDIR / "v10_rescue_similarity.csv", index=False)
    print(S.round(4).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "enrich":
        enrich()
    else:
        tab_dir, meta_csv = sys.argv[2], sys.argv[3]
        meta = pd.read_csv(meta_csv)
        from treatment_classes import EXCLUDED_FROM_MODEL
        meta = meta[~meta["key"].isin(EXCLUDED_FROM_MODEL) &
                    meta["fit_ok"].astype(bool)]
        {"genes": genes, "similarity": similarity}[cmd](tab_dir, meta)
