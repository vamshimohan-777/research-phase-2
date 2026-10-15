"""Which genes can a rescue experiment resolve? Autism risk genes, constrained
genes and expression level.

How well a gene's rescue can be classified depends on its true disease
effect in units of its residual SD (run_design_table.py: genes with effects
of 1.25 SD or more are classified almost perfectly at three units per group,
genes below 0.75 SD barely better than chance). For every gene of every
neurodevelopmental dataset the posterior of that standardised effect is
computed from all of the dataset's samples, under the effect distribution
deconvolved from them (t noise, since the SD is estimated):

  E|delta|   posterior mean of the absolute standardised effect;
  P(big)     posterior probability that |delta| >= 1, a gene a study of
             current size could resolve.

Gene sets: SFARI Gene (score 1, and any score), genes under strong selective
constraint (gnomAD v2.1.1 LOEUF < 0.35), and everything else. Because
resolvability rises with expression (lower residual SD on the log scale),
each set is compared with genes of the same expression decile.

    python run_gene_sets.py  ->  results/tables/gene_sets.csv     per dataset
                                 results/tables/gene_sets_genes.csv.gz per gene
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, DATA_RAW, TABDIR


def gene_tables():
    """Entrez ID -> symbol, SFARI score, LOEUF."""
    gi = pd.read_csv(DATA_RAW / "annot" / "Homo_sapiens.gene_info.gz",
                     sep="\t", usecols=["GeneID", "Symbol", "dbXrefs",
                                        "chromosome", "type_of_gene"])
    gi["GeneID"] = gi["GeneID"].astype(str)
    gi["ensembl"] = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)")[0]
    sf = pd.read_csv(DATA_RAW / "annot" / "sfari_genes.csv")
    sf = sf.dropna(subset=["ensembl-id"])
    sf_score = dict(zip(sf["ensembl-id"], sf["gene-score"]))
    sf_synd = dict(zip(sf["ensembl-id"], sf["syndromic"]))
    gn = pd.read_csv(DATA_RAW / "annot" /
                     "gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz", sep="\t",
                     compression="gzip", usecols=["gene", "gene_id",
                                                  "oe_lof_upper"])
    loeuf = gn.groupby("gene_id")["oe_lof_upper"].min()
    gi["sfari_score"] = gi["ensembl"].map(sf_score)
    gi["sfari_syndromic"] = gi["ensembl"].map(sf_synd)
    gi["sfari_any"] = gi["ensembl"].notna() & gi["ensembl"].isin(
        list(sf_score.keys()))
    gi["loeuf"] = gi["ensembl"].map(loeuf)
    return gi.set_index("GeneID")


def per_gene(gse, gi):
    from deconv import npmle
    from run_asd_large import moderated
    from run_null_diagnosis import load
    _, genes, _, arm, keep, X = load(DATA_PROC / "ndd_corpus" / f"{gse}.npz")
    gk = genes[keep]
    H, D = X[:, arm == "H"], X[:, arm == "D"]
    nH, nD = H.shape[1], D.shape[1]
    s2, dft, d0 = moderated(H, D)
    v = 1 / nH + 1 / nD
    x = (D.mean(1) - H.mean(1)) / np.sqrt(s2)
    df = dft if dft < 1e5 else None
    grid, w = npmle(x, v, n_grid=121, df=df)
    sv = np.sqrt(v)
    L = (stats.t.pdf((x[:, None] - grid[None, :]) / sv, df) if df else
         stats.norm.pdf((x[:, None] - grid[None, :]) / sv)) * w[None, :]
    L = L / np.maximum(L.sum(1, keepdims=True), 1e-300)
    out = pd.DataFrame(dict(
        gse=gse, gene=gk, amean=X.mean(1), resid_sd=np.sqrt(s2),
        log2fc=D.mean(1) - H.mean(1), x=x,
        e_abs=(L * np.abs(grid)[None, :]).sum(1),
        p_big=L[:, np.abs(grid) >= 1].sum(1)))
    out["expr_decile"] = pd.qcut(out["amean"].rank(method="first"), 10,
                                 labels=False)
    meta = gi.reindex(out["gene"])
    out["symbol"] = meta["Symbol"].to_numpy()
    out["sfari1"] = (meta["sfari_score"] == 1).to_numpy()
    out["sfari_any"] = meta["sfari_any"].fillna(False).to_numpy(bool)
    out["constrained"] = (meta["loeuf"] < 0.35).to_numpy()
    out["has_loeuf"] = meta["loeuf"].notna().to_numpy()
    return out


def matched_difference(g, col, set_mask, base_mask):
    """Mean of `col` in the set minus its expression-decile-matched
    background mean (background reweighted to the set's decile mix)."""
    s = g[set_mask]
    if len(s) < 10:
        return np.nan
    b = g[base_mask]
    bm = b.groupby("expr_decile")[col].mean()
    wts = s["expr_decile"].value_counts(normalize=True)
    return float(s[col].mean() - (bm.reindex(wts.index) * wts).sum())


if __name__ == "__main__":
    from analyse_v3 import load_sets
    _, n, _, _ = load_sets()
    gi = gene_tables()
    rows, allg = [], []
    for gse in sorted(n["gse"]):
        g = per_gene(gse, gi)
        allg.append(g)
        base = ~g["sfari_any"]
        row = dict(gse=gse, category=n.set_index("gse").loc[gse, "category"],
                   n_genes=len(g), n_sfari1=int(g["sfari1"].sum()),
                   n_sfari_any=int(g["sfari_any"].sum()),
                   n_constrained=int(g["constrained"].sum()))
        for name, msk, bmask in (
                ("sfari1", g["sfari1"], base),
                ("sfari_any", g["sfari_any"], base),
                ("constrained", g["constrained"],
                 g["has_loeuf"] & ~g["constrained"])):
            for col in ("e_abs", "p_big", "resid_sd", "x"):
                c = col if col != "x" else "abs_x"
                if col == "x":
                    g["abs_x"] = g["x"].abs()
                row[f"{name}_{c}_diff"] = matched_difference(g, c, msk, bmask)
            row[f"{name}_p_big"] = float(g.loc[msk, "p_big"].mean())
        row["all_p_big"] = float(g["p_big"].mean())
        # resolvability by expression decile (lowest and highest)
        dec = g.groupby("expr_decile")["p_big"].mean()
        row["p_big_low_expr"] = float(dec.iloc[0])
        row["p_big_high_expr"] = float(dec.iloc[-1])
        rows.append(row)
        print(f"  {gse}: P(|delta|>=1) all {row['all_p_big']:.3f}, SFARI-1 "
              f"{row['sfari1_p_big']:.3f}, constrained "
              f"{row['constrained_p_big']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "gene_sets.csv", index=False)
    pd.concat(allg).to_csv(TABDIR / "gene_sets_genes.csv.gz", index=False)
    pd.set_option("display.width", 220)
    for c in [c for c in df.columns if c.endswith("_diff")]:
        v = df[c].dropna()
        neg = int((v < 0).sum())
        p = stats.binomtest(neg, len(v)).pvalue if len(v) else np.nan
        print(f"{c:<32} median {v.median():+.4f}; negative in {neg}/{len(v)}"
              f" (sign test p={p:.3g})")
    print(f"written -> {TABDIR / 'gene_sets.csv'}")
