"""Module-level resolvability in autism cortex and in the 26 neurodevelopmental
datasets (analysis plan v10, section 3.4; H5).

A module's rescue is read from its module score, the mean of its genes'
standardised expression (signed by module membership). The per-gene bound
applies to any scalar measured in the three groups, so a module is
resolvable at n units per group when Phi(|delta_M| sqrt(n/3)) >= 0.80, with
delta_M the module score's disease effect in units of its own residual SD.

  Part 1, large cohorts (summary statistics). delta_M is the mean signed
  standardised gene effect divided by the SD of the module score, whose
  variance follows from module memberships under a one-factor model
  (corr(g, h) ~ kME_g kME_h). Modules of Gandal et al. 2022 with its whole
  cortex statistics, and of Parikshak et al. 2016 with its cortex statistics;
  autism and dup15q against controls.

  Part 2, the 26 GEO datasets (expression data). Gandal et al. 2022 modules
  mapped to the datasets' genes; module scores computed from the samples;
  delta_M estimated with its sampling variance removed. Verification: in
  labelled experiments (15 splits) in which the treated group is the
  held-out healthy half (whole-module rescue) or disease half (none), the
  separation of module rescue fractions is compared with the bound.

    python run_modules.py -> results/tables/v10_modules_cohorts.csv
                             results/tables/v10_modules_geo.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, DATA_RAW, TABDIR
from run_corpus import prepare, seed_of
from run_large_cohorts import bh_inverse, t_from_p
from sham2 import split_units

warnings.filterwarnings("ignore")
V10 = DATA_RAW / "v10"
Z80 = stats.norm.ppf(0.80)
MIN_GENES = 30
N_SPLITS = 15


def n_star(delta):
    """Units per group at which a scalar of effect delta is resolvable."""
    delta = np.asarray(delta, float)
    with np.errstate(divide="ignore"):
        return 3.0 * Z80 ** 2 / delta ** 2


def module_effect(d, kme):
    """delta_M and the module-score SD from gene effects d and memberships."""
    ok = np.isfinite(d) & np.isfinite(kme)
    d, kme = d[ok], kme[ok]
    s = np.sign(kme)
    s[s == 0] = 1.0
    a = np.abs(kme)
    k = len(d)
    var = (k + a.sum() ** 2 - (a ** 2).sum()) / k ** 2
    return float(np.mean(s * d) / np.sqrt(var)), k, float(a.mean())


def cohort_modules():
    rows = []
    # Gandal 2022: modules (Data 5) and whole-cortex statistics (Data 3)
    mod = pd.read_excel(V10 / "gandal2022" / "41586_2022_5377_MOESM7_ESM.xlsx",
                        sheet_name="Gene_Level").set_index("ensembl_gene_id")
    st = pd.read_excel(V10 / "gandal2022" / "41586_2022_5377_MOESM5_ESM.xlsx",
                       sheet_name="DEGene_Statistics").set_index(
        "ensembl_gene_id")
    meta = pd.read_excel(V10 / "gandal2022" / "41586_2022_5377_MOESM3_ESM.xlsx",
                         sheet_name="datMeta_datSeq")
    n_sub = meta.groupby("Diagnosis")["subject"].nunique()
    for label, diag in (("ASD", "ASD"), ("dup15q", "Dup15q")):
        v = 1.0 / n_sub[diag] + 1.0 / n_sub["CTL"]
        p = bh_inverse(pd.to_numeric(st[f"WholeCortex_{label}_FDR"],
                                     errors="coerce"))
        d = pd.Series(t_from_p(p, st[f"WholeCortex_{label}_logFC"]) *
                      np.sqrt(v), index=st.index)
        for m in sorted(mod["WGCNA_module"].dropna().unique()):
            if m.endswith("grey"):
                continue
            idx = mod.index[mod["WGCNA_module"] == m]
            num = m.split("_")[0][1:]
            kme_col = [c for c in mod.columns
                       if c.startswith(f"kME{num}_")][0]
            dM, k, mk = module_effect(d.reindex(idx).to_numpy(float),
                                      mod.loc[idx, kme_col].to_numpy(float))
            rows.append(dict(cohort="Gandal 2022", module=m, contrast=label,
                             genes=k, mean_kme=mk, delta_M=dM,
                             n_star=float(n_star(dM))))
    # Parikshak 2016: cortex statistics and modules (Table S2a)
    tab = pd.read_excel(V10 / "parikshak2016" /
                        "41586_2016_BFnature20612_MOESM114_ESM.xlsx",
                        sheet_name="TableS2a", header=1)
    mta = pd.read_excel(V10 / "parikshak2016" /
                        "41586_2016_BFnature20612_MOESM113_ESM.xlsx",
                        sheet_name="TableS1a")
    for label, col_use, fc, pv in (
            ("ASD", "ASD.vs.CTL..CTX", "log2(FC) ASD vs CTL",
             "P value, ASD vs CTL"),
            ("dup15q", "dup15q.vs.CTL..CTX", "log2(FC) dup15q vs CTL",
             "P value, dup15q vs CTL")):
        used = mta[mta[col_use].astype(str).str.upper().isin(
            ["1", "TRUE", "YES", "Y"])]
        case = (used["Detailed.Diagnosis"].astype(str).str.contains(
            "15q", case=False) if label == "dup15q"
            else used["ASD.CTL"] == "ASD")
        v = 1.0 / used.loc[case, "BrainID"].nunique() + \
            1.0 / used.loc[used["ASD.CTL"] == "CTL", "BrainID"].nunique()
        d = t_from_p(tab[pv], tab[fc]) * np.sqrt(v)
        for color in sorted(tab["WGCNA module color"].dropna().unique()):
            if color == "grey":
                continue
            sel = (tab["WGCNA module color"] == color).to_numpy()
            dM, k, mk = module_effect(np.asarray(d)[sel],
                                      tab.loc[sel, f"kME{color}"].to_numpy(float))
            lab = tab.loc[sel, "WGCNA Module Label"].iloc[0]
            rows.append(dict(cohort="Parikshak 2016",
                             module=f"CTX.M{lab}_{color}", contrast=label,
                             genes=k, mean_kme=mk, delta_M=dM,
                             n_star=float(n_star(dM))))
    return pd.DataFrame(rows)


def gandal_modules_entrez():
    mod = pd.read_excel(V10 / "gandal2022" / "41586_2022_5377_MOESM7_ESM.xlsx",
                        sheet_name="Gene_Level")
    bm = pd.read_csv(V10 / "biomart" / "human_genes.tsv", sep="\t", dtype=str)
    e2g = bm.dropna(subset=["NCBI gene (formerly Entrezgene) ID"]) \
        .drop_duplicates("Gene stable ID").set_index("Gene stable ID")[
        "NCBI gene (formerly Entrezgene) ID"]
    mod["entrez"] = mod["ensembl_gene_id"].map(e2g)
    mod = mod.dropna(subset=["entrez"])
    mod = mod[~mod["WGCNA_module"].str.endswith("grey")]
    return {m: set(s["entrez"]) for m, s in mod.groupby("WGCNA_module")}


def module_scores(X, genes, modules, ref):
    """Module scores of every sample: genes z-scored with the reference
    samples' mean and SD, averaged within each module."""
    mu = X[:, ref].mean(1, keepdims=True)
    sd = X[:, ref].std(1, ddof=1, keepdims=True)
    ok = (sd[:, 0] > 0)
    Z = np.where(ok[:, None], (X - mu) / np.where(sd > 0, sd, 1.0), np.nan)
    out = {}
    for m, gs in modules.items():
        sel = np.array([g in gs for g in genes]) & ok
        if sel.sum() >= MIN_GENES:
            out[m] = np.nanmean(Z[sel], axis=0)
    return out


def auc(pos, neg):
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (
        len(pos) * len(neg))


def geo_modules():
    modules = gandal_modules_entrez()
    corpus = pd.read_csv(TABDIR / "v3_ndd_corpus.csv")
    cat = pd.read_csv(TABDIR / "v3_ndd_categories.csv").set_index("gse")
    rows = []
    for gse in corpus["gse"]:
        path = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
        z = np.load(path, allow_pickle=False)
        lx, st, nH, nD = prepare(path)
        # prepare() filters genes; keep the matching gene identifiers
        counts = z["counts"].astype(float)
        lib = counts.sum(0)
        keep = ((counts / lib * 1e6) >= 1).sum(1) >= min(nH, nD)
        genes = list(z["genes"].astype(str)[keep])
        X = lx.to_numpy(float)
        arm = st["arm"].to_numpy()
        allref = np.arange(X.shape[1])
        sc = module_scores(X, genes, modules, allref)
        # full-data module effect, its sampling variance removed
        est = {}
        for m, s in sc.items():
            h, d = s[arm == "H"], s[arm == "D"]
            sp = np.sqrt(((h - h.mean()) ** 2).sum() + ((d - d.mean()) ** 2)
                         .sum()) / np.sqrt(len(h) + len(d) - 2)
            x = (d.mean() - h.mean()) / sp
            v = 1.0 / len(h) + 1.0 / len(d)
            est[m] = np.sign(x) * np.sqrt(max(x * x - v, 0.0))
        # labelled experiments: whole-module rescue or none
        rng = np.random.default_rng(seed_of(gse) + 77)
        pos, neg, m_half = {m: [] for m in sc}, {m: [] for m in sc}, None
        cols = list(lx.columns)
        for _ in range(N_SPLITS):
            sp_ = split_units(st, rng)
            if sp_ is None:
                break
            H1, H2, D1, D2 = ([cols.index(c) for c in part] for part in sp_)
            m_half = len(H1)
            ref = np.array(H1 + D1)
            s_ref = module_scores(X, genes, modules, ref)
            for m, s in s_ref.items():
                if m not in pos:
                    continue
                h, d = s[H1].mean(), s[D1].mean()
                if abs(d - h) < 1e-12:
                    continue
                pos[m].append((d - s[H2].mean()) / (d - h))
                neg[m].append((d - s[D2].mean()) / (d - h))
        for m in sc:
            if len(pos[m]) < 5:
                continue
            bound = float(stats.norm.cdf(abs(est[m]) * np.sqrt(m_half / 3.0)))
            rows.append(dict(gse=gse, category=cat.loc[gse, "category"],
                             module=m, delta_M=float(est[m]),
                             n_star=float(n_star(est[m])), m_half=m_half,
                             auc_labelled=float(auc(np.array(pos[m]),
                                                    np.array(neg[m]))),
                             bound=bound))
        print(f"  {gse}: {len(sc)} modules", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    c = cohort_modules()
    c.to_csv(TABDIR / "v10_modules_cohorts.csv", index=False)
    for (coh, con), s in c.groupby(["cohort", "contrast"]):
        s = s.assign(a=s["delta_M"].abs()).sort_values("a", ascending=False)
        print(f"== {coh} {con}: modules {len(s)}, median n* "
              f"{s['n_star'].median():.1f}; top 6:")
        print(s.head(6)[["module", "genes", "mean_kme", "delta_M",
                         "n_star"]].to_string(index=False,
                                              float_format=lambda v: f"{v:.2f}"))
    g = geo_modules()
    g.to_csv(TABDIR / "v10_modules_geo.csv", index=False)
    g["gap"] = g["auc_labelled"] - g["bound"]
    print(g.groupby("category")[["auc_labelled", "bound", "gap"]].mean()
          .round(3).to_string())
    print(f"mean |AUC - bound| over modules: {g['gap'].abs().mean():.3f}; "
          f"mean gap {g['gap'].mean():+.3f}")
