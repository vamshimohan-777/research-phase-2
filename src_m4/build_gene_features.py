"""Gene properties for the gene-level model of rescue (analysis plan v10,
section 2.3), for human and mouse genes.

Groups, fixed in the plan (sources and versions in logs/v10_downloads.json):

  G1 architecture   genomic span, longest-transcript length, exon count of
                    that transcript, number of transcripts (GENCODE basic,
                    human v46 / mouse vM35, each species its own), gene GC
                    content (Ensembl BioMart)
  G2 constraint     gnomAD v2.1.1 LOEUF and pLI; Gene2Phenotype DD panel gene
                    (definitive, strong or moderate; deviation 5); ClinGen
                    haploinsufficiency score (3, 2, 1, else 0)
  G3 autism genetics SFARI Gene score (1 -> 3, 2 -> 2, 3 -> 1, none -> 0)
                    and syndromic flag
  G4 regulation     FMRP CLIP targets (Darnell 2011) and MeCP2-repressed genes
                    (Gabel 2015 Table 3; deviation 1); CHD8 promoter targets
                    shared by human neural stem cells and brain (Cotney 2015
                    Supplementary Data 1)
  G5 synapse        SynGO 1.3: any annotation, presynaptic, postsynaptic
  G6 cell type      share of expression in excitatory and inhibitory
                    neurons, astrocytes, oligodendrocyte lineage, microglia
                    and vascular cells, and overall level, from the Allen
                    mouse cortex and hippocampus SMART-seq trimmed means
                    (clusters averaged within class; deviation 2)

Properties defined on one species reach the other through one-to-one
orthologs (Ensembl BioMart). Missing values stay missing (the model handles
them).

    python build_gene_features.py -> results/tables/v10_gene_features_human.csv.gz
                                     results/tables/v10_gene_features_mouse.csv.gz
"""
from __future__ import annotations

import gzip
import io
import re
import zipfile
from collections import defaultdict

import numpy as np
import openpyxl
import pandas as pd

from config import DATA_RAW, TABDIR

V10 = DATA_RAW / "v10"
ANNOT = DATA_RAW / "annot"

G1 = ["log_span", "log_tx_len", "exon_n", "n_tx", "gc"]
G2 = ["loeuf", "pli", "g2p_ndd", "clingen_hi"]
G3 = ["sfari_score", "sfari_synd"]
G4 = ["fmrp_target", "mecp2_repressed", "chd8_target"]
G5 = ["syngo_any", "syngo_pre", "syngo_post"]
G6 = ["spec_exc", "spec_inh", "spec_astro", "spec_oligo", "spec_micro",
      "spec_vasc", "brain_expr"]
GROUPS = {"G1_architecture": G1, "G2_constraint": G2,
          "G3_autism_genetics": G3, "G4_regulation": G4, "G5_synapse": G5,
          "G6_cell_type": G6}


def gencode(path):
    """Per gene: span, longest transcript length and its exon count, number
    of transcripts."""
    genes, tx_len, tx_ex, tx_gene = {}, defaultdict(int), defaultdict(int), {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            kind = f[2]
            if kind not in ("gene", "exon"):
                continue
            attr = f[8]
            gid = re.search(r'gene_id "([^".]+)', attr).group(1)
            if kind == "gene":
                genes[gid] = dict(
                    symbol=re.search(r'gene_name "([^"]+)"', attr).group(1),
                    gene_type=re.search(r'gene_type "([^"]+)"', attr).group(1),
                    chrom=f[0], span=int(f[4]) - int(f[3]) + 1)
            else:
                tid = re.search(r'transcript_id "([^".]+)', attr).group(1)
                tx_len[tid] += int(f[4]) - int(f[3]) + 1
                tx_ex[tid] += 1
                tx_gene[tid] = gid
    per = defaultdict(list)
    for tid, g in tx_gene.items():
        per[g].append((tx_len[tid], tx_ex[tid]))
    rows = []
    for gid, d in genes.items():
        txs = per.get(gid, [])
        if txs:
            longest = max(txs)
            d.update(tx_len=longest[0], exon_n=longest[1], n_tx=len(txs))
        rows.append(dict(ensembl=gid, **d))
    df = pd.DataFrame(rows).set_index("ensembl")
    df["log_span"] = np.log10(df["span"])
    df["log_tx_len"] = np.log10(df["tx_len"])
    return df


def biomart(path):
    b = pd.read_csv(path, sep="\t", dtype=str)
    b.columns = ["ensembl", "symbol_bm", "biotype", "chrom_bm", "start", "end",
                 "gc", "transcript_count", "entrez"]
    gc = b.drop_duplicates("ensembl").set_index("ensembl")["gc"].astype(float)
    ent = b.dropna(subset=["entrez"]).groupby("ensembl")["entrez"].first()
    sym = b.dropna(subset=["symbol_bm"]).drop_duplicates("ensembl") \
        .set_index("ensembl")["symbol_bm"]
    ent2ens = b.dropna(subset=["entrez"]).drop_duplicates("entrez") \
        .set_index("entrez")["ensembl"]
    sym2ens = b.dropna(subset=["symbol_bm"]).drop_duplicates("symbol_bm") \
        .set_index("symbol_bm")["ensembl"]
    return gc, ent, sym, ent2ens, sym2ens


def orthologs():
    o = pd.read_csv(V10 / "biomart" / "mouse_human_orthologs.tsv", sep="\t",
                    dtype=str)
    o.columns = ["mouse", "human", "human_symbol", "type", "pid"]
    o = o[o["type"] == "ortholog_one2one"].dropna(subset=["human"])
    return o.drop_duplicates("mouse").set_index("mouse")["human"]


def xlsx_rows(path, sheet, header_row):
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))
    hdr = [str(c) if c is not None else f"col{i}"
           for i, c in enumerate(rows[header_row])]
    return pd.DataFrame(rows[header_row + 1:], columns=hdr)


def cell_types(sym2ens_mouse):
    tm = pd.read_csv(V10 / "allen_ctx_hpf_smartseq" / "trimmed_means.csv",
                     index_col=0)
    meta = pd.read_csv(V10 / "allen_ctx_hpf_smartseq" / "metadata.csv",
                       usecols=["cluster_label", "subclass_label",
                                "class_label"]).drop_duplicates("cluster_label")
    lin = tm.copy()
    if float(np.nanmax(tm.to_numpy())) < 50:      # stored as log2(CPM + 1)
        lin = np.power(2.0, tm) - 1.0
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
    means = {}
    for c in ("spec_exc", "spec_inh", "spec_astro", "spec_oligo",
              "spec_micro", "spec_vasc"):
        cols = [k for k, v in cls.items() if v == c and k in lin.columns]
        means[c] = lin[cols].mean(axis=1)
    m = pd.DataFrame(means)
    tot = m.sum(axis=1)
    spec = m.div(tot.where(tot > 0), axis=0)
    spec["brain_expr"] = np.log2(1.0 + m.mean(axis=1))
    spec["ensembl"] = spec.index.map(sym2ens_mouse)
    return spec.dropna(subset=["ensembl"]).drop_duplicates("ensembl") \
        .set_index("ensembl")


def build():
    hum = gencode(V10 / "gencode" / "gencode.v46.basic.annotation.gtf.gz")
    mou = gencode(V10 / "gencode" / "gencode.vM35.basic.annotation.gtf.gz")
    gc_h, ent_h, sym_h, ent2ens_h, sym2ens_h = biomart(
        V10 / "biomart" / "human_genes.tsv")
    gc_m, ent_m, sym_m, ent2ens_m, sym2ens_m = biomart(
        V10 / "biomart" / "mouse_genes.tsv")
    m2h = orthologs()
    h2m = pd.Series(m2h.index, index=m2h.values)
    h2m = h2m[~h2m.index.duplicated()]
    hum["gc"] = gc_h.reindex(hum.index)
    mou["gc"] = gc_m.reindex(mou.index)
    hum["entrez"] = ent_h.reindex(hum.index)
    mou["entrez"] = ent_m.reindex(mou.index)

    # G2 (human)
    gn = pd.read_csv(ANNOT / "gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz",
                     sep="\t", compression="gzip",
                     usecols=["gene_id", "oe_lof_upper", "pLI"])
    gn = gn.dropna(subset=["gene_id"]).drop_duplicates("gene_id") \
        .set_index("gene_id")
    hum["loeuf"] = gn["oe_lof_upper"].reindex(hum.index)
    hum["pli"] = gn["pLI"].reindex(hum.index)
    g2p = pd.read_csv(V10 / "gene2phenotype" / "G2P_DD.csv", dtype=str)
    ok = g2p["confidence"].isin(["definitive", "strong", "moderate"])
    g2p_genes = {sym2ens_h.get(s) for s in g2p.loc[ok, "gene symbol"]}
    hum["g2p_ndd"] = hum.index.isin(g2p_genes).astype(float)
    cg = pd.read_csv(V10 / "clingen" / "ClinGen_gene_curation_list_GRCh38.tsv",
                     sep="\t", skiprows=5, dtype=str)
    hi = pd.to_numeric(cg["Haploinsufficiency Score"], errors="coerce")
    hi = hi.where(hi.isin([0, 1, 2, 3]), 0.0)
    cg_ens = cg["Gene ID"].map(ent2ens_h)
    hi_map = pd.Series(hi.to_numpy(), index=cg_ens).dropna()
    hi_map = hi_map[~hi_map.index.duplicated()]
    hum["clingen_hi"] = hi_map.reindex(hum.index).fillna(0.0)
    # G3 (human)
    sf = pd.read_csv(ANNOT / "sfari_genes.csv")
    sf = sf.dropna(subset=["ensembl-id"]).drop_duplicates("ensembl-id") \
        .set_index("ensembl-id")
    score = pd.to_numeric(sf["gene-score"], errors="coerce").map(
        {1.0: 3.0, 2.0: 2.0, 3.0: 1.0})
    hum["sfari_score"] = score.reindex(hum.index).fillna(0.0)
    hum["sfari_synd"] = pd.to_numeric(sf["syndromic"], errors="coerce") \
        .reindex(hum.index).fillna(0.0)
    # G4: FMRP and MeCP2 (mouse, Gabel 2015), CHD8 (human, Cotney 2015)
    gb = xlsx_rows(V10 / "gabel2015" / "41586_2015_BFnature14319_MOESM44_ESM.xlsx",
                   "Supplemental_Table_3", 1)
    gb_ens = gb["ENTREZ_GeneID"].astype(str).map(ent2ens_m)
    truthy = lambda s: s.astype(str).str.upper().eq("TRUE")        # noqa: E731
    for col, name in (("FMRP_targets_Darnell_et_al", "fmrp_target"),
                      ("MeCP2-repressed", "mecp2_repressed")):
        flag = pd.Series(truthy(gb[col]).to_numpy(float), index=gb_ens)
        flag = flag[flag.index.notna()]
        flag = flag.groupby(level=0).max()
        mou[name] = flag.reindex(mou.index)              # NaN: not assessed
    ct = xlsx_rows(V10 / "cotney2015" / "41467_2015_BFncomms7404_MOESM1023_ESM.xlsx",
                   "hNSC+human_brain_Chd8_prom", 0)
    chd8 = {sym2ens_h.get(s) for s in ct["Gene"].astype(str)}
    hum["chd8_target"] = hum.index.isin(chd8).astype(float)
    # G5 (human)
    z = zipfile.ZipFile(V10 / "syngo" / "syngo1.3_complete_data.zip")
    sg = pd.read_excel(io.BytesIO(z.read("genes.xlsx")))
    sa = pd.read_excel(io.BytesIO(z.read("annotations.xlsx")))
    hum["syngo_any"] = hum.index.isin(set(sg["ensembl_id"].dropna())) \
        .astype(float)
    cc = sa[sa["go_domain"] == "CC"]
    pre = re.compile(r"presyn|synaptic vesicle|active zone", re.I)
    post = re.compile(r"postsyn", re.I)
    sym_pre = set(cc.loc[cc["go_name"].str.contains(pre), "hgnc_symbol"])
    sym_post = set(cc.loc[cc["go_name"].str.contains(post), "hgnc_symbol"])
    hum["syngo_pre"] = hum["symbol"].isin(sym_pre).astype(float)
    hum["syngo_post"] = hum["symbol"].isin(sym_post).astype(float)
    # G6 (mouse)
    spec = cell_types(sym2ens_m)
    for c in G6:
        mou[c] = spec[c].reindex(mou.index)

    # transfer across species through one-to-one orthologs
    mou["human_ensembl"] = m2h.reindex(mou.index)
    for c in G2 + G3 + ["chd8_target"] + G5:
        mou[c] = hum[c].reindex(mou["human_ensembl"]).to_numpy()
    hum["mouse_ensembl"] = h2m.reindex(hum.index)
    for c in ["fmrp_target", "mecp2_repressed"] + G6:
        hum[c] = mou[c].reindex(hum["mouse_ensembl"]).to_numpy()
    keep = ["symbol", "entrez", "gene_type", "chrom"] + G1 + G2 + G3 + G4 + \
        G5 + G6
    return hum[keep + ["mouse_ensembl"]], mou[keep + ["human_ensembl"]]


if __name__ == "__main__":
    hum, mou = build()
    hum.to_csv(TABDIR / "v10_gene_features_human.csv.gz")
    mou.to_csv(TABDIR / "v10_gene_features_mouse.csv.gz")
    for name, df in (("human", hum), ("mouse", mou)):
        pc = df[df["gene_type"] == "protein_coding"]
        print(f"{name}: {len(df)} genes, {len(pc)} protein-coding")
        cov = pc[sum(GROUPS.values(), [])].notna().mean().round(3)
        print(cov.to_string())
        print(pc[["fmrp_target", "mecp2_repressed", "chd8_target",
                  "syngo_any", "g2p_ndd", "sfari_score"]].gt(0).sum().to_string())
