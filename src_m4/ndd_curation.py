"""Manual curation of the NDD corpus, recorded as data.

build_ndd_corpus.py applies the automatic design rule to every GEO series the
NDD query returned. The query matches gene symbols that also appear in
cancer and other literatures (PTEN, NF1, TCF4) and the rule accepts any clean
two-group contrast, so each included series was read (title, summary, sample
source and characteristics) and kept only if its contrast is a
neurodevelopmental disorder, or a gene or copy-number variant that causes
one, in human neural cells or tissue or in the pluripotent cells used to
model them. Each decision and its reason is listed below and written to
results/tables/ndd_corpus_curation.csv.

Run:  python ndd_curation.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DATA_PROC, LOGS, TABDIR

# gse: (disorder, model, decision, reason)
CURATION = {
    "GSE135131": ("15q13.3 microdeletion (CHRNA7)", "induced neurons", "include", ""),
    "GSE133615": ("16p11.2 deletion", "induced neurons", "include",
                  "several samples per individual; halves may share individuals"),
    "GSE46562": ("22q11.2 deletion", "iPSC-derived neurons", "include", ""),
    "GSE208574": ("16p13.11 deletion", "iPSC-derived neurons", "include", ""),
    "GSE236761": ("Autism spectrum disorder", "post-mortem cortex (BA19)", "include", ""),
    "GSE180185": ("SETBP1 haploinsufficiency", "hESC-derived neural cells", "include", ""),
    "GSE222259": ("SCN2A-related disorder", "induced neurons", "include", ""),
    "GSE211154": ("Autism spectrum disorder", "post-mortem Purkinje neurons", "include", ""),
    "GSE125020": ("Autism spectrum disorder", "iPSC-derived neurons", "include", ""),
    "GSE142670": ("Autism spectrum disorder", "iPSC-derived neural progenitors", "include", ""),
    "GSE102741": ("Autism spectrum disorder", "post-mortem cortex (DLPFC)", "include", ""),
    "GSE190053": ("Down syndrome", "neuroepithelial stem cells", "include", ""),
    "GSE107878": ("DLGAP2 (autism gene) knockout", "iPSCs", "include", ""),
    "GSE117248": ("Fragile X syndrome", "hPSC-derived neurons", "include", ""),
    "GSE245515": ("KDM5 (intellectual disability gene) knockout", "glutamatergic neurons", "include", ""),
    "GSE246135": ("U2AF2-related NDD", "hPSCs", "include", ""),
    "GSE199910": ("CASK-related disorder", "hESC-derived cortical neurons", "include", ""),
    "GSE115867": ("CHMP1A microcephaly", "iPSC-derived neural cells", "include", ""),
    "GSE203647": ("Neurofibromatosis type 1", "iPSC-derived microglia", "include", ""),
    "GSE189121": ("Pitt-Hopkins syndrome", "iPSC-derived neurons", "include",
                  "same study as GSE159859 and GSE159392"),
    "GSE159859": ("Pitt-Hopkins syndrome", "iPSC-derived neural progenitors", "include",
                  "same study as GSE189121 and GSE159392"),
    "GSE159392": ("Pitt-Hopkins syndrome", "iPSC-derived neural progenitors", "include",
                  "same study as GSE189121 and GSE159859"),
    "GSE174043": ("Prader-Willi locus (15q11-q13 lncRNA)", "iPSCs", "include", ""),
    "GSE135384": ("NUDT21 (intellectual disability CNV gene)", "hESC-derived excitatory neurons", "include", ""),
    "GSE244091": ("Tuberous sclerosis complex (TSC2)", "iPSC-derived neural cells", "include", ""),
    "GSE195505": ("Williams syndrome", "cortical organoids", "include", ""),
    # excluded
    "GSE172199": ("DLG2 knockout", "hESC-derived neurons", "exclude",
                  "four differentiation stages pooled within each arm"),
    "GSE142716": ("Rett syndrome (MECP2)", "HEK293T", "exclude", "non-neural cell line"),
    "GSE246263": ("Christianson syndrome (SLC9A6)", "HAP1", "exclude", "non-neural cell line"),
    "GSE237022": ("Arboleda-Tham syndrome (KAT6A)", "fibroblasts", "exclude", "non-neural cells"),
    "GSE119828": ("Cornelia de Lange (NIPBL)", "haematopoietic cells", "exclude", "non-neural cells"),
    "GSE151282": ("Down syndrome", "blood cells", "exclude", "non-neural cells"),
    "GSE113524": ("Alzheimer's disease", "post-mortem brain", "exclude", "not a neurodevelopmental disorder"),
    "GSE263180": ("Schizophrenia", "blood leukocytes", "exclude", "not a neurodevelopmental disorder"),
    "GSE63734": ("Schizophrenia", "iPSC-derived cells", "exclude", "not a neurodevelopmental disorder"),
    "GSE63738": ("Schizophrenia", "iPSC-derived cells", "exclude", "not a neurodevelopmental disorder"),
    "GSE234795": ("Bipolar disorder", "iPSC-derived cells", "exclude", "not a neurodevelopmental disorder"),
    "GSE233895": ("Huntington's disease", "brain organoids", "exclude", "not a neurodevelopmental disorder"),
    "GSE267250": ("Nutritional risk", "blood", "exclude", "not a neurodevelopmental disorder"),
    "GSE76129": ("ZNF599 knockout", "cell line", "exclude", "not a neurodevelopmental disorder"),
}
TREATMENT = ["GSE86457", "GSE127880", "GSE203522", "GSE144639", "GSE114510",
             "GSE201770", "GSE246886"]

# kept series whose contrast is an autism diagnosis without a named genetic
# cause; every other kept series is a genetic neurodevelopmental condition
# (single gene, copy-number variant or aneuploidy)
IDIOPATHIC_AUTISM = {"GSE236761", "GSE211154", "GSE125020", "GSE142670",
                     "GSE102741"}


def main():
    flow = pd.read_csv(LOGS / "ndd_corpus_flow.csv")
    inc = flow[flow["status"] == "included"].copy()
    rows = []
    for _, r in inc.iterrows():
        g = r["gse"]
        if g in CURATION:
            dis, model, dec, why = CURATION[g]
        elif g in TREATMENT:
            dis, model, dec, why = ("", "", "exclude",
                                    "contrast is a treatment, not the disorder")
        else:
            dis, model, dec, why = ("", "", "exclude",
                                    "not a neurodevelopmental disorder "
                                    "(query matched a gene symbol or term "
                                    "used in another field)")
        cat = ("" if dec != "include" else
               "idiopathic autism" if g in IDIOPATHIC_AUTISM else
               "genetic condition")
        rows.append(dict(gse=g, decision=dec, category=cat, disorder=dis,
                         model=model,
                         contrast=f"{r['control']} vs {r['case']}",
                         n_H=int(r["n_H"]), n_D=int(r["n_D"]), reason=why,
                         title=r["title"]))
    cur = pd.DataFrame(rows).sort_values(["decision", "disorder"],
                                         ascending=[False, True])

    # sample overlap: a GSM may belong to several series
    gsms = {}
    for g in cur.loc[cur["decision"] == "include", "gse"]:
        gsms[g] = set(np.load(DATA_PROC / "ndd_corpus" / f"{g}.npz")["cols"])
    general = {p.stem: set(np.load(p)["cols"])
               for p in (DATA_PROC / "corpus").glob("GSE*.npz")}
    over = []
    keys = sorted(gsms)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if gsms[a] & gsms[b]:
                over.append(f"{a}~{b}:{len(gsms[a] & gsms[b])}")
    cur["shares_samples_with_general_corpus"] = [
        ",".join(k for k, s in general.items() if gsms.get(g, set()) & s)
        if g in gsms else "" for g in cur["gse"]]
    cur.to_csv(TABDIR / "ndd_corpus_curation.csv", index=False)
    k = cur["decision"].eq("include")
    print(f"{len(cur)} series passed the design rule; {k.sum()} kept, "
          f"{(~k).sum()} excluded")
    print(cur.loc[~k, "reason"].value_counts().to_string())
    print("\nkept, by disorder:")
    print(cur.loc[k, "disorder"].value_counts().to_string())
    print("\noverlapping samples among kept NDD series:", over or "none")
    print("kept series sharing samples with the general corpus:",
          int((cur.loc[k, "shares_samples_with_general_corpus"] != "").sum()))
    print(f"\nwritten -> {TABDIR / 'ndd_corpus_curation.csv'}")


if __name__ == "__main__":
    main()
