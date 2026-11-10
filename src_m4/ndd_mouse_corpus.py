"""The mouse labelled corpus (analysis plan v10, section 2.5; amendment 1, N8):
mutant against wild-type brain tissue from mouse models of neurodevelopmental
conditions, one contrast per series, tissue, age and sex (sexes pooled where
a sex has fewer than 4 animals per group; at most 4 contrasts per series, the
largest strata first), 4 or more animals per group, gene-level counts (raw, or
DESeq-normalised counts rounded to integers). Libraries of one animal are
summed. Built from the count files of batch C2 (fetch_v10_mouse.py) and the
sample annotations read during the screen (logs/v10_mouse_screen.json).

Each contrast is written as data/processed/mouse_corpus/<GSE>_<label>.npz in
the format of the human corpus (counts, genes, cols, arm), and the curation of
every screened candidate to results/tables/v10_mouse_curation.csv.

    python ndd_mouse_corpus.py
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_PROC, DATA_RAW, LOGS, TABDIR

RAW = DATA_RAW / "v10_mouse"
OUT = DATA_PROC / "mouse_corpus"
MIN_N = 4
MAX_CONTRASTS = 4


# ---------------------------------------------------------------- readers
def _open(path):
    return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace") \
        if str(path).endswith(".gz") else open(path, encoding="utf-8-sig",
                                               errors="replace")


def read_table(path, sep="\t", skip=0, index=0, drop=(), quote=True):
    """Genes x samples; the index is the first column unless index names
    another; drop lists annotation columns."""
    if str(path).endswith(".xlsx"):
        df = pd.read_excel(path)
    else:
        with _open(path) as fh:
            df = pd.read_csv(fh, sep=sep, skiprows=skip, low_memory=False,
                             quoting=0 if quote else 3)
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    # a header one field short of the rows makes pandas index by the first
    # column itself; only otherwise is the index column set here
    if isinstance(index, str):
        df = df.set_index(index)
    elif isinstance(df.index, pd.RangeIndex):
        df = df.set_index(df.columns[index])
    df = df.drop(columns=[c for c in drop if c in df.columns])
    df.index = df.index.astype(str).str.strip('"')
    num = df.apply(pd.to_numeric, errors="coerce")
    keep = num.notna().mean() > 0.9
    return num.loc[:, keep]


def read_shifted(path):
    """A table whose header carries two empty leading fields for one gene
    column (GSE156891)."""
    with _open(path) as fh:
        names = fh.readline().rstrip(chr(13) + chr(10)).split(chr(9))
    names = [n for n in names if n.strip()]
    with _open(path) as fh:
        df = pd.read_csv(fh, sep=chr(9), skiprows=1, header=None)
    df.columns = ["gene"] + names
    return df.set_index("gene").apply(pd.to_numeric, errors="coerce")


def read_gct(path):
    with _open(path) as fh:
        df = pd.read_csv(fh, sep="\t", skiprows=2)
    df = df.set_index("Name").drop(columns=["Description"])
    df.index = df.index.astype(str)
    return df


# ------------------------------------------------------------ annotations
def screen_samples():
    s = json.loads((LOGS / "v10_mouse_screen.json").read_text(
        encoding="utf-8"))["series"]
    return {x["gse"]: x.get("samples", []) for x in s}


def by_title(samples, pattern):
    """Sample annotations keyed by the group of pattern found in the title."""
    out = {}
    for d in samples:
        m = re.search(pattern, d["title"])
        if m:
            out[m.group(1)] = d
    return out


# ------------------------------------------------------------ the specs
# Each spec gives the file, how to read it, and a function that turns the
# table's columns into annotations (tissue, age, sex, genotype, unit); the
# contrasts are then every tissue x age x sex stratum with both genotypes.
def _parse(regex, names):
    """Column annotations from a regex with named groups."""
    def f(cols, _samples):
        out = {}
        for c in cols:
            m = re.search(regex, c)
            if m:
                d = {k: v for k, v in m.groupdict().items() if v is not None}
                d.update({k: v for k, v in names.items() if k not in d})
                out[c] = d
        return out
    return f


def _via_titles(col_key, title_key, fields):
    """Column annotations from GEO sample characteristics, matched through
    keys taken from the column name and the sample title."""
    def f(cols, samples):
        ann = by_title(samples, title_key)
        out = {}
        for c in cols:
            m = re.search(col_key, c)
            if m and m.group(1) in ann:
                d = ann[m.group(1)]
                out[c] = {k: (fn(d) if callable(fn) else d.get(fn, ""))
                          for k, fn in fields.items()}
                out[c].setdefault("unit", c)
        return out
    return f


WT = {"WT", "wt", "Wildtype", "wildtype", "wild type", "Wild-type", "+/+",
      "Control", "control", "CTRL", "euploid", "GF"}

SPECS = {
    "GSE109596": dict(gene="Foxp2", file="GSE109596_Medvedeva_counts.txt.gz",
                      read=dict(), ann=_via_titles(
                          r"^(\S+)$", r"^(\S+)$",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype/variation", "").startswith("wild")
                              else "MUT", tissue="tissue", age="age",
                              keep=lambda d: d.get("bactrap sample") ==
                              "Input"))),
    "GSE113754": dict(gene="Shank3", file="GSE113754_RNASeq_S3_WT_SD5_HC5_Counts.txt.gz",
                      read=dict(drop=("Length",)),
                      ann=_parse(r"^(?P<genotype>S3|WT)HC5_(?P<unit>\d+)",
                                 dict(tissue="PFC", age="adult"))),
    "GSE114064": dict(gene="Fmr1", file="GSE114064_All_Gene_Counts.txt.gz",
                      # gene counts are filled for the exon columns only
                      read=dict(), ann=_via_titles(
                          r"^(PD\d+_BC\d+)_exon$", r"^(PD\d+_BC\d+)_RNASeq",
                          dict(genotype=lambda d: "MUT" if d.get(
                              "genotype", "").startswith("Fmr1") else "WT",
                              tissue=lambda d: "cortex", age=lambda d: "adult",
                              keep=lambda d: d.get("molecule") ==
                              "Total RNA"))),
    "GSE139524": dict(gene="Snord116", file="GSE139524_CountKallisto_Mouse_Annotation_Coding_Noncoding_RemovedDupGids_ForDESeq2_Annotation_FinalVersion.txt.gz",
                      read=dict(index="ensembl_gene_id",
                                drop=("mgi_symbol", "description")),
                      ann=_via_titles(
                          r"^(\d+_S\d+)$", r"^(\d+_S\d+)$",
                          dict(genotype=lambda d: "MUT" if "mutant" in d.get(
                              "genotype", "") else "WT",
                              tissue="tissue", age="group"))),
    "GSE140054": dict(gene="Mecp2", file="GSE140054_AllTissueFeatureCounts.txt.gz",
                      read=dict(), ann=_via_titles(
                          r"^([CD]\d+)$", r"^(?:Cortex|Dorsal Striatum) ([CD]\d+)",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "Control" else "MUT",
                              tissue="tissue", sex="sex"))),
    "GSE144046": dict(gene="Cul3", file="GSE144046_Cul3_KD_autism_mice_study_counts.txt.gz",
                      read=dict(), ann=_via_titles(
                          r"^(\S+)$", r"\[(\S+)\]",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype/variation") == "wild type" else "MUT",
                              tissue="tissue",
                              age=lambda d: d["title"].split("_")[0]))),
    "GSE155424": dict(gene="Zbtb16", file="GSE155424_Zbtb16ko_Raw_Counts.txt.gz",
                      read=dict(), ann=_parse(r"^(?P<genotype>KO|WT)(?P<unit>\d+)$",
                                              dict(tissue="PFC", age="adult"))),
    "GSE156891": dict(gene="Tsc1", file="GSE156891_Raw_gene_counts_matrix.txt.gz",
                      shifted=True, ann=_via_titles(
                          r"^(DG\d+)$", r"^(DG\d+):",
                          dict(genotype=lambda d: "MUT" if "CKO" in d.get(
                              "genotype", "") else "WT", tissue="tissue",
                              age="age"))),
    "GSE165872": dict(gene="Fmr1", file="GSE165872_total.counts.raw.csv.gz",
                      read=dict(sep=","), ann=_via_titles(
                          r"^(T\d+)$", r"^(T\d+),",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "WT" else "MUT",
                              tissue="tissue"))),
    "GSE168211": dict(gene="Shank2", file="GSE168211_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^Shank2-(?P<age>\d+W)-(?P<genotype>HT|WT|KO)(?P<unit>\d+)",
                          dict(tissue="mPFC"))),
    "GSE171325": dict(gene="Myt1l", file="GSE171325_mouse_bulk_raw_counts.tsv.gz",
                      read=dict(drop=("gene_name", "chr", "start", "end",
                                      "strand", "Length_exons",
                                      "Length_fullGene")),
                      ann=_parse(r"^(?P<age>[^_]+)_(?P<genotype>WT|HET|HOM)_"
                                 r"(?P<unit>\d+)_rep\d+$",
                                 dict(tissue="cortex"))),
    "GSE185607": dict(gene="Myt1l", file="GSE185607_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^(?P<age>P\d+)_(?P<genotype>HT|WT)(?P<unit>\d+)_",
                          dict(tissue="whole brain"))),
    "GSE200439": dict(gene="Shank2", file="GSE200439_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^Shank2_(?P<tissue>[A-Z]+)_(?P<genotype>HT|WT|KO)"
                          r"(?P<unit>\d+)$", dict(age="13 week"))),
    "GSE201621": dict(gene="Shank3", file="GSE201621_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^Conv_(?P<tissue>[A-Za-z]+)_(?P<genotype>HT|WT|KI)"
                          r"(?P<unit>\d+)$", dict(age="13 week"))),
    "GSE203214": dict(gene="Arid1b", file="GSE203214_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^Arid1b_P3_(?P<genotype>HT|WT)(?P<unit>\d+)$",
                          dict(tissue="whole brain", age="P3"))),
    "GSE203249": dict(gene="Arid1b", file="GSE203249_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^Arid1b_P10_(?P<genotype>HT|WT)(?P<unit>\d+)$",
                          dict(tissue="PFC", age="P10"))),
    "GSE206714": dict(gene="Myt1l", file="GSE206714_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^(?P<tissue>Ctx|Hip|Str)_(?P<genotype>HT|WT)\d+_"
                          r"(?P<unit>.+)$", dict(age="P56"))),
    "GSE213354": dict(gene="Adnp", file="GSE213354_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^AD-(?P<genotype>HT|WT)(?P<unit>\d+)-",
                          dict(tissue="hippocampus", age="4 months"))),
    "GSE213500": dict(gene="Ts65Dn", file="GSE213500_Ts65Dn_HTSeqCounts_matrix.txt.gz",
                      read=dict(), ann=_parse(
                          r"^(?P<genotype>wt|Ts65Dn)_(?P<tissue>EntCortex|hippo)_"
                          r"(?P<unit>\d+)$", dict(age="adult"))),
    "GSE213502": dict(gene="Ts66Yah", file="GSE213502_Ts66Yah_HTSeqCounts_matrix.txt.gz",
                      read=dict(), ann=_parse(
                          r"^(?P<genotype>wt|Ts66Yah)_(?P<tissue>EntCortex|hippo)_"
                          r"(?P<unit>\d+)$", dict(age="adult"))),
    "GSE221378": dict(gene="Ube3a", file="GSE221378_Acute_rawcounts.csv.gz",
                      read=dict(sep=","), ann=_via_titles(
                          r"^(H\d+)$", r"^Acute_Hippocampus_(H\d+)$",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "WT" else "MUT",
                              tissue="tissue",
                              keep=lambda d: d.get("treatment") == "Veh"))),
    "GSE225372": dict(gene="Dnmt3a", file="GSE225372_RNA_counts.csv.gz",
                      read=dict(sep=","), ann=_parse(
                          r"^RNA_(?P<line>p|r|P900L|R878H)(?P<genotype>WT)?_"
                          r"(?P<sex>[FM])_(?P<unit>[\d-]+)$",
                          dict(tissue="cortex", age="8-week"))),
    "GSE229563": dict(gene="Ts65Dn;Df(17)2", file="GSE229563_RawCounts.csv.gz",
                      read=dict(sep=",", index=0, drop=("Gene",)),
                      # two dissection models, each against the shared +/+
                      lines=True,
                      ann=_via_titles(
                          r"^(\d+)$", r"^(\d+),",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "+/+" else "MUT",
                              line=lambda d: "" if d.get("genotype") == "+/+"
                              else d.get("genotype", ""),
                              tissue="tissue", sex="sex"))),
    "GSE246119": dict(gene="Mecp2", file="GSE246119_Timecourse_RNAseq_raw_counts.txt.gz",
                      read=dict(), ann=_via_titles(
                          r"^(Sample_\d+)$", r"\[(Sample_\d+)\]",
                          # deletion (tamoxifen) against vehicle, both
                          # Mecp2 flox; CreER
                          dict(genotype=lambda d: "MUT" if d.get(
                              "treatment") == "Tamoxifen" else "WT",
                              tissue="tissue", age="timepoint",
                              keep=lambda d: d.get("genotype") ==
                              "Mecp2 Flox; CreER"))),
    "GSE274730": dict(gene="Dyrk1a", file="GSE274730_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^Dyrk1a_(?P<age>Adult|P21)_(?P<genotype>HT|WT)"
                          r"(?P<unit>\d+)$", dict(tissue="brain"))),
    "GSE275742": dict(gene="Chd8", file="GSE275742_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^(?P<tissue>[A-Za-z]+)_(?P<sex>Female|Male)_"
                          r"(?P<genotype>HT|WT|KI)(?P<unit>\d+)$",
                          dict(age="P56"))),
    "GSE275918": dict(gene="Chd8", file="GSE275918_processed_data_DESeq_count.txt.gz",
                      read=dict(), ann=_parse(
                          r"^P0_(?P<sex>[FM])_(?P<genotype>HT|WT|KO)\d+_"
                          r"(?P<unit>\d+)$", dict(tissue="whole brain",
                                                  age="P0"))),
    "GSE277077": dict(gene="Mecp2", file="GSE277077_Mecp2_G118E_raw_counts.txt.gz",
                      read=dict(sep=r"\s+"), ann=_parse(
                          r"^(?P<genotype>WT|G118E)-(?P<unit>\d+)$",
                          dict(tissue="cortex", age="8 weeks"))),
    "GSE284678": dict(gene="Ube3a", file="GSE284678_refseq_count.gct.gz",
                      gct=True, ann=_parse(r"^(?P<genotype>HE|WT)(?P<unit>\d+)$",
                                           dict(tissue="cortex"))),
    "GSE299704": dict(gene="Grin2a/Grin2b",
                      file=["GSE299704_counts_matrix_grin2a.csv.gz",
                            "GSE299704_counts_matrix_grin2b.csv.gz"],
                      read=dict(sep=","), ann=_parse(
                          r"^(?P<line>grin2[ab])_(?P<age>\d+w)_(?P<tissue>[A-Z]+)_"
                          r"(?P<genotype>HT|WT|KO)_(?P<unit>\d+)$", {})),
    "GSE301254": dict(gene="Mecp2", file="GSE301254_RNAseq_raw_count_matrix.txt.gz",
                      read=dict(), ann=_via_titles(
                          r"^(\w+_[MF]_\d+)\.gene\.counts$", r"^(\w+_[MF]_\d+)$",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "WT" else "MUT",
                              tissue="tissue", sex="sex",
                              age="age (day)"))),
    "GSE327210": dict(gene="Smarcc2", file="GSE327210_mouse_Smarcc2kd_gene_count_matrix.xlsx",
                      read=dict(), ann=_parse(r"^(?P<genotype>GF|SM)(?P<unit>\d+)$",
                                              dict(tissue="PFC"))),
    "GSE347305": dict(gene="Dp16", file="GSE347305_Brain_1mo_counts_GEO.txt.gz",
                      read=dict(drop=("gene_name", "chr", "start", "end",
                                      "gene_type", "mgi_id")),
                      ann=_via_titles(
                          r"^(T\d+_\d+)_Brain", r"mouse ID (T\d+_\d+)",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "WT" else "MUT",
                              sex="sex", age="age group", tissue="tissue"))),
    "GSE347441": dict(gene="Dp16", file="GSE347441_Brain_E18.5_counts_GEO.txt.gz",
                      read=dict(drop=("gene_name", "chr", "start", "end",
                                      "gene_type", "mgi_id")),
                      ann=_via_titles(
                          r"^(E\d+_\d+)_Brain", r"mouse ID (E\d+_\d+)",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "WT" else "MUT",
                              sex="sex", age="age group", tissue="tissue"))),
    "GSE347593": dict(gene="Dp16", file="GSE347593_Brain_4mo_counts_GEO.txt.gz",
                      read=dict(drop=("gene_name", "chr", "start", "end",
                                      "gene_type", "mgi_id")),
                      ann=_via_titles(
                          r"^(T\d+_\d+)_Brain", r"mouse ID (T\d+_\d+)",
                          dict(genotype=lambda d: "WT" if d.get(
                              "genotype") == "WT" else "MUT",
                              sex="sex", age="age group", tissue="tissue"))),
}
# every other screened candidate with two groups of 4 and count files, and
# why it was left out
EXCLUDED = {
    "GSE288295": "single-cell; Alzheimer's disease model",
    "GSE346071": "not an NDD model (radiofrequency exposure)",
    "GSE307098": "cultured neurons with drug treatments",
    "GSE325735": "fibroblasts, not brain",
    "GSE333730": "pituitary, not brain",
    "GSE328896": "patch-seq single cells",
    "GSE306651": "in vitro (astrocyte-conditioned medium)",
    "GSE325742": "not an NDD model (hypoxic-ischaemic injury)",
    "GSE325852": "cell-type translatome (TRAP), not bulk tissue",
    "GSE326336": "kidney cells",
    "GSE268687": "not an NDD gene model (CREST phospho-mutants)",
    "GSE315447": "22q11.2-region genes (Mrpl40, Slc25a1), not NDD genes alone",
    "GSE295851": "glioblastoma",
    "GSE300997": "count columns cannot be matched to genotypes",
    "GSE304212": "blood; Alzheimer's disease model",
    "GSE283699": "laser-captured cell populations",
    "GSE288965": "no wild-type arm",
    "GSE256140": "not an NDD model (sleep deprivation)",
    "GSE253919": "sorted progenitors",
    "GSE282683": "pituitary, not brain",
    "GSE282223": "sorted microglia",
    "GSE279476": "Alzheimer's disease model",
    "GSE271893": "in vitro; added as a treatment experiment (deviation 14)",
    "GSE256468": "not an NDD gene (Fkbp5)",
    "GSE243662": "single-cell",
    "GSE172489": "not an NDD gene (Ire1a)",
    "GSE247232": "melanoma cells",
    "GSE245103": "single-cell clones", "GSE245102": "single-cell clones",
    "GSE245022": "QKI is not an NDD gene; no count file for the Mecp2 arm",
    "GSE244072": "kidney",
    "GSE188391": "melanoma cells",
    "GSE171326": "single-cell",
    "GSE144967": "single-cell",
    "GSE220187": "axonal TRAP",
    "GSE214258": "TRAP",
    "GSE191211": "sorted nuclei",
    "GSE201290": "Cufflinks loci not mapped to genes",
    "GSE141587": "sorted neurons",
    "GSE202938": "gene identifiers cannot be mapped",
    "GSE173588": "CPM after RUV correction only",
    "GSE183002": "zebrafish",
    "GSE142716": "RPKM only; 3 knockouts",
    "GSE181419": "sorted cell types; amphetamine",
    "GSE179818": "cultured neurons",
    "GSE169719": "Purkinje-cell TRAP",
    "GSE162934": "single nuclei",
    "GSE154267": "glioma neural stem cells",
    "GSE112792": "FPKM only",
    "GSE173284": "trigeminal ganglia; FPKM",
    "GSE143606": "embryonic stem cells",
    "GSE142208": "variance-stabilised values only",
    "GSE144957": "CPM only; sleep",
    "GSE156819": "glioblastoma",
    "GSE129125": "single-cell",
    "GSE121381": "3 animals per group",
    "GSE127722": "count columns cannot be matched to genotypes",
    "GSE143332": "polysome fractions",
    "GSE147092": "sorted neurons",
    "GSE123372": "fold changes only",
    "GSE133724": "FPKM of subcellular fractions",
    "GSE111173": "iPSCs",
    "GSE116233": "no RNA-seq count file (ribosome profiling only)",
    "GSE112502": "cultured neural stem cells",
    "GSE113901": "single-nucleus",
    "GSE112663": "RPKM only",
    "GSE89010": "legacy Excel count file (unreadable with the approved software)",
    "GSE94559": "RiboTag",
    "GSE96684": "Cuffdiff output only",
    "GSE79306": "single-cell; endothelial",
    "GSE92238": "RPKM only",
    "GSE74052": "stroke model",
    "GSE79889": "glioma",
    "GSE38324": "fold changes and RPKM only",
}
# genotype labels that mean the mutant of interest (heterozygous where the
# condition is haploinsufficiency; the homozygous arms are not used)
MUTANT = {"HT", "HET", "HE", "S3", "KO", "MUT", "G118E", "Ts65Dn", "Ts66Yah",
          "SM", "P900L", "R878H"}
NOT_USED = {"KO@GSE168211", "KO@GSE200439", "KI@GSE201621", "KI@GSE275742",
            "KO@GSE275918", "HOM@GSE171325", "KO@GSE299704"}


def _genotype(a, gse):
    g = a.get("genotype", "")
    if f"{g}@{gse}" in NOT_USED:
        return None
    if g in WT or (gse == "GSE225372" and g == "WT"):
        return "H"
    if g in MUTANT:
        return "D"
    return None


def contrasts(gse):
    spec = SPECS[gse]
    files = spec["file"] if isinstance(spec["file"], list) else [spec["file"]]
    tabs = []
    for f in files:
        path = RAW / gse / f
        tabs.append(read_gct(path) if spec.get("gct") else
                    read_shifted(path) if spec.get("shifted") else
                    read_table(path, **spec.get("read", {})))
    samples = screen_samples().get(gse, [])
    out = []
    for tab in tabs:
        tab.index = tab.index.str.replace(r"\.\d+$", "", regex=True)
        tab = tab[~tab.index.duplicated()]
        ann = spec["ann"](list(tab.columns), samples)
        ann = {c: a for c, a in ann.items() if a.get("keep", True) is not
               False}
        rows = []
        for c, a in ann.items():
            arm = _genotype(a, gse)
            if gse == "GSE225372":         # each mutant line with its own WT
                arm = ("H" if a.get("genotype") == "WT" else "D")
            if arm is None:
                continue
            rows.append(dict(col=c, arm=arm, unit=str(a.get("unit", c)),
                             tissue=str(a.get("tissue", "")),
                             age=str(a.get("age", "")),
                             sex=str(a.get("sex", "")),
                             line=str(a.get("line", "")).lower()))
        meta = pd.DataFrame(rows)
        if meta.empty:
            continue
        if spec.get("lines"):
            # the shared wild-type arm goes with every mutant line
            wt = meta[meta["line"] == ""]
            lines = sorted(set(meta.loc[meta["line"] != "", "line"]))
            meta = pd.concat([meta[meta["line"] != ""]] +
                             [wt.assign(line=ln) for ln in lines],
                             ignore_index=True)
        if gse == "GSE225372":
            meta["line"] = meta["line"].map({"p": "p900l", "r": "r878h",
                                             "p900l": "p900l",
                                             "r878h": "r878h"})
        for keys, g in meta.groupby(["line", "tissue", "age", "sex"]):
            out.append((keys, g, tab))
    # sexes pooled when a sex has too few animals
    pooled = []
    for keys, g, tab in out:
        n = g.groupby("arm")["unit"].nunique()
        if n.get("H", 0) >= MIN_N and n.get("D", 0) >= MIN_N:
            pooled.append((keys, g, tab))
    if not pooled:
        groups = {}
        for keys, g, tab in out:
            k = keys[:3]
            groups.setdefault(k, ([], tab))[0].append(g)
        for k, (gs, tab) in groups.items():
            g = pd.concat(gs)
            n = g.groupby("arm")["unit"].nunique()
            if n.get("H", 0) >= MIN_N and n.get("D", 0) >= MIN_N:
                pooled.append((k + ("pooled",), g, tab))
    pooled.sort(key=lambda t: (-len(t[1]), str(t[0])))
    return pooled[:MAX_CONTRASTS]


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    cur = []
    for gse in SPECS:
        try:
            cs = contrasts(gse)
        except Exception as e:                       # noqa: BLE001
            cur.append(dict(gse=gse, decision="exclude",
                            reason=f"could not be built: {e!r}"[:200]))
            print(f"{gse}: ERROR {e!r}", flush=True)
            continue
        if not cs:
            cur.append(dict(gse=gse, decision="exclude",
                            reason="no stratum with 4 animals per group"))
            print(f"{gse}: no contrast", flush=True)
            continue
        for keys, g, tab in cs:
            label = "_".join(re.sub(r"[^A-Za-z0-9]+", "", str(k))
                             for k in keys if str(k)) or "all"
            # libraries of one animal are summed
            units = g.groupby(["arm", "unit"])["col"].apply(list)
            M = np.column_stack([tab[cols].sum(axis=1).to_numpy()
                                 for cols in units])
            arm = np.array([a for a, _ in units.index])
            ok = np.isfinite(M).all(axis=1)
            M = np.rint(np.clip(M[ok], 0, None)).astype(np.int64)
            genes = tab.index.to_numpy()[ok]
            key = f"{gse}_{label}"
            np.savez_compressed(OUT / f"{key}.npz", counts=M,
                                genes=genes.astype(str),
                                cols=np.array([f"{a}:{u}" for a, u in
                                               units.index]),
                                arm=arm)
            cur.append(dict(gse=gse, decision="include", key=key,
                            model=SPECS[gse]["gene"], stratum=label,
                            n_H=int((arm == "H").sum()),
                            n_D=int((arm == "D").sum()),
                            genes=int(len(genes))))
            print(f"{key}: H {int((arm == 'H').sum())}, D "
                  f"{int((arm == 'D').sum())}, {len(genes)} genes", flush=True)
    cur += [dict(gse=g, decision="exclude", reason=r)
            for g, r in EXCLUDED.items()]
    out = pd.DataFrame(cur)
    out.to_csv(TABDIR / "v10_mouse_curation.csv", index=False)
    inc = out[out["decision"] == "include"]
    print(f"{len(inc)} contrasts from {inc['gse'].nunique()} series; "
          f"{out.loc[out['decision'] == 'exclude', 'gse'].nunique()} series "
          f"excluded")


if __name__ == "__main__":
    build()
