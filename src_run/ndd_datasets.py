"""Public three-arm rescue experiments in neurodevelopmental disorders.

Each entry is a series with a healthy arm, a disease arm and at least one
arm in which the causal defect is corrected or a therapy applied, for which
processed counts are deposited so the design can be reanalysed without
realigning reads.

A note on the experimental unit. In the mouse studies each animal is an
independent unit, so the replicate level and the donor level coincide and the
degrees-of-freedom inflation described for induced pluripotent stem cell work
does not apply. The shared-arm structure of the rescue estimand does apply,
because it is a property of the contrasts rather than of the biology.
"""
from __future__ import annotations

import glob
import gzip
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import DATA_RAW

ARMS = ("H", "D", "T", "S")


@dataclass
class NDDStudy:
    key: str
    accession: str
    disorder: str
    species: str
    system: str
    intervention: str
    tier: str                      # "causal" or "pharmacological"
    counts_file: str
    arm_of: dict                   # column -> arm, or a callable
    unit_is_sample: bool = True    # mouse: one animal per library
    normalised: bool = False       # already normalised (no size factors)
    tissue: str = ""
    note: str = ""
    extra_drop: tuple = ()
    # autism-syndromic, autism-environmental, related, reference, control
    group: str = ""


def _read(path, sep="\t", index_col=0):
    with gzip.open(path, "rt", errors="replace") as fh:
        return pd.read_csv(fh, sep=sep, index_col=index_col, low_memory=False)


# ----------------------------------------------------------------- loaders
def load_gse150510():
    df = _read(DATA_RAW / "GSE150510_Raw_gene_counts_matrix.txt.gz")
    arm = {}
    for c in df.columns:
        if c.startswith("WT_untreated"):
            arm[c] = "H"
        elif c.startswith("SMA_untreated"):
            arm[c] = "D"
        elif c.startswith("SMA_treated"):
            arm[c] = "T"
        elif c.startswith("WT_treated"):
            arm[c] = "X"          # treated healthy: not part of the contrast
    return df, arm


def load_gse207181(rescue="cDNA"):
    df = _read(DATA_RAW / "GSE207181_kallisto_raw_count.txt.gz")
    arm = {}
    for c in df.columns:
        if c.startswith("Hetero"):
            arm[c] = "H"
        elif c.startswith("KO-"):
            arm[c] = "D"
        elif c.startswith(rescue):
            arm[c] = "T"
    return df, arm


def load_gse206400(rescue="nus"):
    df = _read(DATA_RAW / "GSE206400_gene_count.txt.gz")
    df = df[[c for c in df.columns
             if re.fullmatch(r"(unt|ms|nus|msnus|het)\d+", c)]]
    arm = {}
    for c in df.columns:
        stem = re.match(r"([a-z]+)", c).group(1)
        if stem == "het":
            arm[c] = "H"
        elif stem == "unt":
            arm[c] = "D"
        elif stem == rescue:
            arm[c] = "T"
    return df, arm


def load_gse171191(tissue="cx"):
    df = _read(DATA_RAW / "GSE171191_normalized_counts.tsv.gz")
    if "Geneid" in df.columns:
        df = df.drop(columns=["Geneid"])
    # column names look like "13C_S13"; the prefix letter gives the tissue
    groups = {
        "het_cx": [13, 14, 15, 16], "rec_cx": [17, 18, 19, 20],
        "wt_cx": [21, 22, 23, 24],
        "het_hip": [1, 2, 3, 4], "rec_hip": [5, 6, 7, 8],
        "wt_hip": [9, 10, 11, 12],
    }
    suffix = "C" if tissue == "cx" else "H"
    want = {}
    for g, nums in groups.items():
        if not g.endswith(tissue):
            continue
        a = {"wt": "H", "het": "D", "rec": "T"}[g.split("_")[0]]
        for n in nums:
            want[f"{n}{suffix}"] = a
    arm = {}
    for c in df.columns:
        stem = c.split("_")[0]
        if stem in want:
            arm[c] = want[stem]
    return df, arm


def load_gse79951():
    df = _read(DATA_RAW / "GSE79951_WT_Top1cKO_Veh_Topot_rawCounts_matrix.txt.gz")
    arm = {}
    for c in df.columns:
        if c.startswith("WT-Veh"):
            arm[c] = "H"
        elif c.startswith("Top1-cKO-Veh"):
            arm[c] = "D"
        elif c.startswith("Top1-cKO-Topot"):
            arm[c] = "T"
        elif c.startswith("WT-Topot"):
            arm[c] = "X"
    return df, arm


def load_gse201672():
    """Fragile X: per-sample count files inside the series RAW archive."""
    d = DATA_RAW / "GSE201672_raw"
    cols = {}
    for path in sorted(glob.glob(str(d / "GSM*_*.txt.gz"))):
        s = _read(path)
        name = s.columns[0]
        cols[name] = s[name]
    df = pd.DataFrame(cols)
    arm = {}
    for c in df.columns:
        if c.startswith("WT_Oil"):
            arm[c] = "H"
        elif c.startswith("KO_Oil"):
            arm[c] = "D"
        elif c.startswith("KO_RA"):
            arm[c] = "T"
        elif c.startswith("WT_RA"):
            arm[c] = "X"
    return df, arm


STUDIES = [
    NDDStudy("fxs_ra", "GSE201672", "Fragile X syndrome", "mouse",
             "brain", "retinoic acid", "pharmacological",
             "GSE201672_raw/", {}, note="2x2 with a treated-healthy arm",
             group="autism-syndromic"),
    NDDStudy("dravet_cx", "GSE171191", "Dravet syndrome", "mouse",
             "cortex", "Scn1a gene reconstitution", "causal",
             "GSE171191_normalized_counts.tsv.gz", {}, normalised=True,
             tissue="cortex", note="temporally controlled reconstitution",
             group="autism-syndromic"),
    NDDStudy("dravet_hip", "GSE171191", "Dravet syndrome", "mouse",
             "hippocampus", "Scn1a gene reconstitution", "causal",
             "GSE171191_normalized_counts.tsv.gz", {}, normalised=True,
             tissue="hippocampus", group="autism-syndromic"),
    NDDStudy("sma_nusinersen", "GSE206400", "Spinal muscular atrophy",
             "mouse", "spinal cord", "nusinersen", "pharmacological",
             "GSE206400_gene_count.txt.gz", {},
             note="approved antisense therapy", group="reference"),
    NDDStudy("sma_ms023", "GSE206400", "Spinal muscular atrophy", "mouse",
             "spinal cord", "MS023 (PRMT inhibitor)", "pharmacological",
             "GSE206400_gene_count.txt.gz", {}, group="reference"),
    NDDStudy("sma_cdna", "GSE207181", "Spinal muscular atrophy", "mouse",
             "spinal cord", "Smn1 cDNA supplementation", "causal",
             "GSE207181_kallisto_raw_count.txt.gz", {}, group="reference"),
    NDDStudy("sma_hiti", "GSE207181", "Spinal muscular atrophy", "mouse",
             "spinal cord", "HITI genome editing", "causal",
             "GSE207181_kallisto_raw_count.txt.gz", {}, group="reference"),
    NDDStudy("sma_harmine", "GSE150510", "Spinal muscular atrophy", "mouse",
             "skeletal muscle", "harmine", "pharmacological",
             "GSE150510_Raw_gene_counts_matrix.txt.gz", {},
             note="2x2 with a treated-healthy arm", group="reference"),
    NDDStudy("top1_topotecan", "GSE79951", "Topoisomerase 1 loss",
             "mouse", "neurons", "topotecan", "pharmacological",
             "GSE79951_WT_Top1cKO_Veh_Topot_rawCounts_matrix.txt.gz", {},
             note="topotecan unsilences paternal UBE3A in Angelman models",
             group="control"),
]

# ------------------------------------------- autism-model treatment series
# added for the Molecular Autism cohort (find_asd_treatments.py screens GEO,
# fetch_asd_treatments.py downloads); H healthy, D untreated model, T treated
# model, X not part of the contrast
def _by_prefix(cols, prefixes):
    arm = {}
    for c in cols:
        for p, a in prefixes.items():
            if c.startswith(p):
                arm[c] = a
                break
    return arm


def load_gse300534(tissue="Cortex", dose="3e11"):
    """Rett: AAV9 MECP2 gene therapy (RTT271) in Mecp2-KO mice. The file has
    six metadata rows above the counts."""
    with gzip.open(DATA_RAW / "GSE300534_Raw_counts.txt.gz", "rt",
                   errors="replace") as fh:
        lines = fh.read().splitlines()
    meta = {}
    for ln in lines[:6]:
        f = ln.split("\t")
        meta[f[1].strip()] = [v.strip() for v in f[2:]]
    body = [ln.split("\t") for ln in lines[7:] if ln.strip()]
    ids = meta["Admera ID"]
    df = pd.DataFrame([r[2:2 + len(ids)] for r in body],
                      index=[r[0] for r in body], columns=ids)
    arm = {}
    for j, c in enumerate(ids):
        if meta["Brain Area"][j] != tissue:
            continue
        g, inj = meta["Genotype"][j], meta["Injection Status"][j]
        if g == "MeCP2: +/Y" and inj == "injected pbs controls":
            arm[c] = "H"
        elif g == "MeCP2: -/Y" and inj == "injected pbs controls":
            arm[c] = "D"
        elif g.startswith("MeCP2: -/Y") and inj == f"injected rtt271 {dose}":
            arm[c] = "T"
    return df, arm


def load_gse260963():
    """Rett: rhNGF in Mecp2-null cortex (values deposited per million)."""
    df = _read(DATA_RAW / "GSE260963_raw_counts.txt.gz")
    return df, _by_prefix(df.columns, {"WT.UT": "H", "KO.UT": "D",
                                       "KO.TR": "T", "WT.TR": "X"})


def load_gse151222(weeks="2wk"):
    """MECP2 duplication: MECP2 antisense oligonucleotide, hippocampus. One
    STAR ReadsPerGene file per sample; the libraries are unstranded."""
    from inspect_asd_files import sample_table
    st = sample_table("GSE151222").set_index("gsm")
    cols = {}
    for path in sorted(glob.glob(str(DATA_RAW / "GSE151222_raw" /
                                     "GSM*_ReadsPerGene.out.tab.gz"))):
        gsm = re.search(r"(GSM\d+)", path).group(1)
        s = pd.read_csv(path, sep="\t", header=None, index_col=0)
        s = s[~s.index.str.startswith("N_")]
        cols[gsm] = s[1]
    df = pd.DataFrame(cols)
    arm = {}
    for gsm in df.columns:
        t = st.loc[gsm, "title"]
        if t.startswith("hGFP-ctrl ASO"):
            arm[gsm] = "H"
        elif t.startswith("hDup-ctrl ASO"):
            arm[gsm] = "D"
        elif t.startswith(f"hDup-MECP2 ASO-{weeks} "):
            arm[gsm] = "T"
    return df, arm


def load_gse155291():
    """Shank3 deficiency: EHMT1/2 inhibitor UNC0642, prefrontal cortex
    (deposited as counts per million)."""
    df = _read(DATA_RAW / "GSE155291_CPM_value_matrix.txt.gz")
    return df, _by_prefix(df.columns, {"WT-": "H", "SAL-": "D", "UNC-": "T"})


def load_gse295664(model="FMR"):
    """Fmr1 or Shank3 knockout: cannabidiol, hippocampus; three females and
    three males in every group."""
    path = DATA_RAW / "GSE295664_Counts.xlsx"
    meta = pd.read_excel(path, "MetaData").dropna(subset=["ID"])
    df = pd.read_excel(path, "RawCounts").set_index("Geneid")
    arm = {}
    for r in meta.itertuples():
        if r.ID not in df.columns:
            continue
        if r.Strain == "WT" and r.Treatment == "Veh":
            arm[r.ID] = "H"
        elif r.Strain == model and str(r.Treatment).lower() == "veh":
            arm[r.ID] = "D"
        elif r.Strain == model and r.Treatment == "CBD":
            arm[r.ID] = "T"
    return df, arm


def load_gse198403():
    """Fragile X: Nutlin-3 in Fmr1-KO hippocampus."""
    df = pd.read_csv(DATA_RAW / "GSE198403_read_count.csv.gz", index_col=0)
    return df, _by_prefix(df.columns, {"WV": "H", "KV": "D", "KN": "T",
                                       "WN": "X"})


def load_gse287731():
    """Fragile X: poly(I:C)-induced IL-17A in Fmr1-KO cerebellar crus I."""
    df = _read(DATA_RAW / "GSE287731_il17_counts.txt.gz")
    return df, _by_prefix(df.columns, {"FVB_S": "H", "FMR1_S": "D",
                                       "FMR1_P": "T"})


def load_gse285032():
    """Fragile X: CB1 antagonist rimonabant, synaptoneurosomes."""
    # the header has no name for the gene column, so pandas takes the first
    # column as the index by itself
    df = pd.read_csv(DATA_RAW / "GSE285032_FX_synaptoneurosomes_gene_counts"
                     ".txt.gz", sep=r"\s+")
    df.index = df.index.str.split(".").str[0]
    return df, _by_prefix(df.columns, {"WT_VEH": "H", "FX_VEH": "D",
                                       "FX_RIM": "T", "WT_RIM": "X"})


def load_gse252400():
    """Syngap1 haploinsufficiency: p300/CBP activator CSP-TTK21, hippocampus
    (transcripts per million). The carrier nanosphere (CSP) is the vehicle,
    so healthy and untreated groups receive CSP alone."""
    df = pd.read_csv(DATA_RAW / "GSE252400_Complte_Data_TPM.csv.gz",
                     index_col=0, usecols=range(19))
    arm = {}
    for c in df.columns:
        if c.endswith("_WT_CSP"):
            arm[c] = "H"
        elif c.endswith("_Het_CSP"):
            arm[c] = "D"
        elif c.endswith("_Het_CSP_TTK21"):
            arm[c] = "T"
    return df, arm


def load_gse189653():
    """Arid1b haploinsufficiency: early chronic fluoxetine, whole brain at
    postnatal day 120 (DESeq-normalised counts)."""
    df = _read(DATA_RAW / "GSE189653_processed_data_DESeq_count.txt.gz")
    return df, _by_prefix(df.columns, {"W10-V-WT": "H", "W10-V-HT": "D",
                                       "W10-F-HT": "T", "W10-F-WT": "X"})


def load_gse252135(tissue="Cortex"):
    """Down syndrome (Ts65Dn): lamivudine; sample identifiers are the first
    word of each GEO sample title."""
    from inspect_asd_files import sample_table
    st = sample_table("GSE252135")
    df = pd.read_excel(DATA_RAW / "GSE252135_GeneExpression_mm10_Processed"
                       "Data_raw_counts.xlsx").set_index("Gene_ID")
    df = df[[c for c in df.columns if c.endswith("_Read_Count")]]
    df.columns = [c[:-len("_Read_Count")] for c in df.columns]
    arm = {}
    for r in st.itertuples():
        sid = r.title.split()[0]
        if sid not in df.columns or r.tissue != tissue:
            continue
        if r.genotype == "WT" and r.treatment == "Non treated":
            arm[sid] = "H"
        elif r.genotype == "Ts65Dn" and r.treatment == "Non treated":
            arm[sid] = "D"
        elif r.genotype == "Ts65Dn" and r.treatment == "Lamivudine":
            arm[sid] = "T"
    return df, arm


def load_gse271821():
    """BTBR: astragaloside IV, medial prefrontal cortex (FPKM)."""
    df = _read(DATA_RAW / "GSE271821_gene_fpkm.txt.gz")
    return df, _by_prefix(df.columns, {"A": "H", "C": "D", "D": "T",
                                       "B": "X"})


def load_gse307181(tissue="HPC", sex="F"):
    """Maternal immune activation: CSF1R inhibitor PLX5622 (normalised
    counts), by tissue and sex."""
    df = _read(DATA_RAW / "GSE307181_normalized_counts_all_samples.txt.gz")
    return df, _by_prefix(df.columns, {
        f"{tissue}_Sal_CTRL_{sex}_": "H", f"{tissue}_MIA_CTRL_{sex}_": "D",
        f"{tissue}_MIA_PLX_{sex}_": "T"})


def load_gse293296():
    """Prenatal valproate: conditional Notch1/2 deletion in caudal ganglionic
    eminence-derived interneurons, forebrain. The healthy group is unexposed
    wild type, the untreated model valproate-exposed wild type."""
    df = pd.read_csv(DATA_RAW / "GSE293296_raw_counts_htr.csv.gz",
                     index_col=0, encoding="utf-8-sig")
    arm = {}
    for c in df.columns:
        if re.fullmatch(r"WT\d", c):
            arm[c] = "H"
        elif c.startswith("WT_V"):
            arm[c] = "D"
        elif c.startswith("htr_V"):
            arm[c] = "T"
        elif re.fullmatch(r"htr\d", c):
            arm[c] = "X"
    return df, arm


def _gsm_files(folder, suffix):
    """One count table per GEO sample in data/raw/<folder>; columns keyed by
    the sample accession."""
    out = {}
    for path in sorted(glob.glob(str(DATA_RAW / folder / f"GSM*{suffix}"))):
        out[re.search(r"(GSM\d+)", path).group(1)] = path
    return out


def _star_counts(paths):
    """STAR ReadsPerGene files: use the strand column that assigns the most
    reads to genes (the unstranded column for unstranded libraries)."""
    tabs = {}
    for gsm, path in paths.items():
        s = pd.read_csv(path, sep="\t", header=None, index_col=0)
        tabs[gsm] = s[~s.index.str.startswith("N_")]
    first = next(iter(tabs.values()))
    col = int(first.sum().idxmax())
    return pd.DataFrame({g: s[col] for g, s in tabs.items()})


def load_sztainberg(gse, design):
    """MECP2 duplication (Sztainberg 2015), hippocampus: genetic rescue by
    tamoxifen-induced excision of the transgene, or MECP2 antisense
    oligonucleotide; one count file per sample."""
    from inspect_asd_files import sample_table
    st = sample_table(gse).set_index("gsm")
    paths = _gsm_files(f"{gse}_raw", "_counts.txt.gz")
    df = pd.DataFrame({g: pd.read_csv(p, sep="\t", header=None, index_col=0)[1]
                       for g, p in paths.items()})
    arm = {}
    for gsm in df.columns:
        g = st.loc[gsm, "genotype"]
        arm[gsm] = design.get(g, "X")
    return df, arm


def load_gse268177():
    """Rett syndrome, MECP2 T158M human neurons: exon 2 deletion to favour the
    efficiently translated MECP2 isoform (the T158M arm; the G118E arm has two
    clones per genotype)."""
    from inspect_asd_files import sample_table
    st = sample_table("GSE268177").set_index("gsm")
    df = _star_counts(_gsm_files("GSE268177_raw", "_ReadsPerGene.out.tab.gz"))
    arm = {}
    for gsm in df.columns:
        t = st.loc[gsm, "title"]
        if t.startswith("Isogenic Control (T158M-WT)"):
            arm[gsm] = "H"
        elif t.startswith("T158M-MU-E2KO"):
            arm[gsm] = "T"
        elif t.startswith("T158M-MU replicate"):
            arm[gsm] = "D"
    return df, arm


def load_gse325168(batch="1"):
    """CDKL5 deficiency, human neurons: adenine base editing of R550*;
    W, R and T are isogenic control, mutant and corrected lines, in two
    differentiation batches."""
    df = _read(DATA_RAW / "GSE325168_raw_counts_All_Samples.txt.gz")
    df.columns = df.columns.str.strip()
    return df, _by_prefix(df.columns, {f"W{batch}_": "H", f"R{batch}_": "D",
                                       f"T{batch}_": "T"})


def load_gse277844():
    """TSC2-null human neural progenitors: MNK1/2 inhibitor eFT-508 (total
    RNA; the polysome fractions are a different assay)."""
    df = _read(DATA_RAW / "GSE277844_raw_counts.txt.gz")
    return df, _by_prefix(df.columns, {"WT_DMSO_Total": "H",
                                       "TSC2null_DMSO_Total": "D",
                                       "TSC2null_eFT508_Total": "T"})


def load_gse239412():
    """TSC1-null human neural progenitors: rapamycin (total RNA)."""
    df = _read(DATA_RAW / "GSE239412_raw_counts.txt.gz")
    arm = {}
    for c in df.columns:
        if not c.endswith("_Total"):
            continue
        if c.startswith("WT_DMSO"):
            arm[c] = "H"
        elif c.startswith("TSC1null_DMSO"):
            arm[c] = "D"
        elif c.startswith("TSC1null_Rapamycin"):
            arm[c] = "T"
    return df, arm


def load_gse211063(day="16"):
    """KDM5C mutation, human neurons: Wnt inhibition during differentiation
    (FPKM); seven rows of sample annotation sit above the table."""
    with gzip.open(DATA_RAW / "GSE211063_m.genes.fpkm_tracking.gz", "rt",
                   errors="replace") as fh:
        lines = fh.read().splitlines()
    meta = {f[6].strip(): [v.strip() for v in f[7:]]
            for f in (ln.split("\t") for ln in lines[:7])}
    head = lines[8].split("\t")
    body = [ln.split("\t") for ln in lines[9:] if ln.strip()]
    cols = head[7:]
    df = pd.DataFrame([r[7:7 + len(cols)] for r in body],
                      index=[r[0] for r in body], columns=cols)
    want = {f"Day{day} Corr": "H", f"Day{day} Mut": "D",
            f"Day{day} Mut+inh": "T"}
    arm = {c: want[g] for c, g in zip(cols, meta["Group+Day"]) if g in want}
    return df, arm


ASD_STUDIES = [
    NDDStudy("rtt_aav_cx", "GSE300534", "Rett syndrome", "mouse", "cortex",
             "AAV9 MECP2 gene therapy", "causal",
             "GSE300534_Raw_counts.txt.gz", {}, tissue="cortex",
             group="autism-syndromic"),
    NDDStudy("rtt_aav_hip", "GSE300534", "Rett syndrome", "mouse",
             "hippocampus", "AAV9 MECP2 gene therapy", "causal",
             "GSE300534_Raw_counts.txt.gz", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("rtt_ngf", "GSE260963", "Rett syndrome", "mouse", "cortex",
             "recombinant human NGF", "pharmacological",
             "GSE260963_raw_counts.txt.gz", {}, normalised=True,
             tissue="cortex", group="autism-syndromic"),
    NDDStudy("dup_aso", "GSE151222", "MECP2 duplication syndrome", "mouse",
             "hippocampus", "MECP2 antisense oligonucleotide", "causal",
             "GSE151222_raw/", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("shank3_unc", "GSE155291", "Phelan-McDermid (Shank3)", "mouse",
             "prefrontal cortex", "EHMT1/2 inhibitor UNC0642",
             "pharmacological", "GSE155291_CPM_value_matrix.txt.gz", {},
             normalised=True, tissue="prefrontal cortex",
             group="autism-syndromic"),
    NDDStudy("shank3_cbd", "GSE295664", "Phelan-McDermid (Shank3)", "mouse",
             "hippocampus", "cannabidiol", "pharmacological",
             "GSE295664_Counts.xlsx", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("fxs_cbd", "GSE295664", "Fragile X syndrome", "mouse",
             "hippocampus", "cannabidiol", "pharmacological",
             "GSE295664_Counts.xlsx", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("fxs_nutlin", "GSE198403", "Fragile X syndrome", "mouse",
             "hippocampus", "Nutlin-3", "pharmacological",
             "GSE198403_read_count.csv.gz", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("fxs_il17", "GSE287731", "Fragile X syndrome", "mouse",
             "cerebellum", "poly(I:C) (IL-17A induction)", "pharmacological",
             "GSE287731_il17_counts.txt.gz", {}, tissue="cerebellum",
             group="autism-syndromic"),
    NDDStudy("fxs_rimonabant", "GSE285032", "Fragile X syndrome", "mouse",
             "synaptoneurosomes", "rimonabant", "pharmacological",
             "GSE285032_FX_synaptoneurosomes_gene_counts.txt.gz", {},
             tissue="synaptoneurosomes", group="autism-syndromic"),
    NDDStudy("syngap1_ttk21", "GSE252400", "SYNGAP1-related disorder",
             "mouse", "hippocampus", "CSP-TTK21 (p300/CBP activator)",
             "pharmacological", "GSE252400_Complte_Data_TPM.csv.gz", {},
             normalised=True, tissue="hippocampus", group="autism-syndromic"),
    NDDStudy("arid1b_fluox", "GSE189653", "ARID1B-related disorder", "mouse",
             "whole brain", "fluoxetine", "pharmacological",
             "GSE189653_processed_data_DESeq_count.txt.gz", {},
             normalised=True, tissue="whole brain", group="autism-syndromic"),
    NDDStudy("ds_lam_cx", "GSE252135", "Down syndrome", "mouse", "cortex",
             "lamivudine", "pharmacological",
             "GSE252135_GeneExpression_mm10_ProcessedData_raw_counts.xlsx",
             {}, tissue="cortex", group="related"),
    NDDStudy("ds_lam_hip", "GSE252135", "Down syndrome", "mouse",
             "hippocampus", "lamivudine", "pharmacological",
             "GSE252135_GeneExpression_mm10_ProcessedData_raw_counts.xlsx",
             {}, tissue="hippocampus", group="related"),
    NDDStudy("btbr_asiv", "GSE271821", "BTBR (idiopathic model)", "mouse",
             "prefrontal cortex", "astragaloside IV", "pharmacological",
             "GSE271821_gene_fpkm.txt.gz", {}, normalised=True,
             tissue="prefrontal cortex", group="autism-environmental"),
    NDDStudy("mia_plx_hpc_f", "GSE307181", "Maternal immune activation",
             "mouse", "hippocampus", "PLX5622 (CSF1R inhibitor)",
             "pharmacological",
             "GSE307181_normalized_counts_all_samples.txt.gz", {},
             normalised=True, tissue="hippocampus, female",
             group="autism-environmental"),
    NDDStudy("mia_plx_hpc_m", "GSE307181", "Maternal immune activation",
             "mouse", "hippocampus", "PLX5622 (CSF1R inhibitor)",
             "pharmacological",
             "GSE307181_normalized_counts_all_samples.txt.gz", {},
             normalised=True, tissue="hippocampus, male",
             group="autism-environmental"),
    NDDStudy("mia_plx_pfc_f", "GSE307181", "Maternal immune activation",
             "mouse", "prefrontal cortex", "PLX5622 (CSF1R inhibitor)",
             "pharmacological",
             "GSE307181_normalized_counts_all_samples.txt.gz", {},
             normalised=True, tissue="prefrontal cortex, female",
             group="autism-environmental"),
    NDDStudy("mia_plx_pfc_m", "GSE307181", "Maternal immune activation",
             "mouse", "prefrontal cortex", "PLX5622 (CSF1R inhibitor)",
             "pharmacological",
             "GSE307181_normalized_counts_all_samples.txt.gz", {},
             normalised=True, tissue="prefrontal cortex, male",
             group="autism-environmental"),
    NDDStudy("vpa_notch", "GSE293296", "Prenatal valproate", "mouse",
             "forebrain", "Notch1/2 deletion in interneurons", "causal",
             "GSE293296_raw_counts_htr.csv.gz", {}, tissue="forebrain",
             group="autism-environmental"),
    NDDStudy("dup_rescue", "GSE71229", "MECP2 duplication syndrome",
             "mouse", "hippocampus", "excision of the MECP2 transgene",
             "causal", "GSE71229_raw/", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("dup_aso4", "GSE71233", "MECP2 duplication syndrome", "mouse",
             "hippocampus", "MECP2 antisense oligonucleotide, 4 weeks",
             "causal", "GSE71233_raw/", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("dup_aso8", "GSE71234", "MECP2 duplication syndrome", "mouse",
             "hippocampus", "MECP2 antisense oligonucleotide, 8 weeks",
             "causal", "GSE71234_raw/", {}, tissue="hippocampus",
             group="autism-syndromic"),
    NDDStudy("rtt_t158m_e2ko", "GSE268177", "Rett syndrome (MECP2 T158M)",
             "human", "iPSC-derived neurons", "MECP2 exon 2 deletion",
             "causal", "GSE268177_raw/", {}, unit_is_sample=True,
             tissue="neurons", group="autism-syndromic"),
    NDDStudy("cdkl5_abe1", "GSE325168", "CDKL5 deficiency disorder",
             "human", "iPSC-derived neurons", "adenine base editing",
             "causal", "GSE325168_raw_counts_All_Samples.txt.gz", {},
             tissue="neurons, batch 1", group="autism-syndromic"),
    NDDStudy("cdkl5_abe2", "GSE325168", "CDKL5 deficiency disorder",
             "human", "iPSC-derived neurons", "adenine base editing",
             "causal", "GSE325168_raw_counts_All_Samples.txt.gz", {},
             tissue="neurons, batch 2", group="autism-syndromic"),
    NDDStudy("tsc2_eft508", "GSE277844", "Tuberous sclerosis (TSC2)",
             "human", "neural progenitors", "MNK1/2 inhibitor eFT-508",
             "pharmacological", "GSE277844_raw_counts.txt.gz", {},
             tissue="neural progenitors", group="autism-syndromic"),
    NDDStudy("tsc1_rapa", "GSE239412", "Tuberous sclerosis (TSC1)",
             "human", "neural progenitors", "rapamycin", "pharmacological",
             "GSE239412_raw_counts.txt.gz", {}, tissue="neural progenitors",
             group="autism-syndromic"),
    NDDStudy("kdm5c_wnt16", "GSE211063", "KDM5C-related disorder", "human",
             "iPSC-derived neurons", "Wnt inhibition", "pharmacological",
             "GSE211063_m.genes.fpkm_tracking.gz", {}, normalised=True,
             tissue="neurons, day 16", group="autism-syndromic"),
    NDDStudy("kdm5c_wnt32", "GSE211063", "KDM5C-related disorder", "human",
             "iPSC-derived neurons", "Wnt inhibition", "pharmacological",
             "GSE211063_m.genes.fpkm_tracking.gz", {}, normalised=True,
             tissue="neurons, day 32", group="autism-syndromic"),
]

SZTAINBERG_RESCUE = {"Flox": "H", "F/TG/Cre veh": "D", "F/TG/Cre TMX": "T"}
SZTAINBERG_ASO = {"WT": "H", "TG ctrl": "D", "TG ASO": "T"}

LOADERS = {
    "rtt_aav_cx": lambda: load_gse300534("Cortex"),
    "rtt_aav_hip": lambda: load_gse300534("Hippocampus"),
    "rtt_ngf": load_gse260963,
    "dup_aso": load_gse151222,
    "shank3_unc": load_gse155291,
    "shank3_cbd": lambda: load_gse295664("SKO"),
    "fxs_cbd": lambda: load_gse295664("FMR"),
    "fxs_nutlin": load_gse198403,
    "fxs_il17": load_gse287731,
    "fxs_rimonabant": load_gse285032,
    "syngap1_ttk21": load_gse252400,
    "arid1b_fluox": load_gse189653,
    "ds_lam_cx": lambda: load_gse252135("Cortex"),
    "ds_lam_hip": lambda: load_gse252135("Hippocampus"),
    "btbr_asiv": load_gse271821,
    "mia_plx_hpc_f": lambda: load_gse307181("HPC", "F"),
    "mia_plx_hpc_m": lambda: load_gse307181("HPC", "M"),
    "mia_plx_pfc_f": lambda: load_gse307181("PFC", "F"),
    "mia_plx_pfc_m": lambda: load_gse307181("PFC", "M"),
    "vpa_notch": load_gse293296,
    "dup_rescue": lambda: load_sztainberg("GSE71229", SZTAINBERG_RESCUE),
    "dup_aso4": lambda: load_sztainberg("GSE71233", SZTAINBERG_ASO),
    "dup_aso8": lambda: load_sztainberg("GSE71234", SZTAINBERG_ASO),
    "rtt_t158m_e2ko": load_gse268177,
    "cdkl5_abe1": lambda: load_gse325168("1"),
    "cdkl5_abe2": lambda: load_gse325168("2"),
    "tsc2_eft508": load_gse277844,
    "tsc1_rapa": load_gse239412,
    "kdm5c_wnt16": lambda: load_gse211063("16"),
    "kdm5c_wnt32": lambda: load_gse211063("32"),
    "fxs_ra": load_gse201672,
    "dravet_cx": lambda: load_gse171191("cx"),
    "dravet_hip": lambda: load_gse171191("hip"),
    "sma_nusinersen": lambda: load_gse206400("nus"),
    "sma_ms023": lambda: load_gse206400("ms"),
    "sma_cdna": lambda: load_gse207181("cDNA"),
    "sma_hiti": lambda: load_gse207181("HITI"),
    "sma_harmine": load_gse150510,
    "top1_topotecan": load_gse79951,
}


STUDIES = STUDIES + ASD_STUDIES


def build(study: NDDStudy, min_cpm: float = 1.0):
    """Return (logx, sample_table) for one study, restricted to H/D/T."""
    df, arm = LOADERS[study.key]()
    return build_frame(df, arm, study.normalised, study.unit_is_sample,
                       min_cpm, name=study.key)


def build_frame(df, arm, normalised=False, unit_is_sample=True,
                min_cpm: float = 1.0, name=""):
    """(logx, sample_table) from a table and a column -> arm map; the path
    every study and every control experiment goes through."""
    keep_cols = [c for c, a in arm.items() if a in ("H", "D", "T")]
    assert keep_cols, f"{name}: no arms mapped"
    df = df[keep_cols].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if df.index.duplicated().any():
        df = df.groupby(level=0).sum()

    st = pd.DataFrame({"arm": [arm[c] for c in df.columns]}, index=df.columns)
    # one animal per library: the unit is the sample
    st["donor"] = st.index if unit_is_sample else st["arm"]

    if normalised:
        x = df.clip(lower=0)
        keep = (x > 1).sum(axis=1) >= int(st["arm"].value_counts().min())
        logx = np.log2(x.loc[keep] + 1.0)
    else:
        counts = df.round().astype(np.int64).clip(lower=0)
        cpm = counts / counts.sum(axis=0) * 1e6
        n_min = int(st["arm"].value_counts().min())
        keep = (cpm >= min_cpm).sum(axis=1) >= n_min
        counts = counts.loc[keep]
        mat = counts.to_numpy(float)
        ok = (mat > 0).all(axis=1)
        if ok.sum() > 100:
            sub = np.log(mat[ok])
            sf = np.exp(np.median(sub - sub.mean(axis=1, keepdims=True), axis=0))
            sf = sf / np.exp(np.mean(np.log(sf)))
        else:
            sf = counts.sum(axis=0).to_numpy(float)
            sf = sf / sf.mean()
        logx = np.log2(counts.div(pd.Series(sf, index=counts.columns), axis=1)
                       + 1.0)
    return logx, st


if __name__ == "__main__":
    print(f"{'study':<16}{'disorder':<26}{'intervention':<28}"
          f"{'H':>3}{'D':>3}{'T':>3}{'genes':>8}")
    print("-" * 90)
    for s in STUDIES:
        try:
            logx, st = build(s)
        except Exception as e:
            print(f"{s.key:<16}FAILED: {e}")
            continue
        c = st["arm"].value_counts()
        print(f"{s.key:<16}{s.disorder:<26}{s.intervention:<28}"
              f"{c.get('H',0):>3}{c.get('D',0):>3}{c.get('T',0):>3}"
              f"{logx.shape[0]:>8}")
