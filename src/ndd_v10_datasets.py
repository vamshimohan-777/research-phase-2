"""Treatment experiments added in version 10 (analysis plan section 2.2):
the all-NDD GEO screen of 21 October 2026 (find_ndd_treatments_v10.py),
curated by hand from the deposited sample metadata. Each loader returns the
count (or normalised) table and a column -> arm map (H healthy, D untreated
disease, T treated disease); the evidence for every map is in its docstring.

Screened series that met the criteria but are not loaded, and why:
  GSE165660  TAK-418 in VPA rats and MIA mice: count columns Sample_1-27
             carry no key to the GEO samples
  GSE146728  TAK-418 in Kabuki mice: only group means deposited (Cuffdiff)
  GSE286949  rapamycin in TSC2 isogenic neurons: count columns are plate
             wells (A1-H12) with no stated key; deferred
  GSE243185, GSE344583  not neural cells (iPSCs; fibroblasts)
"""
from __future__ import annotations

import gzip
import re

import pandas as pd

from config import DATA_RAW
from ndd_datasets import NDDStudy, _read

RAW = DATA_RAW / "v10_treat"


def matrix_samples(gse):
    """gsm -> (title, characteristics dict, description) from the stored
    series matrix."""
    out = {}
    for p in sorted((RAW / gse).glob("*_series_matrix.txt.gz")):
        rows, chars = {}, []
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("!series_matrix_table_begin"):
                    break
                v = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")]
                if v[0] == "!Sample_characteristics_ch1":
                    chars.append(v[1:])
                elif v[0] in ("!Sample_title", "!Sample_geo_accession",
                              "!Sample_description") and v[0] not in rows:
                    rows[v[0]] = v[1:]
        acc = rows["!Sample_geo_accession"]
        for j, g in enumerate(acc):
            ch = {}
            for c in chars:
                if j < len(c) and ":" in c[j]:
                    k, val = c[j].split(":", 1)
                    ch[k.strip().lower()] = val.strip()
            out[g] = (rows["!Sample_title"][j], ch,
                      rows.get("!Sample_description", [""] * len(acc))[j])
    return out


def _by_name(cols, groups):
    """Columns -> arm by exact name lists."""
    arm = {}
    for a, names in groups.items():
        for n in names:
            if n in cols:
                arm[n] = a
    return arm


# ------------------------------------------------------------------ loaders
def load_gse271893():
    """Rett syndrome: primary cortical neurons of Mecp2-knockout and
    wild-type pups, untreated or treated with trehalose (deviation 14; found
    by the mouse labelled-corpus screen). Columns are culture IDs with _TR
    for treated: WT 1 2 4 8 10 11_8 17 untreated; KO 2 3_8 4 8 10 102
    untreated and the same cultures treated. The treated wild-type arm is not
    used. Gene symbols; featureCounts."""
    path = DATA_RAW / "v10_mouse" / "GSE271893" / "GSE271893_raw_counts.txt.gz"
    df = _read(path)
    df = df.drop(columns=[c for c in ("Chr", "Start", "End", "Strand",
                                      "Length") if c in df.columns])
    cols = list(df.columns)
    return df, _by_name(cols, {
        "H": [c for c in cols if c.startswith("WT") and not c.endswith("_TR")],
        "D": [c for c in cols if c.startswith("KO") and not c.endswith("_TR")],
        "T": [c for c in cols if c.startswith("KO") and c.endswith("_TR")]})


def load_gse328496():
    """Ts65Dn hippocampal neurons after novel-object exposure, batch 2 (the
    batch with all three arms): WT vehicle 11R 12R 13R 31R, Ts65Dn vehicle
    26R 30R 33R 35R, Ts65Dn SAHA 25R 38R 82R (library names in the GEO
    descriptions). Batch-corrected CPM."""
    df = _read(RAW / "GSE328496" / "GSE328496_normalized_counts_batch_CPM.txt.gz")
    df = df.drop(columns=[c for c in df.columns if not c.startswith("X")])
    df.columns = [c[1:] for c in df.columns]
    return df, _by_name(df.columns, {
        "H": ["11R", "12R", "13R", "31R"], "D": ["26R", "30R", "33R", "35R"],
        "T": ["25R", "38R", "82R"]})


def load_gse315664(dose="30"):
    """Schinzel-Giedion syndrome NPCs (three patients, SETBP1 hotspot
    variants) and nine control lines. dose 30: healthy and untreated arms
    transfected with the control ASO (Inotersen 30 nM), treated arm with the
    SETBP1-lowering ASO IGUANa-001 at 30 nM; dose 50: healthy and untreated
    arms transfection reagent only, treated arm IGUANa-001 at 50 nM.
    Column names are the GEO titles."""
    df = _read(RAW / "GSE315664" / "GSE315664_rsem_raw_count.tsv.gz")
    if dose == "30":
        ref = "Inotersen_30nM"
        trt = "IGUANa-001_ASO_30nM"
    else:
        ref = "only_reagent"
        trt = "IGUANa-001_ASO_50nM"
    arm = {}
    for c in df.columns:
        if c.startswith(f"{ref}_control_"):
            arm[c] = "H"
        elif c.startswith(f"{ref}_patient_"):
            arm[c] = "D"
        elif c.startswith(f"{trt}_patient_"):
            arm[c] = "T"
    return df, arm


def load_gse271275():
    """Wiedemann-Steiner syndrome (Kmt2a+/LSL) NPCs: Kmt2a+/+ (Sample1-3),
    Kmt2a+/LSL (Sample4-6), Nestin-Cre;Kmt2a+/LSL, in which Cre restores
    Kmt2a (Sample10-12); GEO descriptions give the sample numbers."""
    df = _read(RAW / "GSE271275" / "GSE271275_RNA_seq_raw_counts.txt.gz")
    return df, _by_name(df.columns, {
        "H": ["Sample1", "Sample2", "Sample3"],
        "D": ["Sample4", "Sample5", "Sample6"],
        "T": ["Sample10", "Sample11", "Sample12"]})


def load_gse27269x(gse, tag):
    """Dp16 (Down syndrome) mice, JAK1/3 inhibition with tofacitinib, sexes
    pooled (too few per sex): wild-type sham, Dp16 sham, Dp16 tofacitinib."""
    name = {"GSE272694": "Hippocampus", "GSE272693": "Cortex"}[gse]
    df = _read(RAW / gse / f"{gse}_5xFAD_Dp16_Tofa_{name}_GencodevM24_counts.txt.gz")
    df = df.drop(columns=["gene_name", "chr", "gene_type"])
    arm = {}
    for c in df.columns:
        if c.startswith(f"{tag}_WT_Sham_"):
            arm[c] = "H"
        elif c.startswith(f"{tag}_Dp16_Sham_"):
            arm[c] = "D"
        elif c.startswith(f"{tag}_Dp16_Tofa_"):
            arm[c] = "T"
    return df, arm


def load_gse256042():
    """Tbx1+/- (22q11.2 deletion model) brain hemisphere: wild type PBS
    (wt*), Tbx1+/- PBS (etero*), Tbx1+/- vitamin B12 (etero*b12)."""
    df = _read(RAW / "GSE256042" / "GSE256042_raw_counts_brain_GEO.txt.gz")
    df = df.drop(columns=["Symbol"])
    arm = {}
    for c in df.columns:
        if c.startswith("wt"):
            arm[c] = "H"
        elif c.startswith("etero") and c.endswith("b12"):
            arm[c] = "T"
        elif c.startswith("etero"):
            arm[c] = "D"
    return df, arm


def load_gse322851():
    """Trisomy 21 NPCs with inducible XIST silencing of one chromosome 21:
    euploid control (libraries AN4-AN6), trisomy 21 untreated (AN1-AN3),
    trisomy 21 with XIST induced by doxycycline (AN16-AN18); library names
    from the GEO descriptions, in sample order."""
    with gzip.open(RAW / "GSE322851" / "GSE322851_counts.txt.gz", "rt") as fh:
        df = pd.read_csv(fh, sep="\t", comment="#", index_col=0,
                         low_memory=False)
    df = df.drop(columns=["Chr", "Start", "End", "Strand", "Length"])
    arm = {}
    for c in df.columns:
        m = re.search(r"E250048544_.*-Poly-AN(\d+)_", c)
        if not m:
            continue
        k = int(m.group(1))
        arm[c] = ("D" if k in (1, 2, 3) else "H" if k in (4, 5, 6)
                  else "T" if k in (16, 17, 18) else "X")
    return df, arm


def load_gse305132(target):
    """Trisomy 21 NPCs (line C13) with ASOs lowering one chromosome-21 gene;
    disomic line C9 as healthy reference; both reference arms with the
    non-targeting ASO. target B1 (BACH1) or P1 (PKNOX1)."""
    df = _read(RAW / "GSE305132" / "GSE305132_counts_comb_bulk_in_vitro_ASO_exp.tsv.gz")
    df = df.drop(columns=["gene_name"])
    arm = {}
    for c in df.columns:
        if c.startswith("C9_NC_"):
            arm[c] = "H"
        elif c.startswith("C13_NC_"):
            arm[c] = "D"
        elif c.startswith(f"C13_{target}_"):
            arm[c] = "T"
    return df, arm


def load_gse246245():
    """Ts65Dn basal forebrain cholinergic neurons, maternal choline
    supplementation: 2N ChN (normal choline), Ts65Dn ChN, Ts65Dn ChP
    (supplemented); animal IDs end the GEO titles and name the columns."""
    with gzip.open(RAW / "GSE246245" / "GSE246245_count_matrix.txt.gz", "rt") as fh:
        df = pd.read_csv(fh, sep=r"\s+", index_col=0)
    arm = {}
    for g, (title, ch, _) in matrix_samples("GSE246245").items():
        aid = title.split(",")[-1].strip()
        geno, trt = ch.get("genotype", ""), ch.get("treatment", "")
        a = ("H" if geno == "2N" and trt == "ChN" else
             "D" if geno == "Ts65Dn" and trt == "ChN" else
             "T" if geno == "Ts65Dn" and trt == "ChP" else None)
        if a and aid in df.columns:
            arm[aid] = a
    return df, arm


def load_gse296095(batch):
    """Ts65Dn medial septal cholinergic neurons, aged, maternal choline
    supplementation, one sequencing batch at a time (batches 1 and 3 have at
    least three animals in every arm): 2N ChN, TS ChN, TS ChP; animal IDs
    start the GEO titles and name the columns."""
    with gzip.open(RAW / "GSE296095" / "GSE296095_Counts_all.txt.gz", "rt") as fh:
        df = pd.read_csv(fh, sep="\t", index_col=0)
    df.columns = [c.strip('"') for c in df.columns]
    arm = {}
    for g, (title, ch, _) in matrix_samples("GSE296095").items():
        aid = title.split(",")[0].strip()
        if ch.get("batch", "") != f"Batch {batch}":
            continue
        geno, trt = ch.get("genotype", ""), ch.get("treatment", "")
        a = ("H" if geno == "2N" and trt == "ChN" else
             "D" if geno == "TS" and trt == "ChN" else
             "T" if geno == "TS" and trt == "ChP" else None)
        if a and aid in df.columns:
            arm[aid] = a
    return df, arm


def load_gse240337(stage):
    """DEPDC5 knockout human NPCs (line D62; two guides pooled as the
    disease arm) with or without rapamycin, differentiated (DIFF) or not
    (noDIFF); GEO descriptions give the column IDs. Normalised counts."""
    df = _read(RAW / "GSE240337" / "GSE240337_NormalizedCounts.txt.gz", sep=",")
    arm = {}
    for g, (t, ch, desc) in matrix_samples("GSE240337").items():
        a = None
        if "_sgNTC_" in t and f"_{stage}_noRAPA_" in t:
            a = "H"
        elif "_sg2." in t and f"_{stage}_noRAPA_" in t:
            a = "D"
        elif "_sg2." in t and f"_{stage}_RAPA_" in t:
            a = "T"
        if a and desc in df.columns:
            arm[desc] = a
    return df, arm


def load_gse244285():
    """Satb2 conditional knockout primary cortical cultures, AAV re-expression
    of SATB2 (all with 1 h bicuculline): flx (control, GFP), cKO (GFP), cKO
    with AAV-SATB2."""
    df = _read(RAW / "GSE244285" / "GSE244285_Counts_SATB2_rescue.txt.gz")
    arm = {}
    for c in df.columns:
        a = {"flx": "H", "cKO": "D", "SATB2": "T"}.get(c.split("_")[0])
        if a:
            arm[c] = a
    return df, arm


def load_gse210117(sex):
    """Ts65Dn adult hippocampus with Brwd1 copy number restored
    (Ts65Dn;Ts65Dn/Brwd1+/-, 'CR'), one sex at a time: euploid (WT), Ts65Dn
    (TS), copy restored (CR)."""
    df = _read(RAW / "GSE210117" / "GSE210117_adult_hipp_featurecounts.txt.gz")
    df.columns = [c.strip() for c in df.columns]
    arm = {}
    for c in df.columns:
        m = re.match(rf"{sex}_(WT|TS|CR)_", c)
        if m:
            arm[c] = {"WT": "H", "TS": "D", "CR": "T"}[m.group(1)]
    return df, arm


def load_gse184615():
    """Prenatal ethanol (fetal alcohol spectrum disorder model) and
    postnatal environmental enrichment, hippocampus: control/control (CC),
    ethanol/control (EC), ethanol/enrichment (EE); TPM."""
    with gzip.open(RAW / "GSE184615" / "GSE184615_tpmdata.csv.gz", "rt") as fh:
        df = pd.read_csv(fh, index_col=0)
    arm = {}
    for c in df.columns:
        a = {"CC": "H", "EC": "D", "EE": "T"}.get(c[:2])
        if a:
            arm[c] = a
    return df, arm


def load_gse275547():
    """FOXG1 syndrome NSCs (patient W308X line, M) and its CRISPR-corrected
    isogenic line (R), each with the CRISPRa effector (MV), the no-effector
    control (NE) or untreated (NT); the codes are matched to the GEO titles
    (W308X CRISPRa / control / non-treated; iso ...). Healthy arm: corrected
    line with the control construct; untreated arm: patient line with the
    control construct; treated arm: patient line with CRISPRa of FOXG1."""
    df = pd.read_excel(RAW / "GSE275547" / "GSE275547_FOXG1_countmatrix2.xlsx",
                       index_col=0)
    arm = {}
    for c in df.columns:
        m = re.match(r"(M|R)_(MV|NE|NT)\d", str(c))
        if not m:
            continue
        a = {("R", "NE"): "H", ("M", "NE"): "D", ("M", "MV"): "T"}.get(
            (m.group(1), m.group(2)))
        if a:
            arm[c] = a
    return df, arm


# -------------------------------------------------------------- registry
# disease group by a fixed rule (plan section 2.3, G8): autism-associated
# when the causal gene is a SFARI gene, the CNV an autism CNV or the model an
# autism model; other NDD otherwise
V10_STUDIES = [
    NDDStudy("rtt_trehalose", "GSE271893", "Rett syndrome", "mouse",
             "primary cortical neurons", "trehalose", "pharmacological",
             "", {}, tissue="cortical neurons", group="autism-syndromic"),
    NDDStudy("ds_saha", "GSE328496", "Down syndrome", "mouse",
             "hippocampal neurons", "SAHA (HDAC inhibitor)", "pharmacological",
             "", {}, normalised=True, tissue="hippocampal neurons",
             group="other-ndd"),
    NDDStudy("sgs_aso30", "GSE315664", "Schinzel-Giedion syndrome (SETBP1)",
             "human", "iPSC-derived NPCs", "SETBP1-lowering ASO, 30 nM",
             "causal", "", {}, tissue="NPCs", group="autism-syndromic"),
    NDDStudy("sgs_aso50", "GSE315664", "Schinzel-Giedion syndrome (SETBP1)",
             "human", "iPSC-derived NPCs", "SETBP1-lowering ASO, 50 nM",
             "causal", "", {}, tissue="NPCs", group="autism-syndromic"),
    NDDStudy("kmt2a_rescue", "GSE271275", "Wiedemann-Steiner syndrome (KMT2A)",
             "mouse", "neural progenitors", "Cre restoration of Kmt2a",
             "causal", "", {}, tissue="NPCs", group="autism-syndromic"),
    NDDStudy("ds_tofa_hip", "GSE272694", "Down syndrome", "mouse",
             "hippocampus", "tofacitinib (JAK1/3 inhibitor)", "pharmacological",
             "", {}, tissue="hippocampus", group="other-ndd"),
    NDDStudy("ds_tofa_cx", "GSE272693", "Down syndrome", "mouse", "cortex",
             "tofacitinib (JAK1/3 inhibitor)", "pharmacological", "", {},
             tissue="cortex", group="other-ndd"),
    NDDStudy("tbx1_b12", "GSE256042", "22q11.2 deletion (Tbx1)", "mouse",
             "brain hemisphere", "vitamin B12", "pharmacological", "", {},
             tissue="brain hemisphere", group="autism-syndromic"),
    NDDStudy("ds_xist_npc", "GSE322851", "Down syndrome", "human",
             "iPSC-derived NPCs", "XIST silencing of chromosome 21", "causal",
             "", {}, tissue="NPCs", group="other-ndd"),
    NDDStudy("ds_bach1_aso", "GSE305132", "Down syndrome", "human",
             "iPSC-derived NPCs", "BACH1-lowering ASO", "causal", "", {},
             tissue="NPCs", group="other-ndd"),
    NDDStudy("ds_pknox1_aso", "GSE305132", "Down syndrome", "human",
             "iPSC-derived NPCs", "PKNOX1-lowering ASO", "causal", "", {},
             tissue="NPCs", group="other-ndd"),
    NDDStudy("ds_choline_bfcn", "GSE246245", "Down syndrome", "mouse",
             "basal forebrain cholinergic neurons",
             "maternal choline supplementation", "environmental", "", {},
             tissue="basal forebrain cholinergic neurons", group="other-ndd"),
    NDDStudy("ds_choline_msn1", "GSE296095", "Down syndrome", "mouse",
             "medial septal cholinergic neurons, batch 1",
             "maternal choline supplementation", "environmental", "", {},
             tissue="medial septal neurons", group="other-ndd"),
    NDDStudy("ds_choline_msn3", "GSE296095", "Down syndrome", "mouse",
             "medial septal cholinergic neurons, batch 3",
             "maternal choline supplementation", "environmental", "", {},
             tissue="medial septal neurons", group="other-ndd"),
    NDDStudy("depdc5_rapa_diff", "GSE240337", "DEPDC5-related epilepsy",
             "human", "differentiated NPCs", "rapamycin", "pharmacological",
             "", {}, normalised=True, tissue="differentiated NPCs",
             group="autism-syndromic"),
    NDDStudy("depdc5_rapa_npc", "GSE240337", "DEPDC5-related epilepsy",
             "human", "NPCs", "rapamycin", "pharmacological", "", {},
             normalised=True, tissue="NPCs", group="autism-syndromic"),
    NDDStudy("satb2_aav", "GSE244285", "SATB2-associated syndrome", "mouse",
             "primary cortical cultures", "AAV re-expression of SATB2",
             "causal", "", {}, tissue="cortical cultures",
             group="autism-syndromic"),
    NDDStudy("ds_brwd1_f", "GSE210117", "Down syndrome", "mouse",
             "hippocampus, female", "Brwd1 copy-number restoration", "causal",
             "", {}, tissue="hippocampus, female", group="other-ndd"),
    NDDStudy("ds_brwd1_m", "GSE210117", "Down syndrome", "mouse",
             "hippocampus, male", "Brwd1 copy-number restoration", "causal",
             "", {}, tissue="hippocampus, male", group="other-ndd"),
    NDDStudy("fasd_enrich", "GSE184615", "Fetal alcohol spectrum disorder",
             "mouse", "hippocampus", "environmental enrichment",
             "environmental", "", {}, normalised=True, tissue="hippocampus",
             group="other-ndd"),
    NDDStudy("foxg1_crispra", "GSE275547", "FOXG1 syndrome", "human",
             "NSCs", "CRISPRa of FOXG1", "causal", "", {}, tissue="NSCs",
             group="autism-syndromic"),
]

V10_LOADERS = {
    "rtt_trehalose": load_gse271893,
    "ds_saha": load_gse328496,
    "sgs_aso30": lambda: load_gse315664("30"),
    "sgs_aso50": lambda: load_gse315664("50"),
    "kmt2a_rescue": load_gse271275,
    "ds_tofa_hip": lambda: load_gse27269x("GSE272694", "HP"),
    "ds_tofa_cx": lambda: load_gse27269x("GSE272693", "CX"),
    "tbx1_b12": load_gse256042,
    "ds_xist_npc": load_gse322851,
    "ds_bach1_aso": lambda: load_gse305132("B1"),
    "ds_pknox1_aso": lambda: load_gse305132("P1"),
    "ds_choline_bfcn": load_gse246245,
    "ds_choline_msn1": lambda: load_gse296095(1),
    "ds_choline_msn3": lambda: load_gse296095(3),
    "depdc5_rapa_diff": lambda: load_gse240337("DIFF"),
    "depdc5_rapa_npc": lambda: load_gse240337("noDIFF"),
    "satb2_aav": load_gse244285,
    "ds_brwd1_f": lambda: load_gse210117("F"),
    "ds_brwd1_m": lambda: load_gse210117("M"),
    "fasd_enrich": load_gse184615,
    "foxg1_crispra": load_gse275547,
}

# single isogenic or patient lines: confounded like the version-9 human
# experiments (the paper's dagger)
V10_SINGLE_LINE = {"ds_xist_npc", "ds_bach1_aso", "ds_pknox1_aso",
                   "depdc5_rapa_diff", "depdc5_rapa_npc", "foxg1_crispra"}


if __name__ == "__main__":
    from ndd_datasets import build_frame
    for s in V10_STUDIES:
        df, arm = V10_LOADERS[s.key]()
        n = pd.Series(arm).value_counts().reindex(["H", "D", "T"]).fillna(0)
        lx, st = build_frame(df, arm, s.normalised, name=s.key)
        print(f"{s.key:<18}{s.accession:<11}{s.species:<7}"
              f"H{int(n['H']):>3} D{int(n['D']):>3} T{int(n['T']):>3}  genes "
              f"{lx.shape[0]:>6}  ids {str(lx.index[0])[:22]}")
