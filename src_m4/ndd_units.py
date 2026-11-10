"""The unit of replication of every sample in the 26 neurodevelopmental
datasets (analysis plan v10, section 3.2).

Each sample is assigned the independent biological unit it belongs to: the
individual (donor) for patient-derived lines and for tissue, the
independently derived clone for isogenic designs. Libraries that are
replicate cultures, differentiations or re-sequencing runs of one line or
clone share a unit. The rules below were written from the GEO sample titles,
characteristics and series design statements, one dataset at a time; each
carries the evidence it rests on. A dataset with fewer than three
independent units in either group is "insufficient units".

    python ndd_units.py  ->  results/tables/v10_unit_annotation.csv
                             results/tables/v10_unit_summary.csv
"""
from __future__ import annotations

import gzip
import re

import numpy as np
import pandas as pd

from config import DATA_PROC, TABDIR

# unit type of each dataset, and the evidence for it
DESIGN = {
    "GSE135131": ("isogenic edits in several lines",
                  "titles L1-L4: four lines, each control and CHRNA7 knockout, "
                  "two libraries per line and genotype"),
    "GSE133615": ("individuals", "characteristic 'individual'; iN_ prefix and "
                  "147 prefix name the same donors"),
    "GSE208574": ("individuals", "titles Control 1/2 and Proband 1/2"),
    "GSE46562": ("individuals", "titles are donor and clone codes; _dup marks "
                 "a second library of the same line"),
    "GSE125020": ("individuals", "one library per named donor"),
    "GSE102741": ("individuals", "characteristic brainid, one per sample"),
    "GSE142670": ("individuals", "titles F#### (donor) . cl# (clone)"),
    "GSE211154": ("individuals", "one library per brain"),
    "GSE236761": ("individuals", "one library per brain"),
    "GSE199910": ("replicate cultures of one line",
                  "H1 WT vs one CASK KO clone, replicates A-D"),
    "GSE115867": ("replicate cultures of one line",
                  "one WT and one CHMP1A-null line; groups mix day 14, day 38 "
                  "and SAG-treated organoids"),
    "GSE107878": ("replicate cultures of one line",
                  "design: 1 control and isogenic knockouts with 2-4 "
                  "replicates per sample"),
    "GSE190053": ("individuals", "titles CTRL7/9/11 and DSB2/3, three "
                  "libraries each"),
    "GSE117248": ("lines", "an isogenic hESC pair (four replicates each) and "
                  "two control and two FXS iPSC lines (three each)"),
    "GSE245515": ("isogenic clones", "LS200 clones C1, C2 (WT) and C13, C22 "
                  "(KO), libraries A/B"),
    "GSE135384": ("replicate cultures of one line",
                  "WA09 scramble vs shNUDT21, four replicates"),
    "GSE203647": ("replicate cultures of one line",
                  "design: independent cultures of isogenic CTL and NF1-mutant "
                  "microglia"),
    "GSE159392": ("individuals", "titles parent/patient #k, replicate 1-3"),
    "GSE159859": ("individuals", "titles parent/patient #k, replicate 1-3"),
    "GSE189121": ("individuals", "titles parent/patient #k, replicate A-C"),
    "GSE174043": ("replicate cultures of one line",
                  "one iPSC line, control vs knockdown, chromatin and total "
                  "RNA fractions"),
    "GSE222259": ("isogenic clones", "GM8330 edited lines, one library per "
                  "line name"),
    "GSE180185": ("replicate cultures of one line",
                  "H7 WT vs one SETBP1-KO line, differentiations A-C, each "
                  "sequenced in two runs (same library IDs)"),
    "GSE244091": ("lines", "control lines C1_2, 12C1, 426, PGP1 and 1; TSC2 "
                  "homozygous lines 2, 4, 6"),
    "GSE246135": ("isogenic clones", "design: 10 WT and 10 R149W colonies"),
    "GSE195505": ("replicate cultures of one line",
                  "one line TP190a, WT vs edited, four organoids each"),
}
# groups that mix conditions other than the contrast
MIXED = {"GSE115867": "day 14, day 38 and SAG treatment pooled",
         "GSE174043": "chromatin-associated and total RNA pooled"}


def unit_of(gse, title, chars, desc):
    t = title.strip()
    if gse == "GSE135131":
        m = re.search(r"(L\d)[-_](CTRL|CH)", t)
        return f"{m.group(1)}_{m.group(2)}"
    if gse == "GSE133615":
        ind = re.search(r"individual: ([^|]+)", chars).group(1).strip()
        ind = ind.replace("iN_", "")
        m = re.match(r"(\d+)X(\d+)_101", ind)
        if m:                         # deletion carriers: 14758X3 == 58X3
            return f"del_{m.group(1)[-2:]}X{m.group(2)}"
        return "ctl_" + ind.split("_")[0]
    if gse == "GSE208574":
        return re.match(r"(Control|Proband) \d", t).group(0)
    if gse == "GSE46562":
        base = t.replace("_dup", "")
        return re.sub(r"C\d+$", "", base)
    if gse in ("GSE125020", "GSE211154", "GSE236761"):
        return t.split(",")[0].split(" ")[0]
    if gse == "GSE102741":
        return re.search(r"brainid: (\d+)", chars).group(1)
    if gse == "GSE142670":
        return t.split(".")[0]
    if gse in ("GSE199910", "GSE115867", "GSE107878", "GSE135384",
               "GSE203647", "GSE174043", "GSE195505"):
        return None                   # one unit per genotype
    if gse == "GSE190053":
        return re.search(r"(CTRL\d+|DSB\d+)", t).group(1)
    if gse == "GSE117248":
        m = re.search(r"(Control|FXS) (\d+\.\d+)", t)
        if m:
            return f"{m.group(1)}_{m.group(2)}"
        return ("hESC_ctl" if t.startswith("Control") else "hESC_fxs")
    if gse == "GSE245515":
        return re.match(r"(LS200C\d+)", t).group(1)
    if gse in ("GSE159392", "GSE159859", "GSE189121"):
        return re.search(r"(parent|PTHS patient) #\d+", t).group(0)
    if gse == "GSE222259":
        return t.split(",")[0]
    if gse == "GSE180185":
        return None
    if gse == "GSE244091":
        # microglia_C1_2_1 -> C1_2, microglia_426_2 -> 426, microglia_4-3 -> 4
        s = t.replace("microglia_", "")
        return s.split("-")[0] if "-" in s else s.rsplit("_", 1)[0]
    if gse == "GSE246135":
        return t
    raise KeyError(gse)


def sample_info(gse):
    path = DATA_PROC / "corpus_matrix" / f"{gse}_series_matrix.txt.gz"
    rows, chars = {}, []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!series_matrix_table_begin"):
                break
            vals = [v.strip().strip('"') for v in line.rstrip("\n").split("\t")]
            if vals[0] == "!Sample_characteristics_ch1":
                chars.append(vals[1:])
            elif vals[0] in ("!Sample_title", "!Sample_geo_accession",
                             "!Sample_description") and vals[0] not in rows:
                rows[vals[0]] = vals[1:]
    acc = rows["!Sample_geo_accession"]
    out = {}
    for j, g in enumerate(acc):
        out[g] = (rows.get("!Sample_title", [""] * len(acc))[j],
                  " | ".join(c[j] for c in chars if j < len(c) and c[j]),
                  rows.get("!Sample_description", [""] * len(acc))[j])
    return out


def annotate():
    corpus = pd.read_csv(TABDIR / "v3_ndd_corpus.csv")
    rows = []
    for gse in corpus["gse"]:
        z = np.load(DATA_PROC / "ndd_corpus" / f"{gse}.npz", allow_pickle=False)
        info = sample_info(gse)
        for gsm, arm in zip(z["cols"].astype(str), z["arm"].astype(str)):
            title, chars, desc = info[gsm]
            u = unit_of(gse, title, chars, desc)
            rows.append(dict(gse=gse, gsm=gsm, arm=arm, title=title,
                             unit=f"{arm}:{u}" if u is not None else f"{arm}:all",
                             unit_type=DESIGN[gse][0]))
    ann = pd.DataFrame(rows)
    summ = []
    for gse, s in ann.groupby("gse", sort=False):
        uh = s.loc[s["arm"] == "H", "unit"].nunique()
        ud = s.loc[s["arm"] == "D", "unit"].nunique()
        summ.append(dict(gse=gse, unit_type=DESIGN[gse][0],
                         evidence=DESIGN[gse][1], libraries_H=int((s["arm"] == "H").sum()),
                         libraries_D=int((s["arm"] == "D").sum()), units_H=uh,
                         units_D=ud, sufficient=bool(min(uh, ud) >= 3),
                         mixed_conditions=MIXED.get(gse, "")))
    return ann, pd.DataFrame(summ)


if __name__ == "__main__":
    ann, summ = annotate()
    ann.to_csv(TABDIR / "v10_unit_annotation.csv", index=False)
    summ.to_csv(TABDIR / "v10_unit_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.drop(columns=["evidence"]).to_string(index=False))
