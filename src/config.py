"""Project configuration: paths, interpreter, and the GSE290979 sample table.

The sample table is built *from the downloaded series matrix*, never hardcoded,
so that the treated/scramble label conflict documented in `resolve_labels.py`
is reproduced exactly as GEO serves it.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGDIR = RESULTS / "figures"
TABDIR = RESULTS / "tables"
LOGS = ROOT / "logs"

for _d in (DATA_RAW, DATA_PROC, RESULTS, FIGDIR, TABDIR, LOGS):
    _d.mkdir(parents=True, exist_ok=True)

SERIES_MATRIX = DATA_RAW / "GSE290979_series_matrix.txt.gz"
COUNT_MATRIX = DATA_RAW / "GSE290979_count_matrix.txt.gz"

RANDOM_SEED = 20261012

# Arm coding used throughout. H = healthy/control, D = disease untreated,
# T = disease + active therapy, S = disease + control oligo (scramble).
ARM_H, ARM_D, ARM_T, ARM_S = "H", "D", "T", "S"


def _series_field(txt: str, key: str) -> list[str]:
    """Return all tab-separated values for a `!key` line, quotes stripped."""
    out = []
    for line in txt.splitlines():
        if line.startswith(key + "\t"):
            vals = line.split("\t")[1:]
            out.append([v.strip().strip('"') for v in vals])
    return out


def load_sample_table():
    """Build the GSE290979 sample table with BOTH conflicting labelings.

    Returns a pandas DataFrame indexed by the count-matrix column name
    (BULK-SAM-###) with columns:
      gsm, title, library_name, cell_line, genotype,
      treatment_meta   -- from !Sample_characteristics 'treatment:' (== title)
      treatment_lib    -- parsed from the library name in !Sample_description
      donor            -- cell line (C1..C3 controls, S2/S3 SMA)
    """
    import pandas as pd

    txt = gzip.open(SERIES_MATRIX, "rt", errors="replace").read()

    titles = _series_field(txt, "!Sample_title")[0]
    gsms = _series_field(txt, "!Sample_geo_accession")[0]
    chars = _series_field(txt, "!Sample_characteristics_ch1")
    descs = _series_field(txt, "!Sample_description")

    cell_line, genotype, treatment_meta = None, None, None
    for row in chars:
        tag = row[0].split(":")[0].strip().lower()
        vals = [v.split(":", 1)[1].strip() for v in row]
        if tag == "cell line":
            cell_line = vals
        elif tag == "genotype":
            genotype = vals
        elif tag == "treatment":
            treatment_meta = vals

    # !Sample_description appears twice: "Library name: X" then the BULK-SAM id.
    libnames, bulkids = None, None
    for row in descs:
        if row[0].lower().startswith("library name"):
            libnames = [v.split(":", 1)[1].strip() for v in row]
        elif row[0].upper().startswith("BULK-SAM"):
            bulkids = [v.strip() for v in row]

    assert None not in (cell_line, genotype, treatment_meta, libnames, bulkids), \
        "series matrix missing an expected annotation field"

    def _treat_from_lib(lib: str) -> str:
        u = lib.upper()
        if "SCRAMBLE" in u:
            return "Scramble"
        if "R6-MO" in u or "R6MO" in u:
            return "R6-Mo"
        return "NT"

    df = pd.DataFrame(
        {
            "gsm": gsms,
            "title": titles,
            "library_name": libnames,
            "cell_line": cell_line,
            "genotype": genotype,
            "treatment_meta": treatment_meta,
            "treatment_lib": [_treat_from_lib(x) for x in libnames],
        },
        index=pd.Index(bulkids, name="sample"),
    )
    df["donor"] = df["cell_line"]
    df["label_conflict"] = df["treatment_meta"] != df["treatment_lib"]
    return df


def arm_from_treatment(genotype: str, treatment: str) -> str:
    """Map (genotype, treatment) onto the H/D/T/S arm coding."""
    if genotype.upper() in ("CTRL", "WT", "CONTROL"):
        return ARM_H
    if treatment == "NT":
        return ARM_D
    if treatment == "R6-Mo":
        return ARM_T
    if treatment == "Scramble":
        return ARM_S
    raise ValueError(f"unmapped arm: {genotype!r}/{treatment!r}")
