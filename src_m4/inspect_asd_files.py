"""Look inside the downloaded treatment-experiment files (structure only)."""
from __future__ import annotations

import gzip
import sys

import pandas as pd

from config import DATA_RAW
from fetch_asd_treatments import FTP, get


def sample_table(gse):
    """GSM, title, source and characteristics from the series matrix."""
    paths = sorted(DATA_RAW.glob(f"{gse}*_series_matrix.txt.gz"))
    rows = []
    for p in paths:
        txt = gzip.open(p, "rt", encoding="utf-8", errors="replace").read()
        fields = {}
        chars = []
        for line in txt.splitlines():
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!Sample_"):
                continue
            key, *vals = line.split("\t")
            vals = [v.strip().strip('"') for v in vals]
            if key == "!Sample_characteristics_ch1":
                chars.append(vals)
            elif key in ("!Sample_geo_accession", "!Sample_title",
                         "!Sample_source_name_ch1", "!Sample_description"):
                fields.setdefault(key, vals)
        for j, gsm in enumerate(fields["!Sample_geo_accession"]):
            r = dict(gsm=gsm, title=fields["!Sample_title"][j],
                     source=fields.get("!Sample_source_name_ch1", [""])[j]
                     if "!Sample_source_name_ch1" in fields else "",
                     description=fields.get("!Sample_description",
                                            [""] * (j + 1))[j]
                     if "!Sample_description" in fields else "")
            for c in chars:
                if j < len(c) and ":" in c[j]:
                    k, v = c[j].split(":", 1)
                    r[k.strip().lower()] = v.strip()
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    for gse in sys.argv[1:]:
        print("=" * 100, "\n", gse)
        print(sample_table(gse).to_string(index=False)[:6000])
