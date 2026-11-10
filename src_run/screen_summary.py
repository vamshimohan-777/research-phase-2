"""Title, summary and overall design of named GEO series, for reading.

    python screen_summary.py GSE252400 GSE271821 ...
"""
from __future__ import annotations

import gzip
import io
import sys
import time

from find_asd_treatments import FTP, ascii_safe, get, listing


def series_text(gse):
    base = f"{FTP}/{gse[:-3]}nnn/{gse}/matrix/"
    for name in listing(base):
        if name.endswith("_series_matrix.txt.gz"):
            raw = get(base + name, raw=True)
            return gzip.open(io.BytesIO(raw), "rt", encoding="utf-8",
                             errors="replace").read()
    return ""


if __name__ == "__main__":
    for gse in sys.argv[1:]:
        txt = series_text(gse)
        out = [f"===== {gse}"]
        for line in txt.splitlines():
            if line.startswith(("!Series_title", "!Series_summary",
                                "!Series_overall_design",
                                "!Series_pubmed_id")):
                out.append("  " + line.split("\t", 1)[1].strip('"')[:900])
        print(ascii_safe("\n".join(out)))
        sys.stdout.flush()
        time.sleep(0.3)
