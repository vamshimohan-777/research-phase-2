"""Screen candidate NDD series for a usable three-arm rescue design.

For each accession, download the series matrix and print the sample
characteristics grouped into candidate arms, so that only series with a
healthy arm, a disease arm and a corrected/treated arm are carried forward.
"""
from __future__ import annotations

import gzip
import io
import re
import urllib.request
from collections import Counter

from config import DATA_RAW

FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"

CANDIDATES = {
    "GSE117511": "Rett, BET inhibitor rescue, human NPC",
    "GSE284678": "Angelman, UBE3A reinstatement, mouse",
    "GSE202179": "Fragile X, ASO rescue of FMR1 mis-splicing, human",
    "GSE202177": "Fragile X, ASO rescue of FMR1 mis-splicing, human",
    "GSE201672": "Fragile X, retinoic acid rescue, mouse",
    "GSE79951": "Top1 cKO, topotecan, mouse (Angelman-linked)",
    "GSE103553": "Ube3a transgenic / het, mouse",
    "GSE207181": "SMA, human",
    "GSE206400": "SMA, human/mouse",
    "GSE167762": "SMA",
    "GSE150510": "SMA",
    "GSE272214": "Dravet",
    "GSE171191": "Dravet",
    "GSE274328": "Tuberous sclerosis, iPSC",
    "GSE139683": "Phelan-McDermid",
    "GSE86001": "SMA, NVS-SM1 small molecule",
    "GSE94111": "SMA, PK4C9 small molecule",
}


def fetch_series_matrix(gse: str) -> str | None:
    local = DATA_RAW / f"{gse}_series_matrix.txt.gz"
    if local.exists():
        return gzip.open(local, "rt", errors="replace").read()
    n = gse[:-3] + "nnn"
    url = f"{FTP}/{n}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "audit/1.0"})
        with urllib.request.urlopen(req, timeout=120) as fh:
            raw = fh.read()
    except Exception as e:
        print(f"  [{gse}] could not fetch: {e}")
        return None
    local.write_bytes(raw)
    return gzip.open(io.BytesIO(raw), "rt", errors="replace").read()


def field(txt: str, key: str):
    out = []
    for line in txt.splitlines():
        if line.startswith(key + "\t"):
            out.append([v.strip().strip('"') for v in line.split("\t")[1:]])
    return out


def ascii_safe(s: str) -> str:
    return s.encode("ascii", "replace").decode("ascii")


if __name__ == "__main__":
    for gse, note in CANDIDATES.items():
        print("=" * 78)
        print(f"{gse}  --  {note}")
        print("=" * 78)
        txt = fetch_series_matrix(gse)
        if txt is None:
            print()
            continue

        title = field(txt, "!Series_title")
        if title:
            print("  series:", ascii_safe(title[0][0])[:100])

        titles = field(txt, "!Sample_title")
        n = len(titles[0]) if titles else 0
        print(f"  samples: {n}")

        chars = field(txt, "!Sample_characteristics_ch1")
        for row in chars:
            tag = row[0].split(":")[0].strip() if ":" in row[0] else "(untagged)"
            vals = [v.split(":", 1)[1].strip() if ":" in v else v for v in row]
            c = Counter(vals)
            if 1 < len(c) <= 12:
                pretty = ", ".join(f"{ascii_safe(k)} x{v}"
                                   for k, v in sorted(c.items()))
                print(f"    {ascii_safe(tag)[:22]:<24} {pretty[:110]}")

        if titles:
            tt = [ascii_safe(x) for x in titles[0]]
            print("  sample titles (first 10):")
            for x in tt[:10]:
                print(f"    - {x[:80]}")
        print()
