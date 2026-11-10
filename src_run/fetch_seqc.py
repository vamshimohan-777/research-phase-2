"""Download the SEQC/MAQC-III gene count tables used by run_seqc_mixtures.py
into data/raw/seqc (network).

GEO series GSE47774 (a subseries of the SEQC SuperSeries GSE47792) deposits
one table of gene counts per sequencing site: samples A (Universal Human
Reference RNA), B (Human Brain Reference RNA), C (3 parts A to 1 part B) and
D (1 part A to 3 parts B), four or five library replicates of each per site,
every library sequenced on several lanes. The six Illumina HiSeq sites and
the three SOLiD sites with five libraries per sample are fetched. GSE49712
holds A and B only and cannot be used for mixtures.

The tables count RefSeq transcripts, each read against every isoform it is
compatible with, so UCSC's hg19 refGene table (accession to gene symbol;
unchanged since August 2020) is fetched too, to keep one transcript per gene.

The files are as served on the day of download (the analysis used those of
15 October 2026); sizes and SHA-256 sums are printed.

    python fetch_seqc.py
"""
from __future__ import annotations

import hashlib
import urllib.request

from config import DATA_RAW

OUT = DATA_RAW / "seqc"
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE47nnn/GSE47774/suppl/"
SITES = ("ILM_AGR", "ILM_BGI", "ILM_CNL", "ILM_COH", "ILM_MAY", "ILM_NVS",
         "LIF_NWU", "LIF_PSU", "LIF_SQW")
REFGENE = OUT / "refGene.txt.gz"
REFGENE_URL = ("https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/"
               "refGene.txt.gz")


def path(site):
    return OUT / f"GSE47774_SEQC_{site}.txt.gz"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(path(s), BASE + path(s).name) for s in SITES]
    for dest, url in jobs + [(REFGENE, REFGENE_URL)]:
        if not dest.exists():
            req = urllib.request.Request(
                url, headers={"User-Agent": "rescue-resolution/1.0"})
            with urllib.request.urlopen(req, timeout=600) as fh:
                dest.write_bytes(fh.read())
        raw = dest.read_bytes()
        print(f"{dest.name}: {len(raw)} bytes, sha256 "
              f"{hashlib.sha256(raw).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
