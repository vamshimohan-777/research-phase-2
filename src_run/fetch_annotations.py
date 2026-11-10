"""Download the gene annotation tables used by run_gene_sets.py and
run_asd_large.py into data/raw/annot (network).

  SFARI Gene        autism risk genes and their scores (gene.sfari.org)
  gnomAD v2.1.1     loss-of-function constraint (LOEUF) by gene
  NCBI Gene         human gene table: Gene ID, symbol, chromosome, Ensembl ID

The files are as served on the day of download (the analysis used those of
15 October 2026); their sizes and SHA-256 sums are printed so a later run can
be compared with the one reported.

    python fetch_annotations.py
"""
from __future__ import annotations

import hashlib
import urllib.request

from config import DATA_RAW

OUT = DATA_RAW / "annot"
FILES = {
    "sfari_genes.csv": "https://gene.sfari.org/wp-content/themes/sfari-gene/"
                       "utilities/download-csv.php?api-endpoint=genes",
    "gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz":
        "https://storage.googleapis.com/gcp-public-data--gnomad/release/"
        "2.1.1/constraint/gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz",
    "Homo_sapiens.gene_info.gz": "https://ftp.ncbi.nlm.nih.gov/gene/DATA/"
                                 "GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = OUT / name
        if not dest.exists():
            req = urllib.request.Request(
                url, headers={"User-Agent": "rescue-resolution/1.0"})
            with urllib.request.urlopen(req, timeout=300) as fh:
                dest.write_bytes(fh.read())
        raw = dest.read_bytes()
        print(f"{name}: {len(raw)} bytes, sha256 "
              f"{hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()
