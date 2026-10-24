"""Downloads of amendment 1 to the version 10 plan, approved by the author on
22 October 2026 as batches D and E:

  D  Gene Ontology annotations from Ensembl BioMart (N2): gene, GO term and
     ontology for human and mouse, and the GO term names; stored gzipped
     under data/raw/v10/go/
  E  the mixology titration GSE64098 (N9): GSE64098_RAW.tar and the series
     matrix, under data/raw/v10_bench/GSE64098/

Each file is recorded in logs/v10_downloads.json (bytes, SHA-256, time).

    python fetch_v10_amendment.py [item ...]
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import shutil
import sys

from config import DATA_RAW, LOGS
from fetch_v10_features import biomart, fetch, sha256

GO_ATTRS = ["ensembl_gene_id", "go_id", "namespace_1003"]
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE64nnn/GSE64098"
ITEMS = {
    # key: (directory under data/raw, file name, url, gzip after fetching)
    "go_human": ("v10/go", "human_go.tsv", biomart("hsapiens_gene_ensembl",
                                                  GO_ATTRS), True),
    "go_mouse": ("v10/go", "mouse_go.tsv", biomart("mmusculus_gene_ensembl",
                                                  GO_ATTRS), True),
    "go_terms": ("v10/go", "go_terms.tsv", biomart("hsapiens_gene_ensembl",
                                                  ["go_id", "name_1006",
                                                   "namespace_1003"]), True),
    "mixology_raw": ("v10_bench/GSE64098", "GSE64098_RAW.tar",
                     f"{GEO}/suppl/GSE64098_RAW.tar", False),
    "mixology_matrix": ("v10_bench/GSE64098", "GSE64098_series_matrix.txt.gz",
                        f"{GEO}/matrix/GSE64098_series_matrix.txt.gz", False),
}


if __name__ == "__main__":
    want = sys.argv[1:] or list(ITEMS)
    man_path = LOGS / "v10_downloads.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    for key in want:
        sub, name, url, gz = ITEMS[key]
        d = DATA_RAW / sub
        d.mkdir(parents=True, exist_ok=True)
        dest = d / (name + ".gz" if gz else name)
        if not dest.exists():
            print(f"{key}: fetching {name}", flush=True)
            raw = d / name
            for mirror in ("www", "useast", "asia"):
                fetch(url.replace("https://www.ensembl.org",
                                  f"https://{mirror}.ensembl.org"), raw)
                # BioMart answers an outage with an HTML page: keep only
                # tables whose first line is the requested header
                first = raw.open("rb").read(200)
                if not gz or not first.lstrip().startswith(b"<"):
                    break
                print(f"    {mirror}: service page, trying a mirror",
                      flush=True)
                raw.unlink()
            else:
                raise RuntimeError(f"{key}: every BioMart mirror failed")
            if gz:
                with open(raw, "rb") as fi, gzip.open(dest, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                raw.unlink()
        else:
            print(f"{key}: present", flush=True)
        manifest[key] = dict(file=str(dest.relative_to(DATA_RAW)),
                             url=url if len(url) < 400 else url[:400] + "...",
                             bytes=dest.stat().st_size, sha256=sha256(dest),
                             batch="D" if key.startswith("go") else "E",
                             fetched=dt.datetime.now(dt.timezone.utc)
                             .isoformat(timespec="seconds"))
        print(f"    {dest.stat().st_size / 1e6:.2f} MB", flush=True)
        man_path.write_text(json.dumps(manifest, indent=2))
    print(f"manifest -> {man_path}")
