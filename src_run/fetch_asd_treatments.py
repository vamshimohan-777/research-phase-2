"""Download the deposited counts and sample annotations of the autism-model
treatment experiments added for the Molecular Autism cohort.

    python fetch_asd_treatments.py    ->  data/raw/<file>, data/raw/<GSE>_series_matrix.txt.gz

Files already present are not fetched again. Archives (RAW.tar) are unpacked
into their own directory, data/raw/<GSE>_raw/.
"""
from __future__ import annotations

import gzip
import io
import tarfile
import time
import urllib.request

from config import DATA_RAW

FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"

FILES = {
    "GSE300534": ["GSE300534_RTT271_counts.txt.gz"],
    "GSE260963": ["GSE260963_raw_counts.txt.gz"],
    "GSE180630": ["GSE180630_Raw_Counts_Quantify_to_annotation_model_Partek_"
                  "E_M_Gene_counts_-_Genecode.csv.gz"],
    "GSE151222": ["GSE151222_RAW.tar"],
    "GSE155291": ["GSE155291_CPM_value_matrix.txt.gz", "GSE155291_RAW.tar"],
    "GSE295664": ["GSE295664_Counts.xlsx"],
    "GSE198403": ["GSE198403_read_count.csv.gz"],
    "GSE287731": ["GSE287731_il17_counts.txt.gz"],
    "GSE252400": ["GSE252400_Complte_Data_TPM.csv.gz"],
    "GSE189653": ["GSE189653_processed_data_DESeq_count.txt.gz"],
    "GSE319851": ["GSE319851_Angelman_WT_allGenes_Cortex.txt.gz"],
    "GSE252135": ["GSE252135_GeneExpression_mm10_ProcessedData_raw_counts.xlsx"],
    "GSE271821": ["GSE271821_gene_fpkm.txt.gz"],
    "GSE324679": ["GSE324679_BTBR_counts.txt.gz"],
    "GSE307181": ["GSE307181_normalized_counts_all_samples.txt.gz"],
    "GSE293296": ["GSE293296_raw_counts_htr.csv.gz"],
    "GSE285032": ["GSE285032_FX_synaptoneurosomes_gene_counts.txt.gz"],
    # MECP2 duplication, genetic rescue and antisense (Sztainberg 2015)
    "GSE71229": ["GSE71229_RAW.tar"],
    "GSE71233": ["GSE71233_RAW.tar"],
    "GSE71234": ["GSE71234_RAW.tar"],
    # human cell models
    "GSE268177": ["GSE268177_RAW.tar"],
    "GSE325168": ["GSE325168_raw_counts_All_Samples.txt.gz"],
    "GSE277844": ["GSE277844_raw_counts.txt.gz"],
    "GSE239412": ["GSE239412_raw_counts.txt.gz"],
    "GSE211063": ["GSE211063_m.genes.fpkm_tracking.gz"],
    "GSE277121": ["GSE277121_expression_matrix_raw.txt.gz"],
}


def get(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "asd-treatment-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=300) as fh:
                return fh.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def matrix(gse):
    out = DATA_RAW / f"{gse}_series_matrix.txt.gz"
    if out.exists():
        return
    base = f"{FTP}/{gse[:-3]}nnn/{gse}/matrix/"
    html = get(base).decode("utf-8", "replace")
    import re
    names = re.findall(r'href="(GSE\d+(?:-GPL\d+)?_series_matrix\.txt\.gz)"',
                       html)
    # several platforms: concatenate their sample columns later; keep the first
    # file under the plain name and the others alongside
    for i, name in enumerate(names):
        raw = get(base + name)
        dest = out if i == 0 else DATA_RAW / name
        dest.write_bytes(raw)


def head(path, n=3):
    if path.suffix == ".xlsx":
        import pandas as pd
        x = pd.read_excel(path, nrows=n)
        return f"xlsx columns: {list(x.columns)[:12]}"
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", errors="replace") as fh:
        lines = [next(fh, "")[:300] for _ in range(n)]
    return "".join(lines)


if __name__ == "__main__":
    for gse, files in FILES.items():
        matrix(gse)
        for f in files:
            dest = DATA_RAW / f
            if not dest.exists():
                url = f"{FTP}/{gse[:-3]}nnn/{gse}/suppl/{f}"
                dest.write_bytes(get(url))
            if f.endswith("_RAW.tar"):
                d = DATA_RAW / f"{gse}_raw"
                d.mkdir(exist_ok=True)
                with tarfile.open(dest) as t:
                    members = [m for m in t.getmembers() if m.isfile()
                               and "/" not in m.name and ".." not in m.name]
                    t.extractall(d, members=members)
                print(f"{gse}: {len(members)} files in {d.name}: "
                      f"{[m.name for m in members[:4]]}")
            else:
                print(f"{gse}: {f} ({dest.stat().st_size // 1024} KB)\n"
                      f"{head(dest)}")
        time.sleep(0.5)
