"""Download the count tables of the treatment experiments added in version 10
(analysis plan section 2.2; approved download batch B2) into
data/raw/v10_treat/<series>/, one directory per series, with sizes and
checksums appended to logs/v10_downloads.json.

    python fetch_v10_treatments.py
"""
from __future__ import annotations

import datetime as dt
import json

from config import DATA_RAW, LOGS
from fetch_v10_features import biomart, fetch, sha256

OUT = DATA_RAW / "v10_treat"
FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"

FILES = {
    "GSE328496": ["GSE328496_N_normalized_counts.txt.gz"],
    "GSE315664": ["GSE315664_rsem_raw_count.tsv.gz"],
    "GSE271275": ["GSE271275_RNA_seq_raw_counts.txt.gz"],
    "GSE272694": ["GSE272694_5xFAD_Dp16_Tofa_Hippocampus_GencodevM24_counts.txt.gz"],
    "GSE272693": ["GSE272693_5xFAD_Dp16_Tofa_Cortex_GencodevM24_counts.txt.gz"],
    "GSE256042": ["GSE256042_raw_counts_brain_GEO.txt.gz"],
    "GSE165660": ["GSE165660_count_all.txt.gz"],
    "GSE322851": ["GSE322851_counts.txt.gz"],
    "GSE305132": ["GSE305132_counts_comb_bulk_in_vitro_ASO_exp.tsv.gz"],
    "GSE246245": ["GSE246245_count_matrix.txt.gz"],
    "GSE296095": ["GSE296095_Counts_all.txt.gz"],
    "GSE240337": ["GSE240337_NormalizedCounts.txt.gz"],
    "GSE244285": ["GSE244285_Counts_SATB2_rescue.txt.gz"],
    "GSE210117": ["GSE210117_adult_hipp_featurecounts.txt.gz"],
    "GSE184615": ["GSE184615_tpmdata.csv.gz"],
    "GSE275547": ["GSE275547_FOXG1_countmatrix.xlsx",
                  "GSE275547_FOXG1_countmatrix2.xlsx"],
    # batch B3 (approved 21 Oct 2026): the behavioural cohort of GSE328496,
    # and two tables of GSE146728 (Kabuki syndrome mice, TAK-418)
    "GSE146728": ["GSE146728_WT_VEHvsMut_VEH.all.all_genes.txt.gz",
                  "GSE146728_WT_VEHvsMut_TAK.all.all_genes.txt.gz"],
}
FILES["GSE328496"] = FILES["GSE328496"] + [
    "GSE328496_normalized_counts_batch_CPM.txt.gz"]

if __name__ == "__main__":
    man_path = LOGS / "v10_downloads.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    jobs = [(gse, f, f"{FTP}/{gse[:-3]}nnn/{gse}/suppl/{f}")
            for gse, fs in FILES.items() for f in fs]
    jobs.append(("biomart", "rat_mouse_orthologs.tsv",
                 biomart("rnorvegicus_gene_ensembl",
                         ["ensembl_gene_id", "external_gene_name",
                          "mmusculus_homolog_ensembl_gene",
                          "mmusculus_homolog_associated_gene_name",
                          "mmusculus_homolog_orthology_type"])))
    for sub, name, url in jobs:
        d = OUT / sub
        d.mkdir(parents=True, exist_ok=True)
        dest = d / name
        if not dest.exists():
            print(f"{sub}: fetching {name}", flush=True)
            fetch(url, dest)
        manifest[f"treat_{sub}_{name}"] = dict(
            file=str(dest.relative_to(DATA_RAW)), url=url[:400],
            bytes=dest.stat().st_size, sha256=sha256(dest),
            fetched=dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds"))
        print(f"    {dest.stat().st_size / 1e6:.2f} MB", flush=True)
        man_path.write_text(json.dumps(manifest, indent=2))
    # series-matrix files stored for the arm assignments of the loaders
    # (kept with the user's approval of 21 Oct 2026)
    for mx in sorted(OUT.glob("GSE*/*_series_matrix.txt.gz")):
        manifest[f"treat_matrix_{mx.name}"] = dict(
            file=str(mx.relative_to(DATA_RAW)),
            url=f"{FTP}/{mx.parent.name[:-3]}nnn/{mx.parent.name}/matrix/"
                f"{mx.name}",
            bytes=mx.stat().st_size, sha256=sha256(mx))
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"manifest -> {man_path}")
