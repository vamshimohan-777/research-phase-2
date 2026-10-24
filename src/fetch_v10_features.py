"""Download the gene-property sources and the large-cohort autism statistics
of analysis plan v10 (sections 2.3 and 2.4) into data/raw/v10 (network).

Each source goes into its own directory; sizes and SHA-256 checksums are
written to logs/v10_downloads.json so that the paper can cite exactly what
was used. Files already present are not fetched again.

    python fetch_v10_features.py [item ...]
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request

from config import DATA_RAW, LOGS

OUT = DATA_RAW / "v10"
SPR = "https://media.springernature.com/original/springer-static/esm/"
EPMC = "https://europepmc.org/api/fulltextRepo?"
ALLEN = "https://idk-etl-prod-download-bucket.s3.amazonaws.com/"


def biomart(dataset, attributes):
    """A BioMart query URL returning a tab-separated table with a header."""
    attrs = "".join(f'<Attribute name="{a}"/>' for a in attributes)
    xml = ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
           '<Query virtualSchemaName="default" formatter="TSV" header="1" '
           'uniqueRows="1" datasetConfigVersion="0.6">'
           f'<Dataset name="{dataset}" interface="default">{attrs}'
           '</Dataset></Query>')
    return ("https://www.ensembl.org/biomart/martservice?query="
            + urllib.parse.quote(xml))


GENE_ATTRS = ["ensembl_gene_id", "external_gene_name", "gene_biotype",
              "chromosome_name", "start_position", "end_position",
              "percentage_gene_gc_content", "transcript_count",
              "entrezgene_id"]

ITEMS = {
    # (directory, file name, url)
    "gencode_human": ("gencode", "gencode.v46.basic.annotation.gtf.gz",
                      "https://ftp.ebi.ac.uk/pub/databases/gencode/"
                      "Gencode_human/release_46/"
                      "gencode.v46.basic.annotation.gtf.gz"),
    "gencode_mouse": ("gencode", "gencode.vM35.basic.annotation.gtf.gz",
                      "https://ftp.ebi.ac.uk/pub/databases/gencode/"
                      "Gencode_mouse/release_M35/"
                      "gencode.vM35.basic.annotation.gtf.gz"),
    "ncbi_mouse": ("ncbi", "Mus_musculus.gene_info.gz",
                   "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/"
                   "Mammalia/Mus_musculus.gene_info.gz"),
    "biomart_human": ("biomart", "human_genes.tsv",
                      biomart("hsapiens_gene_ensembl", GENE_ATTRS)),
    "biomart_mouse": ("biomart", "mouse_genes.tsv",
                      biomart("mmusculus_gene_ensembl", GENE_ATTRS)),
    "biomart_orthologs": ("biomart", "mouse_human_orthologs.tsv",
                          biomart("mmusculus_gene_ensembl",
                                  ["ensembl_gene_id",
                                   "hsapiens_homolog_ensembl_gene",
                                   "hsapiens_homolog_associated_gene_name",
                                   "hsapiens_homolog_orthology_type",
                                   "hsapiens_homolog_perc_id"])),
    "allen_means": ("allen_ctx_hpf_smartseq", "trimmed_means.csv",
                    ALLEN + "aibs_mouse_ctx-hpf_smart-seq/trimmed_means.csv"),
    "allen_meta": ("allen_ctx_hpf_smartseq", "metadata.csv",
                   ALLEN + "aibs_mouse_ctx-hpf_smart-seq/metadata.csv"),
    "syngo": ("syngo", "syngo1.3_complete_data.zip",
              "https://www.syngoportal.org/data/syngo1.3_complete_data.zip"),
    "clingen": ("clingen", "ClinGen_gene_curation_list_GRCh38.tsv",
                "https://ftp.clinicalgenome.org/"
                "ClinGen_gene_curation_list_GRCh38.tsv"),
    "g2p_dd": ("gene2phenotype", "G2P_DD.csv",
               "https://www.ebi.ac.uk/gene2phenotype/api/panel/DD/download/"),
    "darnell2011_s2": ("darnell2011", "NIHMS314927-supplement-Suppl_Table_S2A-C.xls",
                       EPMC + "pmcId=PMC3232425&type=FILE&fileName="
                       "NIHMS314927-supplement-Suppl_Table_S2A-C.xls&mimeType="
                       "application/vnd.ms-excel&version=1&pmc_pageType=supp"
                       "&pmc_domain=hhmipa"),
    "gabel2015_t3": ("gabel2015", "41586_2015_BFnature14319_MOESM44_ESM.xlsx",
                     SPR + "art%3A10.1038%2Fnature14319/MediaObjects/"
                     "41586_2015_BFnature14319_MOESM44_ESM.xlsx"),
    "cotney2015_d1": ("cotney2015", "41467_2015_BFncomms7404_MOESM1023_ESM.xlsx",
                      SPR + "art%3A10.1038%2Fncomms7404/MediaObjects/"
                      "41467_2015_BFncomms7404_MOESM1023_ESM.xlsx"),
    "gandal2022_d1": ("gandal2022", "41586_2022_5377_MOESM3_ESM.xlsx",
                      SPR + "art%3A10.1038%2Fs41586-022-05377-7/MediaObjects/"
                      "41586_2022_5377_MOESM3_ESM.xlsx"),
    "gandal2022_d3": ("gandal2022", "41586_2022_5377_MOESM5_ESM.xlsx",
                      SPR + "art%3A10.1038%2Fs41586-022-05377-7/MediaObjects/"
                      "41586_2022_5377_MOESM5_ESM.xlsx"),
    "gandal2022_d5": ("gandal2022", "41586_2022_5377_MOESM7_ESM.xlsx",
                      SPR + "art%3A10.1038%2Fs41586-022-05377-7/MediaObjects/"
                      "41586_2022_5377_MOESM7_ESM.xlsx"),
    "parikshak2016_t1": ("parikshak2016",
                         "41586_2016_BFnature20612_MOESM113_ESM.xlsx",
                         SPR + "art%3A10.1038%2Fnature20612/MediaObjects/"
                         "41586_2016_BFnature20612_MOESM113_ESM.xlsx"),
    "parikshak2016_t2": ("parikshak2016",
                         "41586_2016_BFnature20612_MOESM114_ESM.xlsx",
                         SPR + "art%3A10.1038%2Fnature20612/MediaObjects/"
                         "41586_2016_BFnature20612_MOESM114_ESM.xlsx"),
}


def fetch(url, dest, tries=4, timeout=600):
    tmp = dest.with_suffix(dest.suffix + ".part")
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "research-phase-2 (rescue v10 analysis)"})
            with urllib.request.urlopen(req, timeout=timeout) as r, \
                    open(tmp, "wb") as fh:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            tmp.replace(dest)
            return
        except Exception as e:                            # noqa: BLE001
            print(f"    attempt {k + 1} failed: {e!r}", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"could not fetch {url}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    want = sys.argv[1:] or list(ITEMS)
    man_path = LOGS / "v10_downloads.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    for key in want:
        sub, name, url = ITEMS[key]
        d = OUT / sub
        d.mkdir(parents=True, exist_ok=True)
        dest = d / name
        if not dest.exists():
            print(f"{key}: fetching {name}", flush=True)
            fetch(url, dest)
        else:
            print(f"{key}: present", flush=True)
        manifest[key] = dict(file=str(dest.relative_to(DATA_RAW)),
                             url=url if len(url) < 400 else url[:400] + "...",
                             bytes=dest.stat().st_size, sha256=sha256(dest),
                             fetched=dt.datetime.now(dt.timezone.utc)
                             .isoformat(timespec="seconds"))
        print(f"    {dest.stat().st_size / 1e6:.2f} MB", flush=True)
        man_path.write_text(json.dumps(manifest, indent=2))
    print(f"manifest -> {man_path}")
