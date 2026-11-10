"""BibTeX entries for the references added in version 10, from PubMed by DOI,
and the PubMed IDs of the treatment series added in version 10 (from their
stored series matrices). Entries are printed for checking by eye before
they go into the manuscript's bibliography.

    python v10_refs.py > ../logs/v10_refs.bib
"""
from __future__ import annotations

import gzip
import json
import time
import urllib.parse
import urllib.request

from config import DATA_RAW
from pubmed_bib import bib, summary

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

DOIS = {
    "gadbury2008": "10.1371/journal.pgen.1000098",
    "franklin2014": "10.1016/j.csda.2013.10.018",
    "gerard2020": "10.1186/s12859-020-3450-9",
    "li2022": "10.1186/s13059-022-02648-4",
    "lazic2018": "10.1371/journal.pbio.2005282",
    "germain2017": "10.1016/j.stemcr.2017.05.012",
    "hart2013": "10.1089/cmb.2012.0283",
    "wu2015": "10.1093/bioinformatics/btu640",
    "vieth2017": "10.1093/bioinformatics/btx435",
    "lamb2006": "10.1126/science.1132939",
    "sirota2011": "10.1126/scitranslmed.3001318",
    "voineagu2011": "10.1038/nature10110",
    "parikshak2016": "10.1038/nature20612",
    "gandal2022": "10.1038/s41586-022-05377-7",
    "lundberg2020": "10.1038/s42256-019-0138-9",
    "darnell2011": "10.1016/j.cell.2011.06.013",
    "gabel2015": "10.1038/nature14319",
    "cotney2015": "10.1038/ncomms7404",
    "koopmans2019": "10.1016/j.neuron.2019.05.002",
    "thormann2019": "10.1038/s41467-019-10016-3",
    "rehm2015": "10.1056/NEJMsr1406261",
    "yao2021": "10.1016/j.cell.2021.04.021",
    "frankish2023": "10.1093/nar/gkac1071",
    "martin2023": "10.1093/nar/gkac958",
    "barnett2005": "10.1093/ije/dyh299",
    "smyth2005": "10.1093/bioinformatics/bti270",
}


def pmid_of(doi):
    url = (f"{EUTILS}/esearch.fcgi?db=pubmed&retmode=json&term="
           f"{urllib.parse.quote(doi)}[doi]")
    with urllib.request.urlopen(url, timeout=60) as r:
        ids = json.loads(r.read())["esearchresult"].get("idlist", [])
    return ids[0] if ids else None


def series_pmids():
    out = {}
    for p in sorted((DATA_RAW / "v10_treat").glob("GSE*/*_series_matrix.txt.gz")):
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("!Series_pubmed_id"):
                    out.setdefault(p.parent.name, set()).update(
                        v.strip().strip('"') for v in line.split("\t")[1:])
                if line.startswith("!series_matrix_table_begin"):
                    break
    return out


if __name__ == "__main__":
    for key, doi in DOIS.items():
        pmid = pmid_of(doi)
        time.sleep(0.4)
        if not pmid:
            print(f"% {key}: DOI {doi} not found in PubMed\n")
            continue
        s = summary(pmid)
        print(f"% {key} PMID {pmid}\n%   {s['title']}\n" + bib(key, s))
        time.sleep(0.4)
    for gse, ids in series_pmids().items():
        for pmid in sorted(ids):
            s = summary(pmid)
            print(f"% {gse} PMID {pmid}\n%   {s['title']}\n" +
                  bib(f"pub{gse}", s))
            time.sleep(0.4)
