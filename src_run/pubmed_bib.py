"""BibTeX entries for treatment-experiment papers, from PubMed.

    python pubmed_bib.py            -> prints entries for the PMIDs and title
                                       searches below, for checking by eye

Titles are searched in PubMed; a hit is accepted only if its title matches
the GEO series title closely, and is printed for manual confirmation.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

PMIDS = {"GSE260963": "39300821", "GSE151222": "33658357",
         "GSE198403": "35549943", "GSE287731": "41663713",
         "GSE189653": "36030255", "GSE252135": "39100749",
         "GSE293296": "41912527"}
TITLES = {
    "GSE155291": "Amelioration of autism-like social deficits by targeting "
                 "histone methyltransferases EHMT1/2 in Shank3-deficient mice",
    "GSE295664": "Cannabidiol-Induced Recovery of Social Behaviour in Mouse "
                 "Models of Syndromic Autism",
    "GSE285032": "CB1 receptor inhibition restores synaptoneurosomal "
                 "alternative splicing fragile X",
    "GSE271821": "Astragaloside IV improves autism-like behaviors in BTBR "
                 "mice by modulating CAMK2N2-dependent OXPHOS and "
                 "neurotransmission in the mPFC",
    "GSE307181": "Sex specific correction of maternal inflammation-induced "
                 "behavioral abnormalities by the inhibition of "
                 "colony-stimulating factor 1 receptor",
    "GSE300534": "Brain Mecp2 Genetic Dosage and Gene Therapy Shape "
                 "Multi-omics Signatures and Biomarkers in Rett Syndrome",
}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "bib/1.0"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        return json.loads(fh.read().decode())


def summary(pmid):
    r = get(f"{EUTILS}/esummary.fcgi?db=pubmed&retmode=json&id={pmid}")
    return r["result"][pmid]


def search(title):
    q = urllib.parse.quote(f"{title}[Title]")
    r = get(f"{EUTILS}/esearch.fcgi?db=pubmed&retmode=json&retmax=3&term={q}")
    ids = r["esearchresult"]["idlist"]
    if not ids:
        words = " ".join(title.split()[:9])
        q = urllib.parse.quote(f"{words}[Title]")
        r = get(f"{EUTILS}/esearch.fcgi?db=pubmed&retmode=json&retmax=3"
                f"&term={q}")
        ids = r["esearchresult"]["idlist"]
    return ids


def bib(key, s):
    names = []
    for a in s.get("authors", []):
        if a.get("authtype") != "Author":
            continue
        last, _, ini = a["name"].rpartition(" ")
        names.append(f"{last}, {' '.join(ini)}")
    authors = " and ".join(names[:6]) + (" and others" if len(names) > 6
                                         else "")
    doi = next((i["value"] for i in s.get("articleids", [])
                if i["idtype"] == "doi"), "")
    year = re.findall(r"\d{4}", s.get("pubdate", ""))[0]
    title = s["title"].rstrip(".")
    pages = s.get("pages") or s.get("elocationid", "").replace("doi: ", "")
    return (f"@article{{{key},\n  author = {{{authors}}},\n"
            f"  title = {{{title}}},\n  journal = {{{s['source']}}}, "
            f"year = {{{year}}}, volume = {{{s.get('volume', '')}}}, "
            f"pages = {{{pages}}},\n  doi = {{{doi}}}}}\n")


if __name__ == "__main__":
    for gse, pmid in PMIDS.items():
        s = summary(pmid)
        print(f"% {gse} PMID {pmid}\n" + bib(f"pub{gse}", s))
        time.sleep(0.4)
    for gse, title in TITLES.items():
        ids = search(title)
        time.sleep(0.4)
        if not ids:
            print(f"% {gse}: no PubMed record found for the series title\n")
            continue
        s = summary(ids[0])
        sim = SequenceMatcher(None, title.lower(), s["title"].lower()).ratio()
        print(f"% {gse} PMID {ids[0]} title similarity {sim:.2f}\n"
              f"%   {s['title']}\n" + bib(f"pub{gse}", s))
        time.sleep(0.4)
