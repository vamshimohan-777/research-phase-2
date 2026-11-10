"""Search GEO for neurodevelopmental-disorder rescue experiments.

Inclusion target: a series with (a) a healthy/wild-type arm, (b) a disease
arm, (c) an arm in which the causal defect is corrected or a therapy applied,
and (d) processed counts deposited as a supplementary file, so the three-arm
structure can be reanalysed without realigning reads.
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request

from config import LOGS

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"

QUERIES = {
    "rett": '("Rett syndrome"[All Fields] OR Mecp2[All Fields]) AND '
            '(rescue[All Fields] OR reactivation[All Fields] OR '
            'restoration[All Fields] OR treated[All Fields])',
    "fragile_x": '(FMR1[All Fields] OR "fragile X"[All Fields]) AND '
                 '(rescue[All Fields] OR reactivation[All Fields] OR '
                 'treated[All Fields])',
    "angelman": '(UBE3A[All Fields] OR Angelman[All Fields]) AND '
                '(rescue[All Fields] OR reactivation[All Fields] OR '
                'antisense[All Fields] OR treated[All Fields])',
    "sma": '("spinal muscular atrophy"[All Fields] OR SMN2[All Fields]) AND '
           '(antisense[All Fields] OR rescue[All Fields] OR '
           'nusinersen[All Fields] OR treated[All Fields])',
    "smith_magenis": '(Rai1[All Fields] OR "Smith-Magenis"[All Fields]) AND '
                     '(rescue[All Fields] OR reactivation[All Fields])',
    "dravet": '(Scn1a[All Fields] OR Dravet[All Fields]) AND '
              '(rescue[All Fields] OR antisense[All Fields] OR '
              'treated[All Fields])',
    "tuberous_sclerosis": '(Tsc1[All Fields] OR Tsc2[All Fields] OR '
                          '"tuberous sclerosis"[All Fields]) AND '
                          '(rescue[All Fields] OR rapamycin[All Fields] OR '
                          'treated[All Fields])',
    "phelan_mcdermid": '(Shank3[All Fields] OR "Phelan-McDermid"[All Fields]) '
                       'AND (rescue[All Fields] OR reactivation[All Fields])',
}

BASE_FILTER = (' AND "expression profiling by high throughput sequencing"'
               '[DataSet Type]')


def ascii_safe(s: str) -> str:
    """The Windows console is cp1252; GEO titles are not."""
    return s.encode("ascii", "replace").decode("ascii")


def get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "rescue-audit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        return fh.read().decode("utf-8", errors="replace")


def esearch(term: str, retmax: int = 40):
    url = (f"{EUTILS}/esearch.fcgi?db=gds&retmode=json&retmax={retmax}"
           f"&term={urllib.parse.quote(term)}")
    return json.loads(get(url)).get("esearchresult", {}).get("idlist", [])


def esummary(ids):
    if not ids:
        return {}
    url = (f"{EUTILS}/esummary.fcgi?db=gds&retmode=json"
           f"&id={','.join(ids)}")
    return json.loads(get(url)).get("result", {})


def suppl_files(gse: str):
    """List supplementary filenames for a series, from the GEO FTP index."""
    n = gse[:-3] + "nnn"
    url = f"{FTP}/{n}/{gse}/suppl/"
    try:
        html = get(url)
    except Exception:
        return []
    names = re.findall(r'href="([^"]+)"', html)
    return [x for x in names if not x.startswith(("/", "?", "http"))]


COUNTY = re.compile(r"count|fpkm|tpm|rpkm|cpm|expression|matrix|genes?\.",
                    re.I)


if __name__ == "__main__":
    rows = []
    for tag, q in QUERIES.items():
        ids = esearch(q + BASE_FILTER)
        summ = esummary(ids)
        print(f"\n=== {tag}: {len(ids)} series ===")
        for i in ids:
            d = summ.get(i)
            if not isinstance(d, dict):
                continue
            acc = d.get("accession", "")
            if not acc.startswith("GSE"):
                continue
            n = int(d.get("n_samples", 0) or 0)
            title = (d.get("title") or "").strip()
            org = d.get("taxon", "")
            if n < 6:
                continue
            rows.append(dict(tag=tag, gse=acc, n=n, organism=org,
                             title=title))
            print(ascii_safe(f"  {acc:<12} n={n:<4} {org[:22]:<22} {title[:70]}"))
        time.sleep(0.4)

    print("\n\nChecking which have processed count files deposited...\n")
    keep = []
    for r in rows:
        files = suppl_files(r["gse"])
        counts = [f for f in files if COUNTY.search(f)]
        r["suppl"] = files
        r["count_files"] = counts
        if counts:
            keep.append(r)
            print(ascii_safe(f"  {r['gse']:<12} n={r['n']:<4} "
                              f"{r['tag']:<18} {counts[:2]}"))
        time.sleep(0.25)

    (LOGS / "ndd_dataset_search.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{len(keep)} of {len(rows)} series have processed count files")
    print(f"written -> {LOGS / 'ndd_dataset_search.json'}")
