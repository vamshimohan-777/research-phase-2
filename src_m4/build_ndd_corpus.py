"""Assemble a corpus of two-group human RNA-seq series from NDD studies.

Same curation rule and the same uniformly processed NCBI counts as
build_corpus.py, restricted by the GEO query to series that mention a
neurodevelopmental disorder or one of its genes. The design rule picks the
contrast; the disorder tag comes from the series title and summary. A series
already in the general corpus is kept in both, and flagged, so the two sets
can be analysed separately or together without double counting.

Run:  python build_ndd_corpus.py
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import build_corpus as bc
from config import DATA_PROC, LOGS

NDD_DIR = DATA_PROC / "ndd_corpus"
NDD_DIR.mkdir(parents=True, exist_ok=True)

# DSM-5 neurodevelopmental disorders and the monogenic syndromes most used as
# their models. Psychiatric disorders of later onset are deliberately left out.
TERMS = [
    '"autism"', '"autistic"', '"neurodevelopmental"',
    '"intellectual disability"', '"developmental delay"',
    '"attention deficit"', '"ADHD"',
    '"Rett"', '"MECP2"', '"fragile X"', '"FMR1"', '"Angelman"', '"UBE3A"',
    '"Dravet"', '"SCN1A"', '"SCN2A"', '"Phelan-McDermid"', '"SHANK3"',
    '"tuberous sclerosis"', '"TSC1"', '"TSC2"', '"CDKL5"', '"SYNGAP1"',
    '"CHD8"', '"Down syndrome"', '"trisomy 21"', '"Williams syndrome"',
    '"22q11"', '"Timothy syndrome"', '"Prader-Willi"', '"Kleefstra"',
    '"EHMT1"', '"ADNP"', '"Smith-Magenis"', '"RAI1"', '"Pitt-Hopkins"',
    '"TCF4"', '"Kabuki"', '"KMT2D"', '"Cornelia de Lange"', '"NIPBL"',
    '"microcephaly"', '"lissencephaly"', '"epileptic encephalopathy"',
    '"16p11.2"', '"15q11"', '"15q13"', '"NRXN1"', '"FOXG1"', '"ARID1B"',
    '"DYRK1A"', '"PTEN"', '"NF1"', '"neurofibromatosis"',
]

TAGS = [
    ("Rett syndrome", r"\brett\b|mecp2"),
    ("Fragile X syndrome", r"fragile x|\bfmr1\b|\bfxs\b"),
    ("Angelman syndrome", r"angelman|ube3a"),
    ("Dravet / SCN epilepsies", r"dravet|scn1a|scn2a|scn8a"),
    ("Phelan-McDermid syndrome", r"phelan|shank3|22q13"),
    ("Tuberous sclerosis", r"tuberous|\btsc[12]?\b"),
    ("CDKL5 deficiency", r"cdkl5"),
    ("SYNGAP1 disorder", r"syngap"),
    ("Down syndrome", r"down syndrome|trisomy 21|\bts21\b|\bt21\b"),
    ("Williams syndrome", r"williams"),
    ("22q11.2 deletion", r"22q11"),
    ("Timothy syndrome", r"timothy|cacna1c"),
    ("Prader-Willi syndrome", r"prader"),
    ("16p11.2 CNV", r"16p11"),
    ("15q CNV", r"15q1[13]"),
    ("Kleefstra syndrome", r"kleefstra|ehmt1"),
    ("ADNP syndrome", r"\badnp\b"),
    ("Smith-Magenis syndrome", r"smith.magenis|\brai1\b"),
    ("Pitt-Hopkins syndrome", r"pitt.hopkins|\btcf4\b"),
    ("Kabuki syndrome", r"kabuki|kmt2d"),
    ("Cornelia de Lange syndrome", r"cornelia|nipbl"),
    ("CHD8 / ASD genes", r"\bchd8\b|arid1b|dyrk1a|nrxn1|foxg1"),
    ("PTEN / NF1", r"\bpten\b|\bnf1\b|neurofibromatosis"),
    ("Microcephaly / cortical malformation",
     r"microcephal|lissenceph|cortical malformation"),
    ("Epileptic encephalopathy", r"epileptic encephalopathy"),
    ("Autism spectrum disorder", r"autis|\basd\b"),
    ("ADHD", r"attention.deficit|\badhd\b"),
    ("Intellectual disability / NDD",
     r"intellectual disability|neurodevelopment|developmental delay"),
]


def tag(text):
    t = text.lower()
    for name, rx in TAGS:
        if re.search(rx, t):
            return name
    return "unassigned"


def search_ndd(retmax=5000):
    term = ('"expression profiling by high throughput sequencing"'
            '[DataSet Type] AND "Homo sapiens"[Organism] AND gse[Entry Type]'
            ' AND "rnaseq counts"[Filter] AND (' + " OR ".join(TERMS) + ")")
    url = (f"{bc.EUTILS}/esearch.fcgi?db=gds&retmode=json&retmax={retmax}"
           f"&term={urllib.parse.quote(term)}")
    ids = json.loads(bc.get(url))["esearchresult"]["idlist"]
    out = []
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        res = json.loads(bc.get(f"{bc.EUTILS}/esummary.fcgi?db=gds&retmode="
                                f"json&id={','.join(chunk)}"))["result"]
        for k in chunk:
            d = res.get(k)
            if not isinstance(d, dict):
                continue
            acc = d.get("accession", "")
            n = int(d.get("n_samples", 0) or 0)
            if acc.startswith("GSE") and 2 * bc.MIN_ARM <= n <= 300:
                text = f"{d.get('title', '')} {d.get('summary', '')}"
                out.append(dict(gse=acc, n=n, title=d.get("title", ""),
                                disorder=tag(text)))
        time.sleep(0.35)
    return out


if __name__ == "__main__":
    t0 = time.time()
    cand_file = LOGS / "ndd_corpus_candidates.json"
    if cand_file.exists():
        cands = json.loads(cand_file.read_text())
    else:
        cands = search_ndd()
        cand_file.write_text(json.dumps(cands, indent=1))
    print(f"{len(cands)} candidate human NDD RNA-seq series "
          f"({time.time()-t0:.0f}s)", flush=True)

    bc.CORPUS = NDD_DIR                    # process() saves here
    general = {p.stem for p in (DATA_PROC / "corpus").glob("GSE*.npz")}
    by_gse = {c["gse"]: c for c in cands}
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(bc.process, r): r for r in cands}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            r["disorder"] = by_gse[r["gse"]]["disorder"]
            r["in_general_corpus"] = r["gse"] in general
            results.append(r)
            if k % 50 == 0:
                inc = sum(x["status"] == "included" for x in results)
                print(f"  {k:>5}/{len(cands)} processed, {inc} included "
                      f"({time.time()-t0:.0f}s)", flush=True)

    log = pd.DataFrame(results)
    log.to_csv(LOGS / "ndd_corpus_flow.csv", index=False)
    inc = log[log["status"] == "included"]
    print("\n" + "=" * 70)
    print("NDD CORPUS FLOW")
    print("=" * 70)
    print(f"  candidates                     : {len(log)}")
    for reason, n in log.loc[log["status"] == "excluded",
                             "reason"].value_counts().items():
        print(f"  excluded: {reason:<40} {n}")
    print(f"  INCLUDED                       : {len(inc)}")
    if len(inc):
        mn = inc[["n_H", "n_D"]].min(axis=1)
        print(f"  units per arm, median (range)  : {int(np.median(mn))} "
              f"({int(mn.min())}-{int(mn.max())})")
        print(f"  also in general corpus         : "
              f"{int(inc['in_general_corpus'].sum())}")
        print("\n  by disorder:")
        print(inc["disorder"].value_counts().to_string())
        print("\n  by contrast kind:")
        print(inc["kind"].value_counts().to_string())
    print(f"  elapsed                        : {time.time()-t0:.0f}s")
