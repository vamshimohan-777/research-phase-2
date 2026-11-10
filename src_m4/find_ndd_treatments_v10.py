"""Screen GEO for treatment experiments in all neurodevelopmental disorders
(analysis plan v10, section 2.2): healthy, untreated-disease and
treated-disease groups of at least three units each, bulk RNA-seq, with
gene-level counts deposited.

The version-9 screen (find_asd_treatments.py) covered autism-associated
conditions. This one adds the other DSM-5 neurodevelopmental disorders, the
syndromes and genes with neurodevelopmental disorder as a core feature, and
the established environmental models. Series already screened in version 9
are not fetched again. Series-matrix files are read in memory (nothing is
stored), at most MAX_FETCH of them (the approved download batch B1).

    python find_ndd_treatments_v10.py
        -> logs/v10_ndd_treatment_screen.json, .txt, logs/v10_screen_queries.json
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time

from config import LOGS
from find_asd_treatments import (BASE, COUNTY, FTP, TREAT, ascii_safe,
                                 esearch, esummary, groups, listing,
                                 matrix_header)

MAX_FETCH = 400

GENES = ["Mecp2", "Fmr1", "Tsc1", "Tsc2", "Ube3a", "Shank3", "Tcf4", "Ehmt1",
         "Kmt2d", "Cdkl5", "Scn1a", "Scn2a", "Scn8a", "Stxbp1", "Kcnq2",
         "Kcnb1", "Slc6a1", "Grin2b", "Grin2a", "Syngap1", "Arid1b", "Chd8",
         "Chd2", "Nrxn1", "Cntnap2", "Foxg1", "Mef2c", "Dyrk1a", "Adnp",
         "Pten", "Nf1", "Nipbl", "Crebbp", "Ep300", "Rai1", "Cask", "Setd5",
         "Kdm5c", "Kdm6a", "Ash1l", "Kmt2c", "Kmt5b", "Myt1l", "Tbr1", "Auts2",
         "Cul3", "Pogz", "Ankrd11", "Nexmif", "Shank2", "Dlg4", "Iqsec2",
         "Hnrnph2", "Ctnnb1", "Dnmt3a", "Smarca2", "Smarcb1", "Arx", "Pcdh19",
         "Nlgn3", "Nlgn4", "Foxp1", "Foxp2", "Zbtb18", "Satb2", "Gria3",
         "Slc9a6", "Zeb2", "Mbd5", "Dup15q"]
SYNDROMES = ['"Rett syndrome"', '"fragile X"', "Angelman", '"Prader-Willi"',
             '"Down syndrome"', '"Williams syndrome"', '"tuberous sclerosis"',
             "Dravet", '"Phelan-McDermid"', '"Pitt-Hopkins"', "Kleefstra",
             "Kabuki", '"CDKL5 deficiency"', '"MECP2 duplication"',
             '"22q11.2"', '"16p11.2"', '"15q11"', '"Smith-Magenis"',
             '"Cornelia de Lange"', '"Rubinstein-Taybi"', '"Coffin-Siris"',
             '"Sotos syndrome"', '"Timothy syndrome"', '"Koolen-de Vries"',
             '"Wolf-Hirschhorn"', '"Kleefstra syndrome"']
NDD_TERMS = ['autism', 'autistic', '"intellectual disability"',
             '"developmental delay"', '"neurodevelopmental disorder"',
             '"attention deficit"', 'ADHD', '"learning disability"',
             'dyslexia', '"Tourette"', '"tic disorder"',
             '"developmental coordination"', '"language impairment"',
             '"developmental and epileptic encephalopathy"',
             '"epileptic encephalopathy"']
ENVIRONMENTAL = ['BTBR', '"valproic acid"', 'valproate',
                 '"maternal immune activation"', '"poly(I:C)"',
                 '"prenatal stress"', '"fetal alcohol"']


def any_of(terms):
    return "(" + " OR ".join(f"{t}[All Fields]" for t in terms) + ")"


GENE_CONTEXT = any_of(NDD_TERMS + ["Rett", '"fragile X"', "Angelman",
                                   "epilepsy", "neurodevelopmental"])
# genes in chunks of 25, so that no query URL grows past what E-utilities
# accepts in a GET request
QUERIES = {
    **{f"genes_{k + 1}": any_of(GENES[i:i + 25]) + " AND " + GENE_CONTEXT
       + " AND " + TREAT for k, i in enumerate(range(0, len(GENES), 25))},
    "syndromes": any_of(SYNDROMES) + " AND " + TREAT,
    "ndd_terms": any_of(NDD_TERMS) + " AND " + TREAT,
    "environmental": any_of(ENVIRONMENTAL) + " AND " + any_of(
        NDD_TERMS + ["neurodevelopmental", "social", "behavior"]) + " AND "
    + TREAT,
}


if __name__ == "__main__":
    prev = {c["gse"] for c in json.loads(
        (LOGS / "asd_treatment_screen.json").read_text())}
    run = dict(date=dt.datetime.now(dt.timezone.utc).isoformat(
        timespec="seconds"), base=BASE, queries=QUERIES,
        previously_screened=len(prev))
    if sys.argv[1:2] != ["rest"]:
        (LOGS / "v10_screen_queries.json").write_text(json.dumps(run, indent=1))
    seen, cands, hits = set(), [], {}
    for tag, q in QUERIES.items():
        ids = esearch(q + BASE, retmax=5000)
        hits[tag] = len(ids)
        summ = esummary(ids)
        print(f"{tag}: {len(ids)} series", flush=True)
        for i in ids:
            d = summ.get(i)
            if not isinstance(d, dict):
                continue
            acc = d.get("accession", "")
            n = int(d.get("n_samples", 0) or 0)
            if not acc.startswith("GSE") or acc in seen:
                continue
            seen.add(acc)
            cands.append(dict(tag=tag, gse=acc, n=n, taxon=d.get("taxon", ""),
                              title=(d.get("title") or "").strip(),
                              summary=(d.get("summary") or "").strip()[:600],
                              pdat=d.get("pdat", ""),
                              previously_screened=acc in prev))
        time.sleep(0.5)
    flow = dict(identified=len(cands),
                lt9_samples=sum(c["n"] < 9 for c in cands),
                previously_screened=sum(c["previously_screened"] and
                                        c["n"] >= 9 for c in cands))
    todo = [c for c in cands if c["n"] >= 9 and not c["previously_screened"]]
    # most recent first, so the cap (if hit) drops the oldest series
    todo.sort(key=lambda c: c["pdat"], reverse=True)
    flow["to_screen"] = len(todo)
    flow["cap"] = MAX_FETCH
    print(f"{len(cands)} series; {len(todo)} new with >= 9 samples", flush=True)

    # "rest": the series the first pass left out at the cap (approved as a
    # second batch of at most 66 series-matrix reads)
    rest = len(sys.argv) > 1 and sys.argv[1] == "rest"
    batch = todo[MAX_FETCH:] if rest else todo[:MAX_FETCH]
    out, lines = [], []
    for k, c in enumerate(batch):
        try:
            samples = matrix_header(c["gse"])
            lab, use = groups(samples)
            stem = c["gse"][:-3] + "nnn"
            files = listing(f"{FTP}/{stem}/{c['gse']}/suppl/")
        except Exception as e:                       # noqa: BLE001
            print(f"  {c['gse']}: {e}", flush=True)
            c.update(error=repr(e))
            out.append(c)
            continue
        big = sorted(((g, m) for g, m in lab.items() if m >= 3),
                     key=lambda t: -t[1])
        c.update(fields=use, groups=dict(lab), suppl=files,
                 count_files=[f for f in files if COUNTY.search(f)],
                 n_groups_ge3=len(big), samples=samples)
        out.append(c)
        lines.append("=" * 100)
        lines.append(f"{c['gse']}  [{c['tag']}]  n={c['n']}  {c['taxon']}  "
                     f"{c['pdat']}")
        lines.append(f"  {c['title']}")
        lines.append(f"  fields: {use}")
        for g, m in sorted(lab.items(), key=lambda t: -t[1])[:14]:
            lines.append(f"    {m:>3}  {g[:150]}")
        lines.append(f"  counts: {c['count_files'][:5]}")
        if k % 20 == 0:
            print(f"  screened {k + 1}/{min(len(todo), MAX_FETCH)}", flush=True)
        time.sleep(0.35)
    flow["screened"] = len(out)
    flow["three_groups_and_counts"] = sum(
        (c.get("n_groups_ge3", 0) >= 3) and bool(c.get("count_files"))
        for c in out)
    (LOGS / f"v10_ndd_treatment_screen{'_rest' if rest else ''}.json").write_text(
        json.dumps(dict(flow=flow, hits=hits, series=out), indent=1))
    (LOGS / f"v10_ndd_treatment_screen{'_rest' if rest else ''}.txt").write_text(
        ascii_safe("\n".join(lines)), encoding="utf-8")
    print(json.dumps(flow, indent=1))
