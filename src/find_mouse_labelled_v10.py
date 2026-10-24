"""Screen GEO for the mouse labelled corpus (analysis plan v10, section 2.5;
amendment 1, N8): brain RNA-seq of mice carrying a mutation or copy-number
variant that causes a neurodevelopmental condition, against wild type, with
at least 4 animals per group and gene-level counts deposited.

  search   E-utilities search and summaries only (no file is read):
           -> logs/v10_mouse_screen_search.json, .txt
  screen   series-matrix headers read in memory (nothing stored) and the
           supplementary-file listings of the candidates, at most MAX_FETCH
           (an approved download batch)
           -> logs/v10_mouse_screen.json, .txt

Series used as treatment experiments are excluded, so that the calibration
data and the readings they calibrate do not overlap.

    python find_mouse_labelled_v10.py search|screen
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time

import gzip
import urllib.request

from config import LOGS
from find_asd_treatments import (COUNTY, FTP, ascii_safe, esearch, esummary,
                                 groups, listing)
from find_ndd_treatments_v10 import GENES

MAX_FETCH = 600
CNV = ['"16p11.2"', '"22q11.2"', '"15q11"', '"15q13.3"', '"Df(16)A"',
       '"Dp(16)"', '"1q21.1"', '"17q12"', '"Ts65Dn"', '"Dp(16)1Yey"',
       '"Ts1Cje"', '"Dup15q"', '"patDp"']
GENOTYPE = ('(knockout[All Fields] OR mutant[All Fields] OR '
            'heterozygous[All Fields] OR deletion[All Fields] OR '
            'null[All Fields] OR "wild type"[All Fields] OR '
            '"wild-type"[All Fields] OR haploinsufficient[All Fields] OR '
            'haploinsufficiency[All Fields] OR "conditional knockout"'
            '[All Fields] OR duplication[All Fields] OR '
            '"loss of function"[All Fields])')
BRAIN = ('(brain[All Fields] OR cortex[All Fields] OR cortical[All Fields] OR '
         'hippocampus[All Fields] OR hippocampal[All Fields] OR '
         'striatum[All Fields] OR striatal[All Fields] OR '
         'cerebellum[All Fields] OR cerebellar[All Fields] OR '
         '"prefrontal"[All Fields] OR forebrain[All Fields] OR '
         'amygdala[All Fields] OR hypothalamus[All Fields])')
BASE = (' AND "expression profiling by high throughput sequencing"'
        '[DataSet Type] AND gse[Entry Type] AND "Mus musculus"[Organism]')


def any_of(terms):
    return "(" + " OR ".join(f"{t}[All Fields]" for t in terms) + ")"


QUERIES = {
    **{f"genes_{k + 1}": any_of(GENES[i:i + 25]) + " AND " + GENOTYPE +
       " AND " + BRAIN for k, i in enumerate(range(0, len(GENES), 25))},
    "cnv": any_of(CNV) + " AND " + BRAIN,
}


def matrix_header(gse):
    """Sample titles and characteristics from every series-matrix file,
    streamed and read only up to the data table (nothing stored)."""
    stem = gse[:-3] + "nnn"
    base = f"{FTP}/{stem}/{gse}/matrix/"
    samples = []
    for name in listing(base):
        if not name.endswith("_series_matrix.txt.gz"):
            continue
        req = urllib.request.Request(base + name, headers={
            "User-Agent": "mouse-labelled-screen/1.0"})
        rows, chars = {}, []
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw in gzip.GzipFile(fileobj=resp):
                line = raw.decode("utf-8", "replace").rstrip(chr(13) + chr(10))
                if line.startswith("!series_matrix_table_begin"):
                    break
                if not line.startswith("!Sample_"):
                    continue
                key, *vals = line.split("\t")
                vals = [v.strip().strip('"') for v in vals]
                if key == "!Sample_characteristics_ch1":
                    chars.append(vals)
                elif key in ("!Sample_title", "!Sample_geo_accession",
                             "!Sample_source_name_ch1"):
                    rows[key] = vals
        n = len(rows.get("!Sample_geo_accession", []))
        for j in range(n):
            ch = {}
            for c in chars:
                v = c[j] if j < len(c) else ""
                if ":" in v:
                    k, val = v.split(":", 1)
                    ch[k.strip().lower()] = val.strip()
                elif v:
                    ch.setdefault("_", v)
            ch = {(f"ch_{k}" if k in ("gsm", "title", "source") else k): v
                  for k, v in ch.items()}
            samples.append(dict(gsm=rows["!Sample_geo_accession"][j],
                                title=rows.get("!Sample_title", [""] * n)[j],
                                source=rows.get("!Sample_source_name_ch1",
                                                [""] * n)[j], **ch))
    return samples


def treatment_series():
    from ndd_datasets import STUDIES
    from ndd_v10_datasets import V10_STUDIES
    return {s.accession for s in STUDIES + V10_STUDIES}


def search():
    used = treatment_series()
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
            if not acc.startswith("GSE") or acc in seen:
                continue
            seen.add(acc)
            cands.append(dict(tag=tag, gse=acc,
                              n=int(d.get("n_samples", 0) or 0),
                              title=(d.get("title") or "").strip(),
                              summary=(d.get("summary") or "").strip()[:600],
                              pdat=d.get("pdat", ""),
                              gpl=d.get("gpl", ""),
                              treatment_series=acc in used))
        time.sleep(0.5)
    keep = [c for c in cands if c["n"] >= 8 and not c["treatment_series"]]
    keep.sort(key=lambda c: c["pdat"], reverse=True)
    flow = dict(date=dt.datetime.now(dt.timezone.utc).isoformat(
        timespec="seconds"), identified=len(cands),
        lt8_samples=sum(c["n"] < 8 for c in cands),
        treatment_series=sum(c["treatment_series"] for c in cands),
        to_screen=len(keep))
    (LOGS / "v10_mouse_screen_search.json").write_text(json.dumps(
        dict(flow=flow, hits=hits, queries=QUERIES, series=keep), indent=1))
    lines = [f"{c['gse']}  n={c['n']}  {c['pdat']}  {c['title']}"
             for c in keep]
    (LOGS / "v10_mouse_screen_search.txt").write_text(
        ascii_safe("\n".join(lines)), encoding="utf-8")
    print(json.dumps(flow, indent=1))


def screen():
    s = json.loads((LOGS / "v10_mouse_screen_search.json").read_text())
    batch = s["series"][:MAX_FETCH]
    out, lines = [], []
    for k, c in enumerate(batch):
        try:
            samples = matrix_header(c["gse"])
            lab, use = groups(samples)
            stem = c["gse"][:-3] + "nnn"
            files = listing(f"{FTP}/{stem}/{c['gse']}/suppl/")
        except Exception as e:                       # noqa: BLE001
            c.update(error=repr(e))
            out.append(c)
            continue
        big = sorted(((g, m) for g, m in lab.items() if m >= 4),
                     key=lambda t: -t[1])
        c.update(fields=use, groups=dict(lab), suppl=files,
                 count_files=[f for f in files if COUNTY.search(f)],
                 n_groups_ge4=len(big), samples=samples)
        out.append(c)
        lines.append("=" * 100)
        lines.append(f"{c['gse']}  n={c['n']}  {c['pdat']}")
        lines.append(f"  {c['title']}")
        lines.append(f"  fields: {use}")
        for g, m in sorted(lab.items(), key=lambda t: -t[1])[:14]:
            lines.append(f"    {m:>3}  {g[:150]}")
        lines.append(f"  counts: {c['count_files'][:5]}")
        if k % 25 == 0:
            print(f"  screened {k + 1}/{len(batch)}", flush=True)
        time.sleep(0.35)
    flow = dict(s["flow"], screened=len(out),
                two_groups_ge4_and_counts=sum(
                    (c.get("n_groups_ge4", 0) >= 2) and bool(
                        c.get("count_files")) for c in out))
    (LOGS / "v10_mouse_screen.json").write_text(json.dumps(
        dict(flow=flow, series=out), indent=1))
    (LOGS / "v10_mouse_screen.txt").write_text(ascii_safe("\n".join(lines)),
                                               encoding="utf-8")
    print(json.dumps(flow, indent=1))


if __name__ == "__main__":
    {"search": search, "screen": screen}[sys.argv[1]]()
