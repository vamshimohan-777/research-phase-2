"""Post-process the survey: sample sizes from GEO, and replicate type.

For every paper with a transcriptomic rescue claim:
  * GEO accessions cited in the full text are resolved, and the per-group
    sample size is read from the series matrix: for the characteristics
    field that best describes the experimental conditions (two to eight
    levels, each on at least two samples), the median group size. This is
    more reliable than free-text extraction and is preferred when available.
  * Whether the sequencing replicates are technical (colonies, clones,
    wells, differentiations of one line) rather than independent animals or
    donors is flagged from the text, since that decides the analysis unit.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import time
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd

from config import DATA_PROC, LOGS

GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"
XML = DATA_PROC / "survey_xml"
TECH = re.compile(r"technical replicates?|single colon(?:y|ies)|clones? of (?:the|a|one)"
                  r"|independent differentiations?|(?:three|two|four|\d) wells|"
                  r"same (?:cell )?line|isogenic (?:clones|lines) derived", re.I)


def get(url, timeout=90):
    for k in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rescue-survey/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                return fh.read()
        except Exception:
            if k == 2:
                raise
            time.sleep(2 * (k + 1))


def plain(pmcid):
    t = (XML / f"{pmcid}.xml").read_text(encoding="utf-8", errors="replace")
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


def geo_group_size(gse):
    """Median group size from the most condition-like characteristics field."""
    stem = gse[:-3] + "nnn"
    try:
        raw = get(f"{GEO_FTP}/{stem}/{gse}/matrix/{gse}_series_matrix.txt.gz")
    except Exception:
        return None
    txt = gzip.open(io.BytesIO(raw), "rt", errors="replace").read()
    rows = [[v.strip().strip('"') for v in line.split("\t")[1:]]
            for line in txt.splitlines()
            if line.startswith("!Sample_characteristics_ch1\t")]
    titles = [[v.strip().strip('"') for v in line.split("\t")[1:]]
              for line in txt.splitlines() if line.startswith("!Sample_title\t")]
    best = None
    for row in rows:
        vals = [v.split(":", 1)[1].strip() if ":" in v else v for v in row]
        c = Counter(vals)
        if 2 <= len(c) <= 8 and min(c.values()) >= 2:
            score = len(c)          # prefer the field defining most groups
            med = float(np.median(list(c.values())))
            if best is None or score > best[0]:
                best = (score, med, len(vals))
    if best is None and titles:
        # fall back to titles with a trailing replicate index stripped
        stems = [re.sub(r"[\s_\-]*(?:rep(?:licate)?)?[\s_\-]*\d+$", "", t, flags=re.I)
                 for t in titles[0]]
        c = Counter(stems)
        if 2 <= len(c) <= 12 and min(c.values()) >= 2:
            best = (len(c), float(np.median(list(c.values()))), len(stems))
    return None if best is None else dict(n_groups=best[0], geo_n_per_group=best[1],
                                          geo_n_samples=best[2])


if __name__ == "__main__":
    d = json.loads((LOGS / "survey_mined.json").read_text(encoding="utf-8"))
    pos = [r for r in d if (r.get("n_claims") or 0) > 0]
    print(f"{len(pos)} papers with a transcriptomic rescue claim")
    out = []
    for k, r in enumerate(pos, 1):
        t = plain(r["pmcid"])
        gses = sorted(set(re.findall(r"GSE\d{4,7}", t)))
        g = None
        for gse in gses[:3]:
            g = geo_group_size(gse)
            if g:
                g["gse"] = gse
                break
        rec = dict(r)
        rec.update(gses=gses, technical_replicates=bool(TECH.search(t)))
        if g:
            rec.update(g)
        # best available n per arm: GEO first, then the text
        rec["n_best"] = (g["geo_n_per_group"] if g else r.get("n_per_arm"))
        rec["n_source"] = "GEO" if g else ("text" if r.get("n_per_arm") else None)
        out.append(rec)
        if k % 25 == 0:
            print(f"  {k}/{len(pos)}", flush=True)
    df = pd.DataFrame(out)
    df.to_json(LOGS / "survey_enriched.json", orient="records", indent=1)
    print(f"\nwith n from GEO  : {(df['n_source'] == 'GEO').sum()}")
    print(f"with n from text : {(df['n_source'] == 'text').sum()}")
    print(f"n unknown        : {df['n_source'].isna().sum()}")
    print(f"technical reps   : {df['technical_replicates'].sum()}")
