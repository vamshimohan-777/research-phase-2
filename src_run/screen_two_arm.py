"""Find NDD case-control series that can support the real-data null.

The sham experiment needs only a healthy arm and a disease arm, not a rescue
arm, so it can run on ordinary case-control series. Those are far more
numerous than three-arm rescue designs, which lets the central measurement
rest on many independent datasets rather than the two rescue series large
enough to split.

Requirement: >= 6 samples in one group (so a split leaves >= 3 per side),
two interpretable groups, and deposited counts.
"""
from __future__ import annotations

import gzip
import io
import json
import re
import urllib.request
from collections import Counter

from config import DATA_RAW, LOGS

FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"
MIN_PER_GROUP = 6

DISEASE_WORDS = re.compile(
    r"\b(ko|knock.?out|mutant|null|-/-|patient|case|disease|affected|"
    r"hom|het|mut|fmr1|mecp2|scn1a|ube3a|shank3|tsc[12]|smn|rai1|cdkl5|"
    r"syngap|chd8|rett|dravet|angelman|fragile)\b", re.I)
CONTROL_WORDS = re.compile(
    r"\b(wt|wild.?type|control|ctrl|ctl|healthy|unaffected|normal|"
    r"vehicle|untreated.?control|sibling|td|typically.?developing)\b", re.I)


def get(url, timeout=90):
    req = urllib.request.Request(url, headers={"User-Agent": "audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        return fh.read()


def series_matrix(gse):
    local = DATA_RAW / f"{gse}_series_matrix.txt.gz"
    if local.exists():
        return gzip.open(local, "rt", errors="replace").read()
    n = gse[:-3] + "nnn"
    try:
        raw = get(f"{FTP}/{n}/{gse}/matrix/{gse}_series_matrix.txt.gz", 150)
    except Exception:
        return None
    local.write_bytes(raw)
    return gzip.open(io.BytesIO(raw), "rt", errors="replace").read()


def field(txt, key):
    out = []
    for line in txt.splitlines():
        if line.startswith(key + "\t"):
            out.append([v.strip().strip('"') for v in line.split("\t")[1:]])
    return out


def classify(values):
    """Split a characteristics row into control / disease, if it looks like
    a two-group contrast."""
    lab = []
    for v in values:
        c, d = bool(CONTROL_WORDS.search(v)), bool(DISEASE_WORDS.search(v))
        lab.append("H" if (c and not d) else ("D" if (d and not c) else "?"))
    cnt = Counter(lab)
    if cnt.get("H", 0) >= MIN_PER_GROUP and cnt.get("D", 0) >= MIN_PER_GROUP:
        return lab
    return None


if __name__ == "__main__":
    pool = json.loads((LOGS / "ndd_dataset_search.json").read_text())
    cand = [r for r in pool if r.get("count_files") and r["n"] >= 2 * MIN_PER_GROUP]
    print(f"{len(cand)} series with counts and >= {2*MIN_PER_GROUP} samples\n")

    keep = []
    for r in cand:
        gse = r["gse"]
        txt = series_matrix(gse)
        if txt is None:
            continue
        rows = field(txt, "!Sample_characteristics_ch1") + \
            field(txt, "!Sample_title")
        best = None
        for row in rows:
            lab = classify(row)
            if lab is None:
                continue
            c = Counter(lab)
            score = min(c["H"], c["D"])
            if best is None or score > best[1]:
                best = (lab, score, row)
        if best is None:
            continue
        lab, score, row = best
        c = Counter(lab)
        keep.append(dict(gse=gse, tag=r["tag"], n=r["n"],
                         n_H=c["H"], n_D=c["D"], n_other=c["?"],
                         count_file=r["count_files"][0],
                         labels=lab,
                         example=row[:4]))
        print(f"  {gse:<12} {r['tag']:<18} H={c['H']:<3} D={c['D']:<3} "
              f"other={c['?']:<3} {r['count_files'][0][:46]}")

    (LOGS / "two_arm_candidates.json").write_text(json.dumps(keep, indent=2))
    print(f"\n{len(keep)} series look like usable two-group designs")
    print(f"written -> {LOGS / 'two_arm_candidates.json'}")
