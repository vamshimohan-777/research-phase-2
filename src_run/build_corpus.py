"""Assemble a large corpus of clean two-arm human RNA-seq series.

The symmetric null needs only a healthy and a disease arm, so any case-control
series qualifies, whatever the disease. Counts come from GEO's NCBI-generated
uniform processing, whose columns are GSM accessions, so sample matching is
exact rather than inferred from free-text headers.

Curation rule, applied per series and logged per exclusion:

  1. One characteristics field ("contrast field") takes exactly two values
     among the retained samples, one control-like and one not, each on at
     least MIN_ARM samples.
  2. Every OTHER characteristics field that describes the experiment rather
     than the person -- tissue, cell type, treatment, time point, protocol --
     is constant across the retained samples. If it is not, the largest
     stratum in which it is constant is used, provided both arms still reach
     MIN_ARM. Demographic fields (sex, age, ethnicity, donor or individual
     identifiers) may vary: random within-arm halves balance them in
     expectation and they add noise, not bias, to the null comparison.
  3. NCBI-generated raw counts exist for the series and cover the retained
     samples.

Run:  python build_corpus.py [max_series]
"""
from __future__ import annotations

import gzip
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import DATA_PROC, LOGS

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
GEO_FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"
GEO_DL = "https://www.ncbi.nlm.nih.gov/geo/download/"
CORPUS = DATA_PROC / "corpus"
CORPUS.mkdir(parents=True, exist_ok=True)
MATRIX_CACHE = DATA_PROC / "corpus_matrix"
MATRIX_CACHE.mkdir(parents=True, exist_ok=True)

MIN_ARM = 4

CONTROL = re.compile(
    r"\b(control|controls|ctrl|ctl|healthy|normal|non[- ]?disease[d]?|"
    r"unaffected|disease[- ]?free|hc|nc|non[- ]?demented|"
    r"non[- ]?tumou?r|adjacent normal|uninfected|mock|"
    r"wt|wild[- ]?type|vehicle|dmso|pbs|untreated|non[- ]?targeting|"
    r"scrambled?|empty vector|parental|"
    r"sh[- ]?(control|ctrl|scr\w*|nt)|sg[- ]?(control|ctrl|nt\w*)|"
    r"si[- ]?(control|ctrl|nt\w*|scr\w*)|neg(ative)? control)\b", re.I)

# fields that can carry the contrast of interest
CONTRAST_FIELD = re.compile(
    r"^(disease|disease state|disease status|condition|status|diagnosis|"
    r"group|phenotype|sample type|sample group|subject status|"
    r"clinical status|health status|patient group|cohort|case/control|"
    r"case control|disease group|clinical group|state|class|"
    r"genotype|genotype/variation|genetic background|variation|"
    r"treatment|treated with|agent|compound|drug|transfection|"
    r"knockdown|knockout|shrna|sirna|sgrna|perturbation|infection|"
    r"cell type)$", re.I)

KIND = [("disease", re.compile(r"disease|diagnosis|condition|status|"
                               r"phenotype|cohort|case|clinical|health|"
                               r"state|class|group|sample", re.I)),
        ("genotype", re.compile(r"genotype|variation|genetic|knock|"
                                r"sh|si|sg|perturbation", re.I)),
        ("treatment", re.compile(r"treat|agent|compound|drug|"
                                 r"transfection|infection", re.I)),
        ("cell type", re.compile(r"cell type", re.I))]

# demographic fields may always vary
DEMOGRAPHIC = re.compile(
    r"^(sex|gender|age|age \(.*\)|age at .*|race|ethnicity|bmi|"
    r"smoking.*|weight|height|rin|pmi|post[- ]?mortem.*|"
    r"batch|.*batch|lane|run|sequencing run|flowcell|flow cell)$", re.I)


def get(url, timeout=120, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "rescue-validity-corpus/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as fh:
                return fh.read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


# ------------------------------------------------------------ candidates
def search_candidates(retmax=9000):
    term = ('"expression profiling by high throughput sequencing"'
            '[DataSet Type] AND "Homo sapiens"[Organism] AND gse[Entry Type]'
            ' AND "rnaseq counts"[Filter] AND 2016:2025[PDAT]')
    url = (f"{EUTILS}/esearch.fcgi?db=gds&retmode=json&retmax={retmax}"
           f"&term={urllib.parse.quote(term)}")
    ids = json.loads(get(url))["esearchresult"]["idlist"]
    out = []
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        res = json.loads(get(f"{EUTILS}/esummary.fcgi?db=gds&retmode=json"
                             f"&id={','.join(chunk)}"))["result"]
        for k in chunk:
            d = res.get(k)
            if not isinstance(d, dict):
                continue
            acc = d.get("accession", "")
            n = int(d.get("n_samples", 0) or 0)
            if acc.startswith("GSE") and 2 * MIN_ARM <= n <= 300:
                out.append(dict(gse=acc, n=n, title=d.get("title", "")))
        time.sleep(0.35)
    return out


# --------------------------------------------------------- series matrix
def series_matrix(gse):
    """Text of the series matrix; multi-platform series are concatenated."""
    local = MATRIX_CACHE / f"{gse}_series_matrix.txt.gz"
    if local.exists():
        return gzip.open(local, "rt", errors="replace").read()
    stem = gse[:-3] + "nnn"
    base = f"{GEO_FTP}/{stem}/{gse}/matrix/"
    try:
        raw = get(base + f"{gse}_series_matrix.txt.gz")
        local.write_bytes(raw)
        return gzip.open(io.BytesIO(raw), "rt", errors="replace").read()
    except Exception:
        pass
    listing = get(base).decode("utf-8", "replace")
    names = sorted(set(re.findall(r'href="(GSE\d+-GPL\d+_series_matrix'
                                  r'\.txt\.gz)"', listing)))
    if not names:
        raise FileNotFoundError("no series matrix")
    texts = [gzip.open(io.BytesIO(get(base + n)), "rt",
                       errors="replace").read() for n in names]
    # keep the platform with the most samples; it carries the RNA-seq
    txt = max(texts, key=lambda s: s.count("GSM"))
    local.write_bytes(gzip.compress(txt.encode("utf-8")))
    return txt


def sample_table(txt):
    """One row per GSM, one column per characteristics key."""
    gsm, chars = None, []
    for line in txt.splitlines():
        if line.startswith("!Sample_geo_accession\t"):
            gsm = [v.strip().strip('"') for v in line.split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1\t"):
            chars.append([v.strip().strip('"') for v in line.split("\t")[1:]])
    if not gsm:
        return None
    cols = {}
    for row in chars:
        for i, v in enumerate(row):
            if ":" not in v:
                continue
            k, val = v.split(":", 1)
            k, val = k.strip().lower(), val.strip()
            cols.setdefault(k, [""] * len(gsm))
            if i < len(gsm):
                cols[k][i] = val
    df = pd.DataFrame(cols, index=gsm)
    df.index.name = "gsm"
    return df


def choose_design(df):
    """Apply the curation rule. Returns (H gsms, D gsms, info) or reason."""
    best = None
    for field in df.columns:
        if not CONTRAST_FIELD.match(field):
            continue
        vals = df[field].str.strip()
        counts = Counter(v for v in vals if v)
        ctrl = [v for v in counts if CONTROL.search(v)]
        case = [v for v in counts if not CONTROL.search(v)]
        if len(ctrl) < 1 or len(case) < 1:
            continue
        # several control-like levels: take the most frequent
        cval = max(ctrl, key=lambda v: counts[v])
        # the most frequent non-control level is the case arm
        dval = max(case, key=lambda v: counts[v])
        sub = df[vals.isin([cval, dval])].copy()
        sub["_arm"] = np.where(sub[field].str.strip() == cval, "H", "D")

        # purity, data-driven: a field whose levels repeat (few distinct
        # values, each on several samples) is a DESIGN FACTOR and must be
        # held constant -- stratify to its largest viable level. A field
        # whose values are mostly unique is an IDENTIFIER (donor, clone,
        # sample id) and may vary. Demographic fields may always vary.
        for c in df.columns:
            if c == field or DEMOGRAPHIC.match(c):
                continue
            lv = sub[c].str.strip()
            nun = lv.nunique()
            if nun <= 1:
                continue
            if nun > 0.5 * len(lv):          # identifier-like
                continue
            ok = None
            for level, _ in Counter(lv).most_common():
                s2 = sub[lv == level]
                a = s2["_arm"].value_counts()
                if a.get("H", 0) >= MIN_ARM and a.get("D", 0) >= MIN_ARM:
                    ok = s2
                    break
            if ok is None:
                sub = None
                break
            sub = ok
        if sub is None:
            continue
        a = sub["_arm"].value_counts()
        nH, nD = int(a.get("H", 0)), int(a.get("D", 0))
        if nH < MIN_ARM or nD < MIN_ARM:
            continue
        score = min(nH, nD)
        if best is None or score > best[0]:
            kind = next((k for k, rx in KIND if rx.search(field)), "other")
            best = (score, sub, dict(field=field, control=cval, case=dval,
                                     kind=kind, n_H=nH, n_D=nD))
    if best is None:
        return None
    _, sub, info = best
    return (list(sub.index[sub["_arm"] == "H"]),
            list(sub.index[sub["_arm"] == "D"]), info)


# ------------------------------------------------------------ NCBI counts
def ncbi_counts(gse):
    fname = f"{gse}_raw_counts_GRCh38.p13_NCBI.tsv.gz"
    url = (f"{GEO_DL}?type=rnaseq_counts&acc={gse}&format=file"
           f"&file={urllib.parse.quote(fname)}")
    raw = get(url, timeout=300)
    if raw[:2] != b"\x1f\x8b":
        return None
    return pd.read_csv(io.BytesIO(raw), sep="\t", index_col=0,
                       compression="gzip")


# ----------------------------------------------------------- per series
def process(rec):
    gse = rec["gse"]
    try:
        txt = series_matrix(gse)
    except Exception as e:
        return dict(gse=gse, status="excluded",
                    reason=f"no series matrix ({type(e).__name__})")
    df = sample_table(txt)
    if df is None or df.shape[1] == 0:
        return dict(gse=gse, status="excluded",
                    reason="no sample characteristics")
    choice = choose_design(df)
    if choice is None:
        return dict(gse=gse, status="excluded",
                    reason="no clean two-arm contrast")
    H, D, info = choice
    try:
        counts = ncbi_counts(gse)
    except Exception as e:
        return dict(gse=gse, status="excluded",
                    reason=f"counts download failed ({type(e).__name__})")
    if counts is None:
        return dict(gse=gse, status="excluded",
                    reason="no NCBI-generated counts")
    H = [g for g in H if g in counts.columns]
    D = [g for g in D if g in counts.columns]
    if len(H) < MIN_ARM or len(D) < MIN_ARM:
        return dict(gse=gse, status="excluded",
                    reason="counts do not cover the selected samples")
    sub = counts[H + D].astype(np.int64)
    np.savez_compressed(CORPUS / f"{gse}.npz",
                        counts=sub.to_numpy(np.int32),
                        genes=sub.index.to_numpy().astype(str),
                        cols=np.array(H + D),
                        arm=np.array(["H"] * len(H) + ["D"] * len(D)))
    info.update(gse=gse, status="included", title=rec.get("title", ""),
                n_genes_raw=int(sub.shape[0]))
    return info


if __name__ == "__main__":
    max_series = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    t0 = time.time()
    cand_file = LOGS / "corpus_candidates.json"
    if cand_file.exists():
        cands = json.loads(cand_file.read_text())
    else:
        cands = search_candidates()
        cand_file.write_text(json.dumps(cands, indent=1))
    cands = cands[:max_series]
    print(f"{len(cands)} candidate human RNA-seq series "
          f"({time.time()-t0:.0f}s)", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(process, r): r for r in cands}
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            if k % 50 == 0:
                inc = sum(x["status"] == "included" for x in results)
                print(f"  {k:>5}/{len(cands)} processed, {inc} included "
                      f"({time.time()-t0:.0f}s)", flush=True)

    log = pd.DataFrame(results)
    log.to_csv(LOGS / "corpus_flow.csv", index=False)
    inc = log[log["status"] == "included"]
    print("\n" + "=" * 70)
    print("CORPUS FLOW")
    print("=" * 70)
    print(f"  candidates                     : {len(log)}")
    for reason, n in log.loc[log["status"] == "excluded",
                             "reason"].value_counts().items():
        print(f"  excluded: {reason:<40} {n}")
    print(f"  INCLUDED                       : {len(inc)}")
    if len(inc):
        print(f"  units per arm, median (range)  : "
              f"{int(np.median(inc[['n_H','n_D']].min(axis=1)))} "
              f"({int(inc[['n_H','n_D']].min(axis=1).min())}-"
              f"{int(inc[['n_H','n_D']].min(axis=1).max())})")
    print(f"  elapsed                        : {time.time()-t0:.0f}s")
