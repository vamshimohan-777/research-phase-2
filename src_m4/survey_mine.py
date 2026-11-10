"""Literature survey: how are per-gene rescue claims made in practice?

Open-access full texts are retrieved from Europe PMC and mined for
transcriptomic rescue claims. For each paper that makes one, we extract:

  criterion   how a gene is declared rescued
                'nonsig'   no longer significantly different (the Venn
                           criterion)
                'percent'  a percentage or fraction of the disease effect
                'equiv'    an equivalence test
                'other'    a rescue claim with no recognisable criterion
  n_per_arm   the number of samples per group in the sequencing experiment
  n_deg       the number of disease-differentially-expressed genes reported
  claim_pct   a headline percentage of genes rescued, if one is stated

Extraction is rule-based and therefore imperfect. Its precision is measured
by reading a random sample by hand (survey_validate.py); every figure in the
paper derived from this survey is reported with that precision.

Run:  python survey_mine.py [max_papers]
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from xml.etree import ElementTree as ET

import pandas as pd

from config import DATA_PROC, LOGS

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CACHE = DATA_PROC / "survey_xml"
CACHE.mkdir(parents=True, exist_ok=True)

QUERY = ('("genes were rescued" OR "genes were restored" OR '
         '"genes were normalized" OR "genes were normalised" OR '
         '"rescued genes" OR "partially rescued" OR '
         '"no longer differentially expressed" OR '
         '"were no longer significantly" OR "reversed the expression" OR '
         '"restored the expression" OR "normalized the expression") '
         'AND ("RNA-seq" OR "RNA sequencing" OR "RNAseq" OR transcriptom*) '
         'AND ("differentially expressed genes" OR DEGs) '
         'AND (mice OR mouse OR rat OR iPSC OR organoid OR patient) '
         'AND OPEN_ACCESS:y AND (PUB_YEAR:[2014 TO 2026])')

NUM = r"(\d+|two|three|four|five|six|seven|eight|nine|ten|twelve)"
WORDNUM = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "twelve": 12}

RESCUE_VERB = r"(rescued|restored|normali[sz]ed|reversed|corrected|recovered|reverted)"
CLAIM = [
    # "47% of the DEGs were rescued"
    re.compile(r"(\d{1,3}(?:\.\d+)?)\s?%\s*(?:of\s+(?:the\s+)?)?(?:[\w\-]+\s+){0,5}"
               r"(?:DEGs?|genes|transcripts)\b[^.]{0,80}?\b" + RESCUE_VERB, re.I),
    # "rescued 1,384 of the 2,141 DEGs" / "1384 genes were normalized"
    re.compile(r"\b" + RESCUE_VERB + r"\b[^.]{0,40}?\b(\d[\d,]{0,6})\s+(?:of\s+(?:the\s+)?"
               r"\d[\d,]{0,6}\s+)?(?:\w+\s+){0,3}(?:DEGs?|genes)\b", re.I),
    re.compile(r"\b(\d[\d,]{0,6})\s+(?:\w+\s+){0,3}(?:DEGs?|genes)\s+(?:were|was|are)\s+"
               r"(?:\w+\s+)?" + RESCUE_VERB, re.I),
    re.compile(r"(partially|fully|completely)\s+" + RESCUE_VERB + r"\s+(?:\w+\s+){0,2}genes", re.I),
    re.compile(r"no longer (?:significantly )?(?:differentially expressed|dysregulated|"
               r"different)", re.I),
]
NONSIG = re.compile(r"no longer (?:significantly )?(?:differentially expressed|dysregulated|"
                    r"different)|not significantly different from (?:the )?"
                    r"(?:wt|wild[- ]?type|control|healthy|vehicle)|"
                    r"(?:was|were) not (?:significantly )?different\w* (?:between|from)", re.I)
NONSIG2 = re.compile(r"lack of (?:significant )?(?:gene )?(?:expression )?differences?|"
                     r"no (?:significant )?(?:expression )?difference|"
                     r"not (?:significantly )?differentially expressed (?:between|relative|"
                     r"compared|versus|vs)", re.I)

# data normalisation, which is NOT a rescue claim
DATA_NORM = re.compile(r"normali[sz]ed\s+(?:read\s+)?(?:counts?|data|reads|values|"
                       r"expression values|expression levels|gene[- ]expression|"
                       r"matrix|matrices|by|to|using|with|across|against)|"
                       r"(?:z[- ]?score|tmm|deseq2?|quantile|log\d?|tpm|fpkm|cpm|rpkm|"
                       r"library|sctransform|sct|vst|rlog|upper[- ]quartile)\W+"
                       r"(?:\w+\W+){0,2}normali[sz]|"
                       r"\bwere normali[sz]ed\b(?! by (?:the )?(?:treat|therap|drug))", re.I)

# a rescue claim must be about an intervention
INTERVENTION = re.compile(r"treat|therap|rescu|restor|revers|drug|compound|"
                          r"AAV|ASO|antisense|gene transfer|editing|knock[- ]?in|"
                          r"supplement|administ|inhibit|agonist|reactivat|correct", re.I)

PERCENT = re.compile(r"(?:percent|percentage|fraction|degree)\s+(?:of\s+)?"
                     r"(?:rescue|restoration|normali[sz]ation|recovery|reversal)|"
                     r"rescue (?:index|score|ratio|efficiency)|"
                     r"(?:reversal|restoration) score", re.I)
EQUIV = re.compile(r"equivalence test|two one-sided|\bTOST\b|lessAbs|"
                   r"equivalence margin", re.I)
N_PER = [
    re.compile(r"\bn\s*=\s*(\d{1,2})\s*(?:per|/|for each|in each)\s*"
               r"(?:group|condition|genotype|treatment|arm|sample)", re.I),
    re.compile(r"\b" + NUM + r"\s+(?:independent\s+)?(?:biological\s+)?"
               r"(?:replicates|mice|animals|rats|samples|biological replicates|"
               r"individuals|donors|lines|organoids)\s+(?:were used\s+)?"
               r"(?:per|for each|in each|from each)\s+(?:group|condition|genotype|"
               r"treatment|arm)", re.I),
    re.compile(r"\b" + NUM + r"\s+(?:mice|animals|rats|samples)/(?:group|condition|"
               r"genotype)", re.I),
    re.compile(r"\(n\s*=\s*(\d{1,2})\s*(?:mice|animals|rats|samples)?\s*"
               r"(?:per|/|each)\s*(?:group|condition|genotype)?\)", re.I),
]
N_PER += [
    re.compile(r"\b" + NUM + r"\s+(?:independent\s+)?(?:biological\s+)?"
               r"replicates\b", re.I),
    re.compile(r"\bn\s*=\s*(\d{1,2})\b", re.I),
]
PLICATE = {"duplicate": 2, "triplicate": 3, "quadruplicate": 4,
           "quintuplicate": 5}
PLICATE_RX = re.compile(r"\b(?:in\s+)?(duplicate|triplicate|quadruplicate|"
                        r"quintuplicate)s?\b", re.I)
CONTRAST_CTX = re.compile(r"\b(?:vs\.?|versus|compared (?:with|to)|relative to)\b"
                          r"[^.]{0,60}\b(?:wt|wild[- ]?type|control|healthy|sham|"
                          r"vehicle|littermate)", re.I)

DEG = re.compile(r"(\d[\d,]{1,6})\s+(?:significantly\s+)?(?:differentially "
                 r"expressed genes|DEGs)\b", re.I)
SEQ_CONTEXT = re.compile(r"RNA[- ]?seq|RNA sequencing|transcriptom|library|"
                         r"libraries|sequenc", re.I)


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


def search(max_papers):
    out, cursor = [], "*"
    while len(out) < max_papers:
        url = (f"{EPMC}/search?format=json&pageSize=1000&resultType=lite"
               f"&cursorMark={urllib.parse.quote(cursor)}"
               f"&query={urllib.parse.quote(QUERY)}")
        d = json.loads(get(url))
        res = d.get("resultList", {}).get("result", [])
        if not res:
            break
        for r in res:
            if r.get("pmcid"):
                out.append(dict(pmcid=r["pmcid"], pmid=r.get("pmid"),
                                year=r.get("pubYear"), title=r.get("title", ""),
                                journal=r.get("journalTitle", "")))
        nxt = d.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
    return out[:max_papers], d.get("hitCount")


def fulltext(pmcid):
    local = CACHE / f"{pmcid}.xml"
    if local.exists():
        return local.read_bytes()
    raw = get(f"{EPMC}/{pmcid}/fullTextXML")
    local.write_bytes(raw)
    return raw


def text_of(raw):
    root = ET.fromstring(raw)
    secs = []
    for el in root.iter():
        if el.tag in ("sec", "fig", "table-wrap"):
            title = el.find("title")
            t = (title.text or "") if title is not None else el.tag
            body = " ".join(" ".join(p.itertext()) for p in el.iter("p"))
            if body.strip():
                secs.append((t.lower(), re.sub(r"\s+", " ", body)))
    return secs


def sentences(text):
    return re.split(r"(?<=[.;])\s+(?=[A-Z(])", text)


def mine(paper):
    pmcid = paper["pmcid"]
    try:
        secs = text_of(fulltext(pmcid))
    except Exception as e:
        return dict(**paper, status=f"no full text ({type(e).__name__})")
    claims, n_vals, degs, pcts = [], [], [], []
    crit = set()
    for title, body in secs:
        for s in sentences(body):
            if any(rx.search(s) for rx in CLAIM) and \
               re.search(r"gene|DEG|transcript|express", s, re.I) and \
               INTERVENTION.search(s) and not DATA_NORM.search(s) and \
               not re.search(r"RT-?qPCR|qRT-PCR|western|immunoblot", s, re.I):
                claims.append(s[:400])
                if NONSIG.search(s) or NONSIG2.search(s):
                    crit.add("nonsig")
                if PERCENT.search(s):
                    crit.add("percent")
                if EQUIV.search(s):
                    crit.add("equiv")
                m = CLAIM[0].search(s)
                if m:
                    v = float(m.group(1))
                    if 0 < v <= 100:
                        pcts.append(v)
            # sample size: only from sentences about the sequencing experiment
            if SEQ_CONTEXT.search(s):
                for rx in N_PER:
                    for m in rx.finditer(s):
                        g = m.group(1).lower()
                        v = WORDNUM.get(g, int(g) if g.isdigit() else None)
                        if v and 2 <= v <= 40:
                            n_vals.append(v)
                for m in PLICATE_RX.finditer(s):
                    n_vals.append(PLICATE[m.group(1).lower()])
            # disease DEG count: only where the sentence is a disease/control
            # contrast, not a treatment or cluster comparison
            for m in DEG.finditer(s):
                v = int(m.group(1).replace(",", ""))
                if 1 <= v <= 30000 and CONTRAST_CTX.search(s):
                    degs.append(v)
    # crit from anywhere in the methods if not in the claim sentences
    allt = " ".join(b for _, b in secs)
    if not crit:
        if EQUIV.search(allt):
            crit.add("equiv")
        elif PERCENT.search(allt):
            crit.add("percent")
        elif NONSIG.search(allt):
            crit.add("nonsig")
    return dict(**paper, status="ok", n_claims=len(claims),
                criterion=("+".join(sorted(crit)) if crit else "other"),
                # the most frequently stated value; ties to the smaller
                n_per_arm=(min(set(n_vals), key=lambda v: (-n_vals.count(v), v))
                           if n_vals else None),
                n_per_arm_all=sorted(set(n_vals))[:8],
                n_deg_max=(max(degs) if degs else None),
                claim_pct=(pcts[0] if pcts else None),
                example_claim=(claims[0] if claims else ""))


if __name__ == "__main__":
    max_papers = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    t0 = time.time()
    papers, hits = search(max_papers)
    print(f"{hits} hits; mining {len(papers)} ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(mine, p) for p in papers]
        for k, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if k % 100 == 0:
                print(f"  {k}/{len(papers)} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_json(LOGS / "survey_mined.json", orient="records", indent=1)
    ok = df[df["status"] == "ok"]
    pos = ok[ok["n_claims"] > 0]
    print(f"\nfull text retrieved      : {len(ok)} of {len(df)}")
    print(f"with a rescue claim      : {len(pos)}")
    print(f"with n per arm extracted : {pos['n_per_arm'].notna().sum()}")
    print(f"criterion                : {pos['criterion'].value_counts().to_dict()}")
    print(f"elapsed                  : {time.time()-t0:.0f}s")
