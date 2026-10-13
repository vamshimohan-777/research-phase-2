"""Code the selection rule, criterion, size and deposition of every survey
paper with a gene-level rescue claim (149 papers, survey_mine.py).

From each paper's open-access full text (data/processed/survey_xml):

  selection  how disease genes were selected: an adjusted threshold (FDR,
             adjusted p, q value), an unadjusted p value, or not stated; and
             the largest fold-change cut-off stated for differential
             expression (none if no cut-off)
  criterion  how a gene was called rescued, among the four rules of
             Table 1: no longer significant (venn), significant reversal
             (reversal), a set fraction recovered (ratio) or any movement
             toward healthy (direction); several can be flagged, and the
             first matching one in that order is the primary code
  n          units per group, as in survey_mine.py / survey_enriched.json
  deposited  whether a cited GEO series has supplementary per-sample
             values (from the GEO summary)

Each code keeps the sentence that triggered it, so the coding can be
checked by hand (survey_coding.csv, column *_evidence).

    python survey_code.py  ->  results/tables/survey_coding.csv
"""
from __future__ import annotations

import json
import re
import time
import urllib.request

import numpy as np
import pandas as pd

from config import DATA_PROC, LOGS, TABDIR

SENT = re.compile(r"(?<=[.;])\s+(?=[A-Z(])")
DE = r"(differential(ly)? expressed|DEGs?|differential expression|dysregulated|altered genes|significantly (up|down)|DESeq2|edgeR|limma)"
ADJ = r"(FDR|false discovery|adjusted p|p[ .-]?adj|padj|q[ -]?value|q ?<|Benjamini|Bonferroni)"
NOM = r"(\bp ?(<|≤|&lt;|less than) ?0?\.0?5\b|\bP ?(<|&lt;) ?0\.05|nominal p|unadjusted p|raw p)"
LOG2 = r"(log ?2|log₂|LFC|logFC|log FC)"
OP = r"(>|≥|&gt;|>=|=>|of at least|of more than|greater than|above|exceeding|threshold of ≥?|cut-?off of)"
FC = [(LOG2 + r"[^.;]{0,30}?" + OP + r"\s*(\d+(\.\d+)?)", "log2"),
      (r"(?<!log)(?<!log2)(?<!log 2)[ (|]fold[ -]?changes?\s*\)?\s*\|?[^.;]{0,12}?" + OP
       + r"\s*(\d+(\.\d+)?)", "fold"),
      (r"(\d+(\.\d+)?)[ -]?fold (or (more|greater)|change or (more|greater)|cut-?off|threshold)", "foldpre")]
CRIT = [
    ("venn", r"(no longer (significantly )?(different|differentially|dysregulated|altered|changed|deregulated)|not significantly different from (the )?(WT|wild|control|healthy|sham|vehicle|normal)|lost (their )?significan|indistinguishable from (the )?(WT|wild|control))"),
    ("ratio", r"(\d+ ?% (restoration|rescue|recovery|normali[sz]ation)|(restored|rescued|recovered|normali[sz]ed|corrected) by (more than|over|at least|>|≥) ?\d+ ?%|within (±|\+/-)? ?\d+ ?% of|(\d+|half) ?%? or more of (the|their) (disease|baseline)|(fully|completely) (restored|rescued|normali[sz]ed) .{0,40}(partially|partly))"),
    ("reversal", r"((opposite|reverse|inverse)(ly)? (direction|regulated|trend|pattern|change)|reversely|overlap(ping)?|intersect|Venn|counter-?regulated|(up|down)-?regulated (by|in) .{0,60}(down|up)-?regulated (by|after|upon|following))"),
    ("direction", r"(partially (rescued|restored|reversed|normali[sz]ed)|towards? (the )?(WT|wild[- ]type|control|healthy|normal|baseline) (levels?|expression|state)|trend(ed|ing)? toward|sign (was )?(flipped|reversed)|qualitatively)"),
]
GENEWORD = r"(genes?|DEGs?|transcripts?|mRNAs?|expression)"
RESCUE = r"(rescu|restor|revers|normali[sz]|correct)"


def text_of(pmcid):
    p = DATA_PROC / "survey_xml" / f"{pmcid}.xml"
    if not p.exists():
        return ""
    x = p.read_text(encoding="utf-8", errors="replace")
    x = re.sub(r"<(ref-list|back)\b.*?</\1>", " ", x, flags=re.S)
    x = re.sub(r"<[^>]+>", " ", x)
    return re.sub(r"\s+", " ", x)


def fc_of(sent):
    best = None
    for pat, kind in FC:
        for m in re.finditer(pat, sent, re.I):
            g = [v for v in m.groups() if v and re.fullmatch(r"\d+(\.\d+)?", v)]
            if not g:
                continue
            v = float(g[0])
            fold = 2 ** v if kind.startswith("log2") else v
            if fold < 1 or fold > 20:
                continue
            best = max(best or 0, fold)
    return best


def code(pmcid):
    txt = text_of(pmcid)
    sents = SENT.split(txt)
    out = dict(pmcid=pmcid, fulltext=bool(txt))
    de_s = [s for s in sents if re.search(DE, s, re.I) and len(s) < 1500]
    adj = [s for s in de_s if re.search(ADJ, s, re.I)
           and re.search(r"(<|≤|&lt;|less than|cut-?off|threshold) ?0?\.\d+", s)]
    nom = [s for s in de_s if re.search(NOM, s) and not re.search(ADJ, s, re.I)]
    out["selection"] = ("adjusted" if adj else "nominal" if nom
                        else "not stated")
    out["selection_evidence"] = (adj or nom or [""])[0][:400]
    fcs = [(fc_of(s), s) for s in de_s]
    fcs = [(v, s) for v, s in fcs if v]
    out["fc_cutoff"] = max(v for v, _ in fcs) if fcs else np.nan
    out["fc_evidence"] = (max(fcs)[1][:400] if fcs else "")
    resc = [s for s in sents if re.search(RESCUE, s, re.I)
            and re.search(GENEWORD, s, re.I) and len(s) < 1500]
    flags = {}
    for name, pat in CRIT:
        hit = [s for s in resc if re.search(pat, s, re.I)]
        flags[name] = hit[0][:400] if hit else ""
    out.update({f"crit_{k}": bool(v) for k, v in flags.items()})
    primary = next((k for k, _ in CRIT if flags[k]),
                   "count only" if resc else "unclear")
    out["criterion"] = primary
    out["criterion_evidence"] = flags.get(primary, "")
    return out


def geo_supp(gses):
    """GEO supplementary file types per series (GEO DataSets summary)."""
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    out = {}
    gses = sorted(set(gses))
    for i in range(0, len(gses), 40):
        chunk = gses[i:i + 40]
        term = " OR ".join(f"{g}[ACCN]" for g in chunk)
        url = (f"{base}/esearch.fcgi?db=gds&retmode=json&retmax=200&term="
               + urllib.parse.quote(term + " AND gse[ETYP]"))
        with urllib.request.urlopen(url, timeout=90) as fh:
            ids = json.load(fh)["esearchresult"]["idlist"]
        time.sleep(0.4)
        if not ids:
            continue
        url = f"{base}/esummary.fcgi?db=gds&retmode=json&id={','.join(ids)}"
        with urllib.request.urlopen(url, timeout=90) as fh:
            res = json.load(fh)["result"]
        for k in res.get("uids", []):
            r = res[k]
            out[r["accession"]] = r.get("suppfile", "")
        time.sleep(0.4)
    return out


if __name__ == "__main__":
    import urllib.parse  # noqa: F401  (used in geo_supp)
    e = pd.read_json(LOGS / "survey_enriched.json")
    rows = [code(p) for p in e["pmcid"]]
    c = pd.DataFrame(rows).merge(
        e[["pmcid", "year", "title", "n_best", "n_source", "gses",
           "technical_replicates", "example_claim"]], on="pmcid")
    allg = [g for gs in c["gses"] for g in (gs or [])]
    supp = geo_supp(allg) if allg else {}
    tabular = re.compile(r"(TXT|CSV|TSV|XLSX?|TAB)", re.I)
    c["geo_supp"] = c["gses"].apply(
        lambda gs: ";".join(f"{g}:{supp.get(g, '?')}" for g in (gs or [])))
    c["deposited_values"] = c["gses"].apply(
        lambda gs: (any(tabular.search(supp.get(g, "") or "") for g in gs)
                    if gs else np.nan))
    c.to_csv(TABDIR / "survey_coding.csv", index=False)
    pd.set_option("display.width", 200)
    print(c["selection"].value_counts())
    print(c["criterion"].value_counts())
    print("fc cut-off stated:", c["fc_cutoff"].notna().sum(),
          c["fc_cutoff"].describe())
    print("with GEO:", c["gses"].apply(bool).sum(), "values deposited:",
          c["deposited_values"].sum())
