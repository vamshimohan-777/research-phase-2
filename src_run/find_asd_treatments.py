"""Search GEO for treatment experiments in autism models (healthy, untreated
model and treated model groups), for the Molecular Autism cohort.

The earlier search (find_ndd_datasets.py) covered a few syndromes. This one
covers the syndromic genes most used to model autism, the idiopathic and
environmental models (BTBR mice, prenatal valproate, maternal immune
activation) and human stem-cell models of autism. For every series with at
least nine samples it lists the sample groups (every characteristic that
varies, combined), so a three-group design can be read off, and the
supplementary files, so deposited counts can be checked.

    python find_asd_treatments.py  ->  logs/asd_treatment_screen.txt
                                       logs/asd_treatment_screen.json
"""
from __future__ import annotations

import gzip
import io
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

from config import LOGS

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"

TREAT = ('(rescue[All Fields] OR rescues[All Fields] OR restores[All Fields] '
         'OR restoration[All Fields] OR reversal[All Fields] OR '
         'reverses[All Fields] OR ameliorates[All Fields] OR '
         'treatment[All Fields] OR treated[All Fields] OR therapy[All Fields] '
         'OR therapeutic[All Fields] OR reinstatement[All Fields] OR '
         'reactivation[All Fields] OR antisense[All Fields] OR '
         'normalizes[All Fields] OR inhibitor[All Fields])')

GENES = ["Shank3", "Cntnap2", "Chd8", "Syngap1", "Nlgn3", "Nrxn1", "Scn2a",
         "Cdkl5", "Tcf4", "Ehmt1", "Kdm5c", "Arid1b", "Foxp1", "Dyrk1a",
         "Adnp", "Setd5", "Pten", "Nf1", "Ube3a", "Mecp2", "Fmr1", "Tsc1",
         "Tsc2", "Scn1a", "Grin2b", "Ash1l", "Kmt2c", "Myt1l", "Tbr1",
         "Auts2", "Cul3", "Pogz", "Ankrd11", "Nexmif", "Kmt5b", "Shank2",
         "Dlg4", "Iqsec2", "Stxbp1", "Kcnq2", "Slc6a1", "Mef2c", "Rai1",
         "Nipbl", "Hnrnph2", "Ctnnb1", "Dup15q"]

QUERIES = {
    "syndromic": "(" + " OR ".join(f"{g}[All Fields]" for g in GENES) +
                 ' OR "16p11.2"[All Fields] OR "22q11.2"[All Fields]) AND '
                 '(autism[All Fields] OR autistic[All Fields] OR '
                 'neurodevelopmental[All Fields] OR "intellectual '
                 'disability"[All Fields] OR epilepsy[All Fields] OR '
                 'Rett[All Fields] OR "fragile X"[All Fields] OR '
                 'Angelman[All Fields]) AND ' + TREAT,
    "idiopathic_models": '(BTBR[All Fields] OR "valproic acid"[All Fields] OR '
                         'valproate[All Fields] OR "maternal immune '
                         'activation"[All Fields] OR "poly(I:C)"[All Fields] '
                         'OR "autism model"[All Fields] OR '
                         '"autism-like"[All Fields] OR "autistic-like"'
                         '[All Fields]) AND (autism[All Fields] OR '
                         'autistic[All Fields]) AND ' + TREAT,
    "human_models": '(autism[All Fields] OR "autism spectrum disorder"'
                    '[All Fields]) AND (iPSC[All Fields] OR "induced '
                    'pluripotent"[All Fields] OR organoid[All Fields] OR '
                    'organoids[All Fields] OR neurons[All Fields]) AND '
                    + TREAT,
}
ORGANISMS = ('("Mus musculus"[Organism] OR "Rattus norvegicus"[Organism] OR '
             '"Homo sapiens"[Organism])')
BASE = (' AND "expression profiling by high throughput sequencing"'
        '[DataSet Type] AND gse[Entry Type] AND ' + ORGANISMS)

COUNTY = re.compile(r"count|fpkm|tpm|rpkm|cpm|expression|matrix|genes?\.",
                    re.I)


def get(url: str, raw=False, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "asd-treatment-screen/1.0"})
            with urllib.request.urlopen(req, timeout=90) as fh:
                data = fh.read()
            return data if raw else data.decode("utf-8", errors="replace")
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def esearch(term, retmax=400):
    url = (f"{EUTILS}/esearch.fcgi?db=gds&retmode=json&retmax={retmax}"
           f"&term={urllib.parse.quote(term)}")
    return json.loads(get(url)).get("esearchresult", {}).get("idlist", [])


def esummary(ids):
    out = {}
    for i in range(0, len(ids), 150):
        chunk = ids[i:i + 150]
        url = (f"{EUTILS}/esummary.fcgi?db=gds&retmode=json"
               f"&id={','.join(chunk)}")
        out.update(json.loads(get(url)).get("result", {}))
        time.sleep(0.4)
    return out


def listing(url):
    try:
        html = get(url)
    except Exception:
        return []
    names = re.findall(r'href="([^"]+)"', html)
    return [x for x in names if not x.startswith(("/", "?", "http"))]


def matrix_header(gse):
    """Sample titles and characteristics from every series-matrix file."""
    stem = gse[:-3] + "nnn"
    base = f"{FTP}/{stem}/{gse}/matrix/"
    samples = []
    for name in listing(base):
        if not name.endswith("_series_matrix.txt.gz"):
            continue
        raw = get(base + name, raw=True)
        txt = gzip.open(io.BytesIO(raw), "rt", encoding="utf-8",
                        errors="replace").read()
        rows = {}
        chars = []
        for line in txt.splitlines():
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
            # a characteristic may itself be called "source" or "title"
            ch = {(f"ch_{k}" if k in ("gsm", "title", "source") else k): v
                  for k, v in ch.items()}
            samples.append(dict(gsm=rows["!Sample_geo_accession"][j],
                                title=rows.get("!Sample_title", [""] * n)[j],
                                source=rows.get("!Sample_source_name_ch1",
                                                [""] * n)[j], **ch))
    return samples


def groups(samples):
    """Combine every characteristic that varies but is not an identifier."""
    if not samples:
        return Counter(), []
    keys = sorted({k for s in samples for k in s
                   if k not in ("gsm", "title")})
    n = len(samples)
    use = []
    for k in keys:
        vals = [s.get(k, "") for s in samples]
        lv = len(set(vals))
        if 1 < lv <= max(2, n // 2):          # varies, and not one per sample
            use.append(k)
    lab = Counter(" | ".join(f"{s.get(k, '')}" for k in use) for s in samples)
    return lab, use


def ascii_safe(s):
    return s.encode("ascii", "replace").decode("ascii")


if __name__ == "__main__":
    seen, cands = set(), []
    for tag, q in QUERIES.items():
        ids = esearch(q + BASE)
        summ = esummary(ids)
        print(f"{tag}: {len(ids)} series")
        for i in ids:
            d = summ.get(i)
            if not isinstance(d, dict):
                continue
            acc = d.get("accession", "")
            n = int(d.get("n_samples", 0) or 0)
            if not acc.startswith("GSE") or acc in seen or n < 9:
                continue
            seen.add(acc)
            cands.append(dict(tag=tag, gse=acc, n=n, taxon=d.get("taxon", ""),
                              title=(d.get("title") or "").strip(),
                              pdat=d.get("pdat", "")))
        time.sleep(0.5)
    print(f"{len(cands)} candidate series with at least nine samples")

    out, lines = [], []
    for k, c in enumerate(cands):
        try:
            samples = matrix_header(c["gse"])
            lab, use = groups(samples)
            stem = c["gse"][:-3] + "nnn"
            files = listing(f"{FTP}/{stem}/{c['gse']}/suppl/")
        except Exception as e:                       # noqa: BLE001
            print(f"  {c['gse']}: {e}")
            continue
        big = sorted(((g, m) for g, m in lab.items() if m >= 3),
                     key=lambda t: -t[1])
        c.update(fields=use, groups=dict(lab), suppl=files,
                 count_files=[f for f in files if COUNTY.search(f)],
                 n_groups_ge3=len(big))
        out.append(c)
        lines.append("=" * 100)
        lines.append(f"{c['gse']}  [{c['tag']}]  n={c['n']}  {c['taxon']}  "
                     f"{c['pdat']}")
        lines.append(f"  {c['title']}")
        lines.append(f"  fields: {use}")
        for g, m in sorted(lab.items(), key=lambda t: -t[1])[:12]:
            lines.append(f"    {m:>3}  {g[:150]}")
        lines.append(f"  counts: {c['count_files'][:4]}")
        if k % 10 == 0:
            print(f"  screened {k + 1}/{len(cands)}")
        time.sleep(0.35)

    (LOGS / "asd_treatment_screen.json").write_text(json.dumps(out, indent=1))
    (LOGS / "asd_treatment_screen.txt").write_text(
        ascii_safe("\n".join(lines)), encoding="utf-8")
    keep = [c for c in out if c["n_groups_ge3"] >= 3 and c["count_files"]]
    print(f"{len(keep)} series have three or more groups of at least three "
          f"samples and a count-like supplementary file")
    for c in keep:
        print(ascii_safe(f"  {c['gse']:<10} n={c['n']:<4} {c['taxon'][:12]:<12}"
                         f" {c['title'][:90]}"))
