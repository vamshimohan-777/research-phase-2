"""BibTeX entries for the GEO series the conclusions rest on.

BMC journals ask that public datasets be cited in the reference list with a
persistent identifier. Contributors, title and release year are read from
each series matrix as GEO serves it.

    python make_data_refs.py  ->  paper/molecular_autism/data_refs.bib
"""
from __future__ import annotations

import gzip
import io
import re
import unicodedata
import urllib.request


from config import DATA_PROC, ROOT

COHORT = ["GSE201672", "GSE171191", "GSE206400", "GSE207181", "GSE150510",
          "GSE79951", "GSE290979",
          # autism-model treatment series added for Molecular Autism
          "GSE300534", "GSE260963", "GSE151222", "GSE155291", "GSE295664",
          "GSE198403", "GSE287731", "GSE285032", "GSE252400", "GSE189653",
          "GSE252135", "GSE271821", "GSE307181", "GSE293296",
          "GSE71229", "GSE71233", "GSE71234",
          # human cell models
          "GSE268177", "GSE325168", "GSE277844", "GSE239412", "GSE211063"]
CACHE = DATA_PROC / "corpus_matrix"
# contributors that a submitter entered surname first ("Last,,First"),
# against GEO's "First,Middle,Last"; checked against the linked publication
SURNAME_FIRST = {"GSE260963": {0, 1, 2}}   # Pozzer D, Breccia M, Florio E


def matrix_text(gse):
    f = CACHE / f"{gse}_series_matrix.txt.gz"
    if f.exists():
        return gzip.open(f, "rt", encoding="utf-8", errors="replace").read()
    stem = gse[:-3] + "nnn"
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{stem}/{gse}/matrix/"
    req = urllib.request.Request(base, headers={"User-Agent": "refs/1.0"})
    listing = urllib.request.urlopen(req, timeout=120).read().decode()
    name = re.findall(r'href="(GSE\d+(?:-GPL\d+)?_series_matrix\.txt\.gz)"',
                      listing)[0]
    req = urllib.request.Request(base + name,
                                 headers={"User-Agent": "refs/1.0"})
    raw = urllib.request.urlopen(req, timeout=300).read()
    f.write_bytes(raw)
    return gzip.open(io.BytesIO(raw), "rt", encoding="utf-8",
                     errors="replace").read()


def field(txt, key):
    out = []
    for line in txt.splitlines():
        if line.startswith(key + "\t"):
            out.extend(v.strip().strip('"') for v in line.split("\t")[1:])
    return out


# combining accents -> LaTeX accent commands, so that Monzón stays Monz{\'o}n
ACCENT = {"̀": "`", "́": "'", "̂": "^", "̃": "~",
          "̈": '"', "̧": "c ", "̌": "v "}
PUNCT = {"–": "--", "—": "---", "‘": "'", "’": "'",
         "“": "``", "”": "''", " ": " "}


def tex(s):
    s = s.replace("\\", " ").replace("&", r"\&").replace("%", r"\%")
    s = s.replace("_", r"\_").replace("#", r"\#")
    for a, b in PUNCT.items():
        s = s.replace(a, b)
    out = []
    for ch in unicodedata.normalize("NFKD", s):
        if ch in ACCENT and out and out[-1].isascii():
            base = {"i": "\\i", "j": "\\j"}.get(out[-1], out[-1])
            out[-1] = "{\\" + ACCENT[ch] + base + "}"
        else:
            out.append(ch)
    return "".join(out).encode("ascii", "ignore").decode("ascii")


def initials(first, middle=""):
    """Vancouver initials, spaced so BibTeX prints each one: 'Wei-Ping' and
    '' -> 'W P'."""
    first = unicodedata.normalize("NFKD", first)
    letters = [w[0] for w in re.split(r"[\s\-.]+", first) if w]
    if middle:
        letters.append(unicodedata.normalize("NFKD", middle)[0])
    return " ".join(c for c in letters if c.isascii() and c.isalpha())


def entry(gse):
    txt = matrix_text(gse)
    title = field(txt, "!Series_title")[0]
    # contributors as listed; a series without them is credited to its
    # submitter rather than to the archive
    contrib = (field(txt, "!Series_contributor")
               or field(txt, "!Series_contact_name"))
    names = []
    for i, c in enumerate(contrib):
        parts = [p.strip() for p in c.split(",")]
        first, last = parts[0], parts[-1]
        if i in SURNAME_FIRST.get(gse, ()):
            first, last = last, first
        middle = parts[1] if len(parts) == 3 else ""
        names.append(f"{tex(last)}, {initials(first, middle)}")
    status = (field(txt, "!Series_status") or [""])[0]
    year = re.findall(r"(\d{4})", status)
    year = year[-1] if year else ""
    authors = " and ".join(names[:6]) + (" and others" if len(names) > 6
                                         else "")
    # @webpage renders in the Vancouver style as
    # "Authors. Title [Dataset]. Gene Expression Omnibus; year. URL. Note."
    return (f"@webpage{{geo{gse},\n"
            f"  author = {{{authors or '{Gene Expression Omnibus}'}}},\n"
            f"  title = {{{tex(title).strip()}}},\n"
            f"  type = {{Dataset}},\n"
            f"  publisher = {{Gene Expression Omnibus}},\n"
            f"  year = {{{year}}},\n"
            f"  note = {{Accession {gse}}},\n"
            f"  url = {{https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}}}\n"
            f"}}\n")


def main():
    out = ROOT / "paper" / "molecular_autism"
    out.mkdir(parents=True, exist_ok=True)
    # the 26 neurodevelopmental and 134 replication series are listed with
    # their accessions in Additional file 1 rather than as references
    entries = [entry(g) for g in COHORT]
    (out / "data_refs.bib").write_text("\n".join(entries), encoding="utf-8")
    print(f"{len(entries)} dataset references -> {out / 'data_refs.bib'}")
    print(entries[0])


if __name__ == "__main__":
    main()
