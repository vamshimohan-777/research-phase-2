"""Batch C2 of amendment 1 (approved 22 October 2026): the count files of the
curated mouse labelled corpus (N8) and of GSE271893 (deviation 14), listed
with sizes in logs/v10_batch_C2.tsv, into data/raw/v10_mouse/<GSE>/.
Each file is recorded in logs/v10_downloads.json (bytes, SHA-256, time).

    python fetch_v10_mouse.py
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from config import DATA_RAW, LOGS
from fetch_v10_features import fetch, sha256

FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"
OUT = DATA_RAW / "v10_mouse"

if __name__ == "__main__":
    batch = pd.read_csv(LOGS / "v10_batch_C2.tsv", sep="\t")
    man_path = LOGS / "v10_downloads.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    for _, r in batch.iterrows():
        d = OUT / r["gse"]
        d.mkdir(parents=True, exist_ok=True)
        dest = d / r["file"]
        url = f"{FTP}/{r['gse'][:-3]}nnn/{r['gse']}/suppl/{r['file']}"
        if not dest.exists():
            print(f"{r['gse']}: {r['file']}", flush=True)
            fetch(url, dest)
        manifest[f"C2:{r['file']}"] = dict(
            file=str(dest.relative_to(DATA_RAW)), url=url,
            bytes=dest.stat().st_size, sha256=sha256(dest), batch="C2",
            fetched=dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds"))
        man_path.write_text(json.dumps(manifest, indent=2))
    total = sum(v["bytes"] for k, v in manifest.items() if k.startswith("C2:"))
    print(f"C2: {len(batch)} files, {total / 1e6:.1f} MB -> {OUT}")
