"""Print the sample groups and count files of named GEO series.

    python screen_list.py GSE160146 GSE180630 ...
"""
from __future__ import annotations

import sys
import time

from find_asd_treatments import FTP, ascii_safe, groups, listing, matrix_header

if __name__ == "__main__":
    for gse in sys.argv[1:]:
        try:
            samples = matrix_header(gse)
            lab, use = groups(samples)
            files = listing(f"{FTP}/{gse[:-3]}nnn/{gse}/suppl/")
        except Exception as e:                       # noqa: BLE001
            print(f"{gse}: {e}")
            continue
        print("=" * 90)
        print(f"{gse}  n={len(samples)}  fields: {use}")
        for g, m in sorted(lab.items(), key=lambda t: -t[1])[:14]:
            print(ascii_safe(f"   {m:>3}  {g[:140]}"))
        print(ascii_safe(f"   titles: {[s['title'] for s in samples[:6]]}"))
        print(ascii_safe(f"   files: {files[:6]}"))
        sys.stdout.flush()
        time.sleep(0.3)
