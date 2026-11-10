"""Why do candidate series fail the design rule? Count each failure point."""
from __future__ import annotations

import gzip
from collections import Counter

import numpy as np

import build_corpus as bc

reasons = Counter()
arm_sizes = []
for f in sorted(bc.MATRIX_CACHE.glob("*.gz")):
    df = bc.sample_table(gzip.open(f, "rt", errors="replace").read())
    if df is None or df.shape[1] == 0:
        reasons["no characteristics"] += 1
        continue
    fields = [c for c in df.columns if bc.CONTRAST_FIELD.match(c)]
    if not fields:
        reasons["no contrast-like field name"] += 1
        continue
    got_ctrl = False
    best_pair = 0
    for c in fields:
        vc = df[c].str.strip().value_counts()
        ctrl = [v for v in vc.index if bc.CONTROL.search(v)]
        if len(ctrl) == 1:
            got_ctrl = True
            cval = ctrl[0]
            case = [v for v in vc.index if v != cval]
            if case:
                pair = min(vc[cval], max(vc[v] for v in case))
                best_pair = max(best_pair, pair)
    if not got_ctrl:
        reasons["contrast field but no single control-like level"] += 1
        continue
    arm_sizes.append(best_pair)
    if best_pair < bc.MIN_ARM:
        reasons[f"smaller arm < {bc.MIN_ARM} before purity"] += 1
        continue
    if bc.choose_design(df) is None:
        reasons["lost in purity stratification"] += 1
    else:
        reasons["PASSES design rule"] += 1

for k, v in reasons.most_common():
    print(f"  {v:>4}  {k}")
if arm_sizes:
    a = np.array(arm_sizes)
    print("\n  smaller-arm size where a control level exists:")
    for lo, hi in [(1, 2), (3, 3), (4, 5), (6, 9), (10, 10**6)]:
        print(f"    {lo:>2}-{hi if hi < 10**6 else '+':<3}: "
              f"{int(((a >= lo) & (a <= hi)).sum())}")
