"""Validation of the symmetric null construction in sham2.py."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sham2 import STATS, oracle_auc, run_series

FAILED = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def synth(G, n, dz, rng):
    """G genes, n units per arm, true disease effect dz (sigma units)."""
    H = rng.normal(0, 1, (G, n))
    D = rng.normal(0, 1, (G, n)) + dz[:, None]
    X = np.hstack([H, D])
    cols = [f"h{i}" for i in range(n)] + [f"d{i}" for i in range(n)]
    st = pd.DataFrame({"arm": ["H"] * n + ["D"] * n}, index=cols)
    return pd.DataFrame(X, columns=cols), st


rng = np.random.default_rng(11)

# 1. no disease effect anywhere: every statistic must sit at 0.5
lx, st = synth(6000, 8, np.zeros(6000), rng)
res = run_series(lx, st, n_splits=20, seed=1)
a = res[res["gene_set"] == "all"].groupby("stat")["auc"].mean()
for s in STATS:
    check(f"null genes give AUC 0.5 for {s}", abs(a[s] - 0.5) < 0.02,
          f"AUC {a[s]:.3f}")

# 2. strong disease effect: every sensible statistic should separate well
lx, st = synth(6000, 8, np.full(6000, 3.0), rng)
res = run_series(lx, st, n_splits=10, seed=2)
a = res[res["gene_set"] == "all"].groupby("stat")["auc"].mean()
for s in ("ratio", "nearest_arm", "z_tau"):
    check(f"strong effect separates for {s}", a[s] > 0.85, f"AUC {a[s]:.3f}")

# 3. the oracle is an upper bound on every data-driven statistic
dz = np.abs(rng.standard_t(4, 6000)) * 0.8
lx, st = synth(6000, 8, dz, rng)
res = run_series(lx, st, n_splits=10, seed=3)
a = res[res["gene_set"] == "all"].groupby("stat")["auc"].mean()
orc = oracle_auc(dz, m=4)
check("oracle bounds every statistic", all(a[s] <= orc + 0.01 for s in STATS),
      f"oracle {orc:.3f}, best {a.max():.3f} ({a.idxmax()})")

# 4. the gate is computed from shared reference arms, so it cannot create a
#    difference between the two truths on null genes
lx, st = synth(6000, 8, np.zeros(6000), rng)
res = run_series(lx, st, n_splits=20, seed=4, min_gated=1)
g = res[res["gene_set"] == "gated"]
if len(g):
    check("gating on null data stays at 0.5",
          abs(g.groupby("stat")["auc"].mean().mean() - 0.5) < 0.06,
          f"mean gated AUC {g['auc'].mean():.3f} over {len(g)} rows")
else:
    check("gating on null data selects (almost) nothing", True,
          "no gene passed FDR, as expected")

print("\nALL TESTS PASSED" if not FAILED else f"\nFAILURES: {FAILED}")
raise SystemExit(1 if FAILED else 0)
