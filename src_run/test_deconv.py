"""Validation of the deconvolution and of the predicted-separation machinery."""
from __future__ import annotations

import numpy as np
import pandas as pd

from deconv import mixture_summary, npmle, predict_sham
from sham2 import run_series

FAILED = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


rng = np.random.default_rng(5)

# 1. NPMLE recovers a known two-point-plus-null mixture
G = 30000
mu = np.where(rng.random(G) < 0.8, 0.0, rng.choice([-2.0, 2.0], G))
v = 1 / 4 + 1 / 4
x = mu + rng.normal(0, np.sqrt(v), G)
grid, w = npmle(x, v)
near0 = w[np.abs(grid) < 0.5].sum()
near2 = w[np.abs(np.abs(grid) - 2) < 0.5].sum()
check("NPMLE recovers null mass", abs(near0 - 0.8) < 0.04, f"{near0:.3f} vs 0.80")
check("NPMLE recovers signal mass", abs(near2 - 0.2) < 0.04, f"{near2:.3f} vs 0.20")
summ = mixture_summary(grid, w)
check("deconvolved |mu|>1 matches truth", abs(summ["frac_abs_mu_gt_1"] - 0.2) < 0.04,
      f"{summ['frac_abs_mu_gt_1']:.3f}")
naive = np.mean(np.abs(x) > 1)
check("observed |x|>1 overstates it (the reviewer's point)", naive > 0.25,
      f"observed {naive:.3f} vs true 0.200")

# 2. predicted separation matches the empirical null on data drawn from G
for label, mu_true in [("heavy-tailed effects",
                        np.abs(rng.standard_t(4, 8000)) * 0.9),
                       ("mostly null",
                        np.where(rng.random(8000) < 0.85, 0.0,
                                 rng.normal(0, 2.5, 8000)))]:
    n = 8                                     # per arm, so m = 4
    H = rng.normal(0, 1, (len(mu_true), n))
    D = rng.normal(0, 1, (len(mu_true), n)) + mu_true[:, None]
    cols = [f"h{i}" for i in range(n)] + [f"d{i}" for i in range(n)]
    lx = pd.DataFrame(np.hstack([H, D]), columns=cols)
    st = pd.DataFrame({"arm": ["H"] * n + ["D"] * n}, index=cols)
    emp = run_series(lx, st, n_splits=12, seed=7)
    e = emp[emp["gene_set"] == "all"].groupby("stat")["auc"].mean()

    xhat = (D.mean(1) - H.mean(1)) / np.sqrt(
        (H.var(1, ddof=1) + D.var(1, ddof=1)) / 2)
    g2, w2 = npmle(xhat, 2 / n)
    pr = predict_sham(g2, w2, m=4, n_genes=20000, n_rep=3)
    for s in ("ratio", "nearest_arm", "z_tau"):
        check(f"predicted = empirical, {s}, {label}",
              abs(pr[s] - e[s]) < 0.03,
              f"pred {pr[s]:.3f} emp {e[s]:.3f}")

print("\nALL TESTS PASSED" if not FAILED else f"\nFAILURES: {FAILED}")
raise SystemExit(1 if FAILED else 0)
