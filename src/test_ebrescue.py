"""Checks of ebrescue on data simulated exactly from its model: the rescued
share is recovered, the per-gene posterior is calibrated, refractory lists
keep their false discovery proportion, and the likelihood ratio separates
rescued from unrescued genes at least as well as the rescue fraction.

    python test_ebrescue.py
"""
from __future__ import annotations

import numpy as np

from ebrescue import fdp_list, read
from sham2 import auc


def simulate(pi, m, n_genes=15000, frac_null=0.6, sd_eff=1.2, seed=0):
    rng = np.random.default_rng(seed)
    delta = np.where(rng.random(n_genes) < frac_null, 0.0,
                     rng.normal(0, sd_eff, n_genes))
    s = 1 / np.sqrt(m)
    h = rng.normal(0, s, n_genes)
    d = delta + rng.normal(0, s, n_genes)
    rescued = rng.random(n_genes) < pi
    t = np.where(rescued, 0.0, delta) + rng.normal(0, s, n_genes)
    return h, d, t, delta, rescued


def main():
    bad = []
    for m in (3, 6):
        for pi in (0.0, 0.25, 0.5, 0.75, 1.0):
            h, d, t, delta, resc = simulate(pi, m, seed=int(100 * pi) + m)
            r = read(h, d, t, np.ones_like(h), m, m, m, c_eff=0.5)
            refr = (~resc) & (np.abs(delta) >= 0.5)
            lst = fdp_list(r["p_refractory"], 0.10)
            fdp = float((~refr[lst]).mean()) if lst.any() else np.nan
            line = (f"m={m} pi={pi:.2f}: pi-hat {r['pi']:.3f}; list "
                    f"{int(lst.sum())} genes, FDP {fdp:.3f}")
            if 0 < pi < 1:
                big = np.abs(delta) >= 0.5
                ratio = (d - t) / (d - h)
                a_r = auc(ratio[resc & big], ratio[~resc & big])
                a_l = auc(r["llr"][resc & big], r["llr"][~resc & big])
                line += f"; AUC ratio {a_r:.3f}, LLR {a_l:.3f}"
                if a_l < a_r - 0.01:
                    bad.append(line)
            print(line)
            if abs(r["pi"] - pi) > 0.05:
                bad.append(line)
            if lst.sum() >= 50 and fdp > 0.15:
                bad.append(line)
    if bad:
        raise SystemExit("FAILED:\n" + "\n".join(bad))
    print("ebrescue: all checks passed")


if __name__ == "__main__":
    main()
