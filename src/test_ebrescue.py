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
    bad += graded_checks()
    if bad:
        raise SystemExit("FAILED:\n" + "\n".join(bad))
    print("ebrescue: all checks passed")


def graded_checks():
    """The graded model on data simulated from it: the mean rescue fraction
    is recovered whether genes are rescued or not (mosaic) or every gene
    moves part of the way (graded), extra treated-group variance is
    recovered and not mistaken for graded rescue, and the per-gene posterior
    mean tracks the truth."""
    from deconv import npmle
    from ebrescue import fit_graded, posterior_graded
    bad = []
    m = 4
    for kind in ("mosaic", "graded"):
        for rho, tau in ((0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (0.5, 5.0)):
            rng = np.random.default_rng(int(100 * rho) + int(tau))
            n = 15000
            delta = np.where(rng.random(n) < 0.6, 0.0,
                             rng.normal(0, 1.2, n))
            s = 1 / np.sqrt(m)
            h = rng.normal(0, s, n)
            d = delta + rng.normal(0, s, n)
            if kind == "mosaic":
                r_g = (rng.random(n) < rho).astype(float)
            else:
                r_g = np.full(n, rho)
            t = ((1 - r_g) * delta + rng.normal(0, s, n) +
                 rng.normal(0, np.sqrt(tau / m), n))
            x, y = d - h, t - h
            gr, ww = npmle(x, 2 / m, n_grid=121)
            fg = fit_graded(x, y, gr, ww, m, m, m, c_eff=0.5)
            po = posterior_graded(fg)
            big = np.abs(delta) >= 1.5
            r = np.corrcoef(po["rho_mean"][big], r_g[big])[0, 1] \
                if kind == "mosaic" else np.nan
            line = (f"graded model, {kind} rho={rho} tau={tau}: rho_bar "
                    f"{fg['rho_bar']:.3f}, tau {fg['tau']:g}, gene r "
                    f"{r:.2f}")
            print(line)
            if abs(fg["rho_bar"] - rho) > 0.05:
                bad.append(line)
            if abs(fg["tau"] - tau) > max(1.0, 0.4 * tau):
                bad.append(line)
            # extra treated-group variance (tau = 5 at m = 4 multiplies the
            # treated contrast's variance by 3.5) costs per-gene information
            if kind == "mosaic" and r < (0.6 if tau == 0 else 0.45):
                bad.append(line)
    return bad


if __name__ == "__main__":
    main()
