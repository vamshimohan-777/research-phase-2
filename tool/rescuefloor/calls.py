# Copied verbatim from src/calls.py by make_tool.py.
# Do not edit here: edit src/calls.py and rebuild.
"""The gene-level rescue calls that published rescue studies make.

A study first selects the genes the disorder changed (the "disease genes",
by a significance gate on disease versus healthy), then calls each one
rescued or not. Four rules cover the published practice:

  direction the treated arm has moved toward healthy by any amount,
            (D - T) / (D - H) > 0 ("at least partially rescued")
  ratio     the treated arm recovers at least half of the disease effect,
            (D - T) / (D - H) >= 0.5 ("percent normalisation")
  venn      the treated arm no longer differs significantly from healthy
            (p >= 0.05), the overlap-of-gene-lists criterion
  reversal  the treated arm differs significantly from disease (p < 0.05)
            in the direction of healthy

The same function is applied to real arm means in the null experiments and
cohort, and to simulated arm means in the predictions, so the two cannot
drift apart.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .ebayes import bh_fdr

GATES = ("p05", "fdr05")
RULES = ("direction", "ratio", "venn", "reversal")


def calls(h, d, t, s2, df, n_H, n_D, n_T):
    """Rescue calls for one treated arm.

    h, d, t : arm means (genes); s2 : residual variance per gene, already
    moderated; df : its degrees of freedom. Returns the two gates and a dict
    rule -> boolean 'called rescued' per gene.
    """
    delta = d - h
    p_d = 2 * stats.t.sf(np.abs(delta) / np.sqrt(s2 * (1 / n_H + 1 / n_D)), df)
    gates = {"p05": p_d < 0.05, "fdr05": bh_fdr(p_d) < 0.05}

    sgn = np.where(delta >= 0, 1.0, -1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (d - t) / delta
    p_th = 2 * stats.t.sf(np.abs(t - h) / np.sqrt(s2 * (1 / n_T + 1 / n_H)), df)
    z_td = (d - t) * sgn / np.sqrt(s2 * (1 / n_T + 1 / n_D))
    p_td = 2 * stats.t.sf(np.abs(z_td), df)
    rules = {"direction": ratio > 0,
             "ratio": ratio >= 0.5,
             "venn": p_th >= 0.05,
             "reversal": (p_td < 0.05) & (z_td > 0)}
    return gates, rules


def rates(gates, rules, min_genes=10):
    """Share of gated genes called rescued, per gate and rule."""
    out = {}
    for g, mask in gates.items():
        n = int(mask.sum())
        out[f"n_{g}"] = n
        for r, called in rules.items():
            out[f"{g}_{r}"] = (float(called[mask].mean()) if n >= min_genes
                               else np.nan)
    return out


def simulate_rates(grid, w, n_H, n_D, n_T, d0, n_genes=40000, seed=0):
    """Predicted call rates under complete and absent rescue at a design.

    True standardised disease effects are drawn from the deconvolved G; the
    residual variance is estimated with n_H + n_D - 2 degrees of freedom and
    moderated with the prior degrees of freedom d0 estimated from the same
    data, exactly as in the real analysis. Also returns, for the gated genes,
    the share whose true effect is at least one residual SD, which shows how
    much of a gene list is real disease signal.
    """
    from .deconv import draw_noise
    rng = np.random.default_rng(seed)
    mu = rng.choice(grid, size=n_genes, p=w)
    df = n_H + n_D - 2
    s2_true, s2, df_t = draw_noise(n_genes, df, d0, rng)
    sd = np.sqrt(s2_true)
    h = rng.normal(0, 1 / np.sqrt(n_H), n_genes) * sd
    d = (mu + rng.normal(0, 1 / np.sqrt(n_D), n_genes)) * sd
    t_c = rng.normal(0, 1 / np.sqrt(n_T), n_genes) * sd
    t_n = (mu + rng.normal(0, 1 / np.sqrt(n_T), n_genes)) * sd
    out = {}
    for name, t in (("c", t_c), ("n", t_n)):
        gates, rules = calls(h, d, t, s2, df_t, n_H, n_D, n_T)
        for k, v in rates(gates, rules).items():
            out[k if k.startswith("n_") else f"{k}_{name}"] = v
    for g, mask in gates.items():
        out[f"{g}_true_effect_ge1"] = (float((np.abs(mu[mask]) >= 1).mean())
                                       if mask.sum() >= 10 else np.nan)
    for k in [k for k in out if k.startswith("n_")]:
        out[k.replace("n_", "frac_")] = out.pop(k) / n_genes
    return out
