"""Per-gene rescue likelihoods and gene features for the gene-level model of
rescue (analysis plan v10, section 3.5).

For one experiment (healthy H, untreated disease D, treated T; genes x
samples, log scale) every gene's likelihood is tabulated at rescue fractions
rho from -1 to 2 in steps of 0.05 (values outside [0, 1] allow overshoot and
worsening), exactly as the graded model of version 9 defines it: disease and
treated contrasts in units of the moderated residual SD, bivariate t noise,
the disease effect integrated over its NPMLE distribution G (from H and D
only), and the treated group's extra variance tau profiled by the version-10
profile (ebrescue.fit_graded). Because selection would depend only on the
disease contrast x, L_g(rho) is proportional to p(y_g | x_g, rho) and no
gene selection biases it.

Also returned per gene, the plan's G7 features (from the experiment itself):
mean log expression in H, log residual SD, posterior mean |delta|, direction
of the disease effect; and P(|delta| >= 0.5 SD | x), which defines the
disease-affected genes the evaluation is scored on.

    import rescue_lik; tab = rescue_lik.table(H, D, T)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import TABDIR

RHO = np.round(np.arange(-1.0, 2.0 + 1e-9, 0.05), 2)
C_EFF = 0.5
AFFECTED = 0.5           # |delta| threshold defining a disease-affected gene


def table(H, D, T, rho=RHO, seed=0, with_band=False):
    from calls import simulate_rates
    from deconv import npmle
    from ebayes import fit_prior
    from ebrescue import _prune, fit_graded, graded_likelihood
    nH, nD, nT = H.shape[1], D.shape[1], T.shape[1]
    df = nH + nD - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2m, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    else:
        s2m, dft = np.full_like(s2, s02), 1e6
    sig = np.sqrt(s2m)
    h, d, t = H.mean(1), D.mean(1), T.mean(1)
    x, y = (d - h) / sig, (t - h) / sig
    dfe = dft if dft < 1e5 else None
    grid, w = npmle(x, 1 / nH + 1 / nD, n_grid=121, df=dfe)
    fg = fit_graded(x, y, grid, w, nH, nD, nT, df=dfe, c_eff=C_EFF, seed=seed)
    tau2 = fg["tau"] / nT
    L, _ = graded_likelihood(x, y, grid, w, nH, nD, nT, rho_grid=rho,
                             df=dfe, tau2=tau2, c_eff=C_EFF)
    logL = np.log(np.maximum(L, 1e-300))
    # posterior of the disease effect given x alone
    gr, ww = _prune(grid, w)
    sd = np.sqrt(1 / nH + 1 / nD)
    u = (x[:, None] - gr[None, :]) / sd
    px = (stats.t.pdf(u, dfe) if dfe else stats.norm.pdf(u)) * ww[None, :]
    post = px / np.maximum(px.sum(1, keepdims=True), 1e-300)
    p_aff = (post * (np.abs(gr) >= AFFECTED)[None, :]).sum(1)
    abs_delta = post @ np.abs(gr)
    tot = logL.sum(0)
    k = int(np.argmax(tot))
    rho0 = float(rho[k])
    if 0 < k < len(rho) - 1:        # parabolic refinement of the maximum
        a, b, c = tot[k - 1], tot[k], tot[k + 1]
        den = a - 2 * b + c
        if den < 0:
            rho0 = float(rho[k] + 0.5 * (a - c) / den * (rho[1] - rho[0]))
    out = dict(logL=logL.astype(np.float32), x=x, y=y, p_aff=p_aff,
               abs_delta=abs_delta, expr=h, log_sd=np.log(sig),
               direction=np.sign(x), info=logL.max(1) - logL.min(1),
               rho0=rho0, tau=float(fg["tau"]), rho_bar=float(fg["rho_bar"]),
               n_H=nH, n_D=nD, n_T=nT, d0=float(d0) if np.isfinite(d0) else 0.0)
    if with_band:
        from run_eb_validation import RULES
        r = simulate_rates(grid, w, nH, nD, nT, d0 if np.isfinite(d0) else 0.0,
                           n_genes=30000, seed=seed)
        out["band"] = float(np.mean([r[f"p05_{u}_c"] - r[f"p05_{u}_n"]
                                     for u in RULES]))
    return out


# ------------------------------------------------------------ gene mapping
_FEAT = {}


def feature_table(species):
    if species not in _FEAT:
        f = pd.read_csv(TABDIR / f"v10_gene_features_{species}.csv.gz",
                        index_col=0, low_memory=False)
        f["entrez"] = (pd.to_numeric(f["entrez"], errors="coerce")
                       .astype("Int64").astype(str))
        _FEAT[species] = f
    return _FEAT[species]


def map_genes(ids, species):
    """Row of the species' feature table for each gene identifier (Ensembl
    with or without version, NCBI Gene ID, or symbol); -1 when unmapped."""
    f = feature_table(species)
    pos = pd.Series(np.arange(len(f)), index=f.index)
    by_entrez = pd.Series(np.arange(len(f)), index=f["entrez"]).groupby(level=0).first()
    by_symbol = pd.Series(np.arange(len(f)), index=f["symbol"].astype(str)) \
        .groupby(level=0).first()
    out = np.full(len(ids), -1, dtype=np.int64)
    for i, g in enumerate(ids):
        g = str(g)
        if g.startswith("ENS"):
            out[i] = pos.get(g.split(".")[0], -1)
        elif g.isdigit():
            out[i] = by_entrez.get(g, -1)
        else:
            out[i] = by_symbol.get(g, -1)
    return out
