# Copied verbatim from src/ebayes.py by make_tool.py.
# Do not edit here: edit src/ebayes.py and rebuild.
"""Linear models with empirical-Bayes variance moderation (Smyth 2004).

A self-contained reimplementation of the parts of limma's `lmFit`/`eBayes`
that this project needs, so the pipeline runs with numpy/scipy only.
Validated against closed-form t-tests in `test_ebayes.py`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special, stats


# ----------------------------------------------------------------- trigamma inv
def _trigamma_inverse(x: np.ndarray | float) -> np.ndarray:
    """Solve trigamma(y) = x for y, by Newton iteration on 1/sqrt scale.

    Mirrors limma's `trigammaInverse`. Returns inf where x <= 0.
    """
    x = np.asarray(x, dtype=float)
    y = np.full_like(x, np.nan)

    bad = ~np.isfinite(x)
    y[bad] = np.nan
    big = x > 1e7
    small = x < 1e-6
    ok = ~(bad | big | small) & (x > 0)

    y[big] = 1.0 / np.sqrt(x[big])
    y[small] = 1.0 / x[small]
    y[(x <= 0) & ~bad] = np.inf

    if ok.any():
        xi = x[ok]
        # initial value (limma's)
        yi = 0.5 + 1.0 / xi
        for _ in range(60):
            tri = special.polygamma(1, yi)
            dif = tri * (1.0 - tri / xi) / special.polygamma(2, yi)
            yi = yi + dif
            if np.max(np.abs(dif), initial=0.0) < 1e-12:
                break
        y[ok] = yi
    return y


def fit_prior(s2: np.ndarray, df: np.ndarray | float):
    """Fit the scaled inverse chi-square prior to residual variances.

    Returns (d0, s0_2): prior degrees of freedom and prior variance.
    Method of moments on log s2 (Smyth 2004, eqs. 6-9).
    """
    s2 = np.asarray(s2, dtype=float)
    df = np.broadcast_to(np.asarray(df, dtype=float), s2.shape)

    ok = np.isfinite(s2) & (s2 > 0) & (df > 0)
    if ok.sum() < 2:
        return np.inf, float(np.nanmedian(s2[ok])) if ok.any() else np.nan

    z = np.log(s2[ok])
    dfo = df[ok]
    e = z - special.digamma(dfo / 2.0) + np.log(dfo / 2.0)

    n = e.size
    ebar = e.mean()
    # unbiased empirical variance of e minus its expected within-gene part
    var_e = ((e - ebar) ** 2).sum() / (n - 1)
    target = var_e - np.mean(special.polygamma(1, dfo / 2.0))

    if target <= 0:
        d0 = np.inf
        s0_2 = float(np.exp(ebar))
    else:
        d0 = float(2.0 * _trigamma_inverse(target))
        s0_2 = float(np.exp(ebar + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))
    return d0, s0_2


# --------------------------------------------------------------------- lm fit
@dataclass
class LMFit:
    coef: np.ndarray        # genes x p
    s2: np.ndarray          # genes, residual variance
    df_resid: float
    XtXinv: np.ndarray      # p x p
    X: np.ndarray
    genes: np.ndarray
    s2_post: np.ndarray | None = None
    df_total: float | None = None
    d0: float | None = None
    s0_2: float | None = None


def fit_lm(Y: np.ndarray, X: np.ndarray, genes=None) -> LMFit:
    """Least-squares fit of Y (genes x samples) on design X (samples x p)."""
    Y = np.asarray(Y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    assert Y.shape[1] == n, f"Y has {Y.shape[1]} samples, X has {n}"

    rank = np.linalg.matrix_rank(X)
    assert rank == p, f"design is rank deficient: rank {rank} < {p} columns"

    XtXinv = np.linalg.inv(X.T @ X)
    B = Y @ X @ XtXinv            # genes x p
    resid = Y - B @ X.T
    df_resid = float(n - p)
    s2 = (resid ** 2).sum(axis=1) / df_resid
    if genes is None:
        genes = np.arange(Y.shape[0])
    return LMFit(coef=B, s2=s2, df_resid=df_resid, XtXinv=XtXinv, X=X,
                 genes=np.asarray(genes))


def ebayes(fit: LMFit) -> LMFit:
    """Add empirical-Bayes moderated variances to a fit, in place."""
    d0, s0_2 = fit_prior(fit.s2, fit.df_resid)
    if np.isinf(d0):
        s2_post = np.full_like(fit.s2, s0_2)
        df_total = np.inf
    else:
        s2_post = (d0 * s0_2 + fit.df_resid * fit.s2) / (d0 + fit.df_resid)
        df_total = fit.df_resid + d0
    fit.s2_post = s2_post
    fit.df_total = df_total
    fit.d0 = d0
    fit.s0_2 = s0_2
    return fit


# ------------------------------------------------------------------ contrasts
def contrast(fit: LMFit, cvec: np.ndarray, moderated: bool = True):
    """Estimate and test a linear contrast c'beta.

    Returns dict with est, se, t, p (two-sided), df.
    """
    cvec = np.asarray(cvec, dtype=float)
    est = fit.coef @ cvec
    vfac = float(cvec @ fit.XtXinv @ cvec)
    if moderated:
        assert fit.s2_post is not None, "call ebayes() first"
        se = np.sqrt(fit.s2_post * vfac)
        df = fit.df_total
    else:
        se = np.sqrt(fit.s2 * vfac)
        df = fit.df_resid
    with np.errstate(divide="ignore", invalid="ignore"):
        t = est / se
    if np.isinf(df):
        p = 2.0 * stats.norm.sf(np.abs(t))
    else:
        p = 2.0 * stats.t.sf(np.abs(t), df)
    return {"est": est, "se": se, "t": t, "p": p, "df": df, "vfac": vfac}


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out
