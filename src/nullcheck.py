"""Shared pieces for checking the within-group null: sample sex inferred from
expression, grouping factors read from the series matrix, a mean-trended
empirical-Bayes prior (limma-trend), and the inflation factor.

Two halves of one group should differ only by chance. At least one gene at a
false discovery rate below 0.05 should then appear in about 5% of such
comparisons, and the genomic inflation factor (median chi-square over its
expectation) should be near 1. Each piece here exists to find out why a
dataset departs from that.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import special, stats

from ebayes import _trigamma_inverse, fit_prior

# NCBI Gene IDs. Y-linked genes broadly expressed in male tissue and cells,
# XIST, and the X genes that escape inactivation (their dosage differs by sex)
Y_GENES = {6192: "RPS4Y1", 8653: "DDX3Y", 7404: "UTY", 8284: "KDM5D",
           9086: "EIF1AY", 8287: "USP9Y", 7544: "ZFY", 22829: "NLGN4Y",
           246126: "TXLNGY", 5616: "PRKY", 9087: "TMSB4Y"}
X_INACT = {7503: "XIST", 9383: "TSIX"}
X_ESCAPE = {8242: "KDM5C", 7403: "KDM6A", 1654: "DDX3X", 7543: "ZFX",
            1964: "EIF1AX", 6191: "RPS4X", 5613: "PRKX", 8239: "USP9X"}
SEX_GENES = {**Y_GENES, **X_INACT, **X_ESCAPE}
# Y genes used to call a sample male: expressed in nearly every male cell type
Y_CORE = (6192, 8653, 7404, 8284, 9086, 8287, 7544)


def infer_sex(counts, genes):
    """'M', 'F' or '?' per sample from Y-linked and XIST expression.

    A sample is male when the summed Y-gene CPM exceeds 5 and female when it
    is below 0.5 with XIST present or absent (male lines can lose Y and
    female lines can erode XIST, so Y is the primary signal)."""
    g = np.asarray(genes).astype(str)
    lib = counts.sum(axis=0).astype(float)
    ix = np.isin(g, [str(k) for k in Y_CORE])
    y = counts[ix].sum(axis=0) / lib * 1e6
    xi = np.isin(g, ["7503"])
    x = counts[xi].sum(axis=0) / lib * 1e6
    out = np.where(y > 5, "M", np.where(y < 0.5, "F", "?"))
    # a sample with neither Y nor XIST is left as called by Y (female lines
    # with eroded XIST are common); one with both is ambiguous
    out = np.where((y > 5) & (x > 20), "?", out)
    return out, y, x


# fields that record who or what a unit is, or how it was processed
_GROUPING = re.compile(
    r"donor|individual|patient|subject|person|participant|family|"
    r"\bline\b|cell line|clone|ipsc|hipsc|brainid|brain id|\bid\b|"
    r"batch|run|lane|flow ?cell|library|replicate|differentiation|"
    r"experiment|plate|chip|seq|sex|gender", re.I)
_SKIP = re.compile(r"^(age|rin|ph|pmi|weight|height|bmi|totalnum|percent|"
                   r"concentration|time|days?|week)", re.I)


def grouping_factors(meta, contrast=None):
    """Characteristics fields that group the retained samples: at least two
    levels, at least one level shared by two or more samples, and not every
    sample in its own level. Continuous measurements are skipped."""
    out = {}
    for f in meta.columns:
        if f == contrast or _SKIP.match(f):
            continue
        v = meta[f].astype(str).str.strip()
        if (v == "").all():
            continue
        lev = v.value_counts()
        if len(lev) < 2 or lev.max() < 2 or len(lev) == len(v):
            continue
        # a numeric field with many levels is a measurement, not a factor
        num = pd.to_numeric(v, errors="coerce")
        if num.notna().all() and len(lev) > len(v) / 2:
            continue
        out[f] = v.to_numpy()
    return out


def fit_prior_trend(s2, df, amean, frac=0.4):
    """limma's fitFDist with a covariate: the prior variance follows mean
    expression, the prior degrees of freedom are shared. Returns (d0, s02)
    with s02 one value per gene."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    s2 = np.asarray(s2, float)
    ok = np.isfinite(s2) & (s2 > 0)
    z = np.log(s2[ok])
    e = z - special.digamma(df / 2.0) + np.log(df / 2.0)
    a = np.asarray(amean, float)[ok]
    rng = np.ptp(a) if a.size else 1.0
    fit = lowess(e, a, frac=frac, it=0, delta=0.01 * rng,
                 return_sorted=False)
    emean = np.interp(np.asarray(amean, float), np.sort(a),
                      fit[np.argsort(a)])
    resid = e - fit
    var_e = (resid ** 2).sum() / max(len(e) - 4, 1)
    target = var_e - special.polygamma(1, df / 2.0)
    if target <= 0:
        d0 = np.inf
        s02 = np.exp(emean)
    else:
        d0 = float(2.0 * _trigamma_inverse(target))
        s02 = np.exp(emean + special.digamma(d0 / 2.0) - np.log(d0 / 2.0))
    return d0, s02


def moderate(s2, df, amean=None):
    """Posterior variance and total df, constant or trended prior."""
    if amean is None:
        d0, s02 = fit_prior(s2, df)
    else:
        d0, s02 = fit_prior_trend(s2, df, amean)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0, d0
    return np.broadcast_to(s02, s2.shape).astype(float), 1e6, np.inf


def two_group_t(A, B, trend=False):
    """Moderated t of mean(B) - mean(A) with the variance pooled from A and B
    (the test a study would run on the two groups). Returns p values."""
    k1, k2 = A.shape[1], B.shape[1]
    df = k1 + k2 - 2
    s2 = (((A - A.mean(1, keepdims=True)) ** 2).sum(1) +
          ((B - B.mean(1, keepdims=True)) ** 2).sum(1)) / df
    am = np.hstack([A, B]).mean(1) if trend else None
    s2p, dft, _ = moderate(s2, df, am)
    t = (B.mean(1) - A.mean(1)) / np.sqrt(s2p * (1 / k1 + 1 / k2))
    return 2 * stats.t.sf(np.abs(t), dft)


def inflation(p):
    """Genomic inflation factor: median chi-square(1) over its null median."""
    p = np.clip(np.asarray(p, float), 1e-300, 1.0)
    return float(np.median(stats.chi2.isf(p, 1)) / stats.chi2.ppf(0.5, 1))


def balanced_halves(strata, rng, k=None):
    """Two disjoint halves of k units each, as balanced as possible on the
    strata: each stratum is shuffled and dealt alternately, starting with a
    random half. Returns index arrays into `strata`."""
    strata = np.asarray(strata)
    n = len(strata)
    k = k or n // 2
    a, b = [], []
    levels = list(pd.unique(strata))
    rng.shuffle(levels)
    turn = int(rng.integers(2))
    for lev in levels:
        ix = rng.permutation(np.where(strata == lev)[0])
        for i in ix:
            (a if turn == 0 else b).append(i)
            turn ^= 1
    # trim to k each (the dealing leaves |len(a) - len(b)| <= 1)
    a, b = rng.permutation(a)[:k], rng.permutation(b)[:k]
    if len(a) < k or len(b) < k:
        return None
    return np.asarray(a), np.asarray(b)


def grouped_halves(groups, strata, rng, k=None):
    """Halves that keep all samples of a group (donor, line) together, dealt
    by stratum as in balanced_halves; each half is then cut to the same
    number of samples. Returns None when the groups cannot fill both."""
    groups = np.asarray(groups)
    strata = np.asarray(strata)
    ug = pd.unique(groups)
    # one stratum label per group (its most common)
    gstr = np.array([pd.Series(strata[groups == g]).mode().iloc[0]
                     for g in ug])
    order = balanced_halves(gstr, rng, k=len(ug) // 2)
    if order is None:
        return None
    ga, gb = ug[order[0]], ug[order[1]]
    a = np.where(np.isin(groups, ga))[0]
    b = np.where(np.isin(groups, gb))[0]
    kk = min(len(a), len(b)) if k is None else min(k, len(a), len(b))
    if kk < 2:
        return None
    return rng.permutation(a)[:kk], rng.permutation(b)[:kk]
