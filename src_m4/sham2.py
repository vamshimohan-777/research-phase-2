"""Symmetric real-data nulls, scored by the ratio AND by non-ratio statistics.

Two defects in the earlier null construction are fixed here.

1. Asymmetry. The earlier "complete rescue" null halved the healthy arm and
   the "no rescue" null halved the disease arm, so the two designs differed.
   For a gene with no disease effect the rescue fraction is then a ratio of
   correlated normals centred at Var(D)/(Var(D)+Var(H)): 1/3 in one design and
   2/3 in the other. An AUC below 0.5 was a property of the construction, not
   of the metric.

   Here both arms are split once, into H1/H2 and D1/D2 of equal size m, and
   BOTH designs use the same reference arms H1 and D1:

       complete rescue :  H = H1, D = D1, T = H2
       no rescue       :  H = H1, D = D1, T = D2

   The only thing that differs is where T came from. For a gene with no
   disease effect the two cases are identically distributed, so an AUC of 0.5
   means exactly no information. The disease gate is computed from H1 and D1
   alone, so it is identical in both designs and cannot bias the comparison.

2. Attribution. An AUC that tracks disease-signature strength could reflect
   the ratio's defects or simply the impossibility of telling T~H from T~D
   when H and D barely differ. To separate the two, every split is scored by
   the ratio and by statistics that do not divide, plus an oracle ceiling.
   If the ratio does as well as the best non-ratio statistic, the problem is
   power; if it does clearly worse, the problem is the ratio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ebayes import bh_fdr, fit_prior

STATS = ("ratio", "signed_tau", "z_tau", "nearest_arm", "eb_ratio")


def _arm_means(logx, cols):
    return logx[cols].to_numpy(float).mean(axis=1)


def _pooled_sigma(logx, groups):
    """Within-arm residual SD pooled across groups, EB-shrunk across genes.

    Returns the moderated SD and its degrees of freedom, which include the
    prior's (df + d0): a moderated variance tested on the residual degrees
    of freedom alone is far too conservative at three or four units per
    group. (Until 14 Oct 2026 the residual df was returned here, which made
    the observed FDR gate of the constructed experiments stricter than the
    one in every other analysis and in the prediction.)
    """
    ss, df = 0.0, 0
    for cols in groups:
        m = logx[cols].to_numpy(float)
        ss = ss + ((m - m.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        df += m.shape[1] - 1
    s2 = ss / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2 = (d0 * s02 + df * s2) / (d0 + df)
        df_total = df + d0
    else:
        s2 = np.full_like(s2, s02)
        df_total = 1e6
    return np.sqrt(s2), df_total


def split_units(st, rng):
    """One symmetric split: equal halves of H and D. Returns column lists."""
    H = list(st.index[st["arm"] == "H"])
    D = list(st.index[st["arm"] == "D"])
    m = min(len(H), len(D)) // 2
    if m < 2:
        return None
    H = list(rng.permutation(H))
    D = list(rng.permutation(D))
    return H[:m], H[m:2 * m], D[:m], D[m:2 * m]


def score_split(logx, H1, H2, D1, D2):
    """All statistics for one split, under both truths.

    Returns dict stat -> (scores_complete, scores_none), plus the gate and
    the reference-arm disease effect.
    """
    m = len(H1)
    h = _arm_means(logx, H1)
    d = _arm_means(logx, D1)
    t_c = _arm_means(logx, H2)          # truth: complete rescue
    t_n = _arm_means(logx, D2)          # truth: no rescue

    # noise level estimated from the reference arms only (identical in both
    # designs, so it cannot favour either)
    sig, df = _pooled_sigma(logx, [H1, D1])
    se_arm = sig / np.sqrt(m)

    delta = d - h
    sgn = np.sign(delta)
    sgn[sgn == 0] = 1.0

    # disease gate from the reference arms only
    p = 2 * stats.t.sf(np.abs(delta / (se_arm * np.sqrt(2))), df)
    gate = bh_fdr(p) < 0.05

    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for name, t in (("c", t_c), ("n", t_n)):
            tau = d - t                              # treatment effect
            out.setdefault("ratio", {})[name] = tau / delta
            out.setdefault("signed_tau", {})[name] = tau * sgn
            out.setdefault("z_tau", {})[name] = tau * sgn / (se_arm * np.sqrt(2))
            # is T nearer the healthy arm than the disease arm?
            out.setdefault("nearest_arm", {})[name] = \
                (np.abs(t - d) - np.abs(t - h)) / sig

    # empirical-Bayes shrunk ratio: a bivariate-normal prior on the true
    # (delta, r) estimated by moment correction, then posterior means.
    #
    # The prior MUST be one object shared by both designs. Fitting it per
    # design lets it learn each experiment's global rescue level, which then
    # separates the two designs even for genes with no disease effect (the
    # validation suite measured AUC 0.72 on pure null data that way). Fitting
    # it on the stacked observations of both designs gives a prior that is
    # agnostic about which one a gene came from, so only per-gene information
    # can distinguish them.
    s2 = se_arm ** 2
    # noise covariance of (delta-hat, r-hat): both contain -h-hat
    V = np.stack([np.stack([2 * s2, s2], -1),
                  np.stack([s2, 2 * s2], -1)], -2)        # genes x 2 x 2
    obs_c = np.vstack([delta, t_c - h]).T
    obs_n = np.vstack([delta, t_n - h]).T
    stacked = np.vstack([obs_c, obs_n])
    U = np.cov(stacked.T) - V.mean(axis=0)
    w, Q = np.linalg.eigh(U)
    U = (Q * np.clip(w, 1e-8, None)) @ Q.T                # make PSD
    gain = np.einsum("ij,gjk->gik", U, np.linalg.inv(U[None] + V))
    for name, obs in (("c", obs_c), ("n", obs_n)):
        post = np.einsum("gik,gk->gi", gain, obs)
        with np.errstate(divide="ignore", invalid="ignore"):
            out.setdefault("eb_ratio", {})[name] = 1.0 - post[:, 1] / post[:, 0]

    return out, gate, delta, sig, m


def auc(pos, neg):
    """P(score | complete) > P(score | none), ties counted half."""
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 20 or len(neg) < 20:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    rp = r[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def oracle_auc(delta_true_over_sigma, m, n_mc=200_000, rng=None):
    """Ceiling: the best pooled AUC achievable at m units per arm when the
    true arm means are KNOWN, for genes with the given |delta|/sigma.

    With known means the Bayes-optimal statistic for "T~H versus T~D" is the
    log-likelihood ratio (delta^2 - 2*delta*T)/(2 s^2), s^2 = sigma^2/m.
    No data-driven statistic can do better.
    """
    rng = rng or np.random.default_rng(0)
    dz = np.asarray(delta_true_over_sigma, float)
    dz = dz[np.isfinite(dz)]
    if len(dz) == 0:
        return np.nan
    s = 1.0 / np.sqrt(m)
    gi = rng.integers(0, len(dz), n_mc)
    gj = rng.integers(0, len(dz), n_mc)
    di, dj = dz[gi], dz[gj]
    t_c = rng.normal(0.0, s, n_mc)          # T ~ H
    t_n = dj + rng.normal(0.0, s, n_mc)     # T ~ D
    llr_c = (di ** 2 - 2 * di * t_c) / (2 * s ** 2)
    llr_n = (dj ** 2 - 2 * dj * t_n) / (2 * s ** 2)
    return float(np.mean(llr_c > llr_n) + 0.5 * np.mean(llr_c == llr_n))


def run_series(logx, st, n_splits=25, seed=0, min_gated=30):
    """Symmetric shams for one series. Returns a tidy frame of AUCs."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_splits):
        sp = split_units(st, rng)
        if sp is None:
            return None
        H1, H2, D1, D2 = sp
        out, gate, delta, sig, m = score_split(logx, H1, H2, D1, D2)
        for g_name, mask in (("all", np.ones_like(gate)), ("gated", gate)):
            if mask.sum() < min_gated:
                continue
            for s_name in STATS:
                pos = out[s_name]["c"][mask]
                neg = out[s_name]["n"][mask]
                rows.append(dict(split=k, gene_set=g_name, stat=s_name,
                                 auc=auc(pos, neg), n_genes=int(mask.sum()),
                                 m=m))
    return pd.DataFrame(rows)
