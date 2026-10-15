# Copied verbatim from src/deconv.py by make_tool.py.
# Do not edit here: edit src/deconv.py and rebuild.
"""Effect-size deconvolution and design-aware prediction.

Observed standardised disease effects x_g = delta-hat_g / sigma_g contain
sampling noise: x_g | mu_g ~ N(mu_g, v) with v = 1/n_H + 1/n_D. Matching a
simulator to the observed x overstates the true effects, which is the error
the reviewer identified in the calibration. Here the distribution G of the
TRUE standardised effects mu is estimated by nonparametric maximum
likelihood (Kiefer-Wolfowitz NPMLE, fitted by EM on a fixed grid), the
standard empirical-Bayes g-modelling approach.

Given G and a planned design with m units per arm, the separation that any
statistic achieves in the symmetric null can then be PREDICTED by Monte
Carlo, without ever running the null. Agreement between predicted and
empirical separation across many series is the validation of the diagnostic.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from sham2 import auc


# --------------------------------------------------------------- NPMLE
def npmle(x, v, n_grid=241, iters=600, tol=1e-7, df=None):
    """Kiefer-Wolfowitz NPMLE of the mixing distribution of mu.

    x : observed standardised effects; v : their sampling variance (scalar).
    df : when given, the noise is t with df degrees of freedom (the residual
    SD is estimated, so the standardised effect is t- rather than normally
    distributed around mu); by default it is normal, as in the main analysis.
    Returns (grid, weights). Weights sum to one.
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return np.array([0.0]), np.array([1.0])
    lim = min(max(np.quantile(np.abs(x), 0.999) + 1.0, 2.0), 20.0)
    grid = np.linspace(-lim, lim, n_grid)
    sd = np.sqrt(v)
    if df is None or df > 1e5:
        L = stats.norm.pdf((x[:, None] - grid[None, :]) / sd) / sd
    else:
        L = stats.t.pdf((x[:, None] - grid[None, :]) / sd, df) / sd
    w = np.full(n_grid, 1.0 / n_grid)
    prev = -np.inf
    for _ in range(iters):
        mix = L @ w
        mix = np.maximum(mix, 1e-300)
        ll = np.log(mix).sum()
        w = w * (L / mix[:, None]).mean(axis=0)
        w = w / w.sum()
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    return grid, w


def sample_mu(grid, w, n, rng):
    return rng.choice(grid, size=n, p=w)


def draw_noise(n_genes, df, d0, rng):
    """True residual variances and their moderated estimates.

    Under the empirical-Bayes model behind variance moderation (Smyth 2004)
    true gene variances follow a scaled inverse chi-square prior with d0
    degrees of freedom, here on the standardised scale s0^2 = 1. Drawing
    them from that prior, rather than fixing every variance at s0^2, is what
    makes the moderated t statistic of a null gene follow t(df + d0) exactly,
    as it does in real data; with fixed variances the simulated tails are too
    light and significance-based calls are mispredicted.

    Returns (sigma2_true, s2_moderated, df_total).
    """
    d0 = float(d0)
    if not np.isfinite(d0) or d0 > 1e5:
        s2_true = np.ones(n_genes)
        d0 = 1e6
    else:
        s2_true = d0 / rng.chisquare(d0, n_genes)
    s2_raw = s2_true * rng.chisquare(df, n_genes) / df
    s2_mod = (d0 * 1.0 + df * s2_raw) / (d0 + df)
    return s2_true, s2_mod, df + d0


def mixture_summary(grid, w):
    a = np.abs(grid)
    order = np.argsort(a)
    cw = np.cumsum(w[order])
    med = float(a[order][np.searchsorted(cw, 0.5)])
    return dict(median_abs_mu=med,
                mean_sq_mu=float((w * grid ** 2).sum()),
                frac_abs_mu_gt_1=float(w[a > 1].sum()),
                frac_abs_mu_gt_2=float(w[a > 2].sum()))


# --------------------------------------------------- predicted separation
def predict_sham(grid, w, m, n_genes=20000, n_rep=4, seed=0,
                 gate_fdr=0.05, d0=np.inf):
    """Predicted AUC of each statistic in the symmetric null at m per arm.

    Mirrors sham2.score_split exactly, but on genes simulated from the
    deconvolved G with unit residual SD, so the prediction contains no
    information from the null experiment itself.
    """
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("ratio", "signed_tau", "z_tau", "nearest_arm",
                           "ratio_gated", "nearest_arm_gated", "oracle",
                           "frac_gated")}
    df = 2 * (m - 1)
    for _ in range(n_rep):
        mu = sample_mu(grid, w, n_genes, rng)
        s = 1.0 / np.sqrt(m)
        # residual variance: true per-gene values from the moderation prior,
        # and their moderated estimates from the reference arms
        s2_true, s2_mod, df_t = draw_noise(n_genes, df, d0, rng)
        sd = np.sqrt(s2_true)
        h = rng.normal(0, s, n_genes) * sd
        d = (mu + rng.normal(0, s, n_genes)) * sd
        tc = rng.normal(0, s, n_genes) * sd
        tn = (mu + rng.normal(0, s, n_genes)) * sd
        sig = np.sqrt(s2_mod)
        delta = d - h
        sgn = np.where(delta >= 0, 1.0, -1.0)
        se = sig / np.sqrt(m)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_c, r_n = (d - tc) / delta, (d - tn) / delta
        st_c, st_n = (d - tc) * sgn, (d - tn) * sgn
        z_c, z_n = st_c / (se * np.sqrt(2)), st_n / (se * np.sqrt(2))
        na_c = (np.abs(tc - d) - np.abs(tc - h)) / sig
        na_n = (np.abs(tn - d) - np.abs(tn - h)) / sig
        out["ratio"].append(auc(r_c, r_n))
        out["signed_tau"].append(auc(st_c, st_n))
        out["z_tau"].append(auc(z_c, z_n))
        out["nearest_arm"].append(auc(na_c, na_n))

        p = 2 * stats.t.sf(np.abs(delta / (se * np.sqrt(2))), df_t)
        from .ebayes import bh_fdr
        g = bh_fdr(p) < gate_fdr
        out["frac_gated"].append(float(g.mean()))
        out["ratio_gated"].append(auc(r_c[g], r_n[g]) if g.sum() >= 30
                                  else np.nan)
        out["nearest_arm_gated"].append(auc(na_c[g], na_n[g])
                                        if g.sum() >= 30 else np.nan)

        # oracle: true means and variances known, log-likelihood ratio
        llr_c = (mu ** 2 - 2 * mu * tc / sd) / (2 * s ** 2)
        llr_n = (mu ** 2 - 2 * mu * tn / sd) / (2 * s ** 2)
        out["oracle"].append(auc(llr_c, llr_n))
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
            for k, v in out.items()}


def predicted_error_rates(grid, w, n_H, n_D, n_T, n_genes=40000, seed=0,
                          d0=0.0):
    """Design-aware error rates for a PLANNED rescue experiment.

    Draws true effects from G, simulates a complete rescue and a null
    therapy at the planned arm sizes, and returns the probability that a
    completely rescued gene is reported as < 50% rescued, that an unrescued
    gene is reported as >= 50% rescued, and the ratio's separation.
    """
    rng = np.random.default_rng(seed)
    mu = sample_mu(grid, w, n_genes, rng)
    # the residual variance is ESTIMATED, as in a real analysis, from the
    # healthy and disease arms (n_H + n_D - 2 degrees of freedom) and
    # moderated across genes with the prior degrees of freedom d0 estimated
    # from the same data; true variances are drawn from that prior. Gating
    # with known variances and a normal reference overstates power
    # enormously at three or four units per arm.
    df = n_H + n_D - 2
    s2_true, s2_mod, df_t = draw_noise(n_genes, df, d0, rng)
    sd = np.sqrt(s2_true)
    h = rng.normal(0, 1 / np.sqrt(n_H), n_genes) * sd
    d = (mu + rng.normal(0, 1 / np.sqrt(n_D), n_genes)) * sd
    tc = rng.normal(0, 1 / np.sqrt(n_T), n_genes) * sd
    tn = (mu + rng.normal(0, 1 / np.sqrt(n_T), n_genes)) * sd
    with np.errstate(divide="ignore", invalid="ignore"):
        rc, rn = (d - tc) / (d - h), (d - tn) / (d - h)
    se = np.sqrt(s2_mod) * np.sqrt(1 / n_H + 1 / n_D)
    from .ebayes import bh_fdr
    p = 2 * stats.t.sf(np.abs((d - h) / se), df_t)
    g = bh_fdr(p) < 0.05
    gated = auc(rc[g], rn[g]) if g.sum() >= 30 else np.nan
    # the genes published studies classify: disease p < 0.05, uncorrected
    s05 = p < 0.05
    p05 = auc(rc[s05], rn[s05]) if s05.sum() >= 30 else np.nan
    # oracle at this design, true means known, on the same gene sets
    s_t = 1 / np.sqrt(n_T)
    llr_c = (mu ** 2 - 2 * mu * tc / sd) / (2 * s_t ** 2)
    llr_n = (mu ** 2 - 2 * mu * tn / sd) / (2 * s_t ** 2)
    return dict(missed_rescue=float(np.nanmean(rc < 0.5)),
                false_rescue=float(np.nanmean(rn >= 0.5)),
                auc_ratio=auc(rc, rn), auc_ratio_gated=gated,
                auc_ratio_p05=p05,
                frac_gated=float(g.mean()), n_gated=int(g.sum()),
                auc_oracle=auc(llr_c, llr_n),
                auc_oracle_gated=(auc(llr_c[g], llr_n[g]) if g.sum() >= 30
                                  else np.nan))
