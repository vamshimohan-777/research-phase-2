"""Empirical-Bayes reading of a rescue experiment, gene by gene and as a whole.

A rescue experiment gives, for every gene, the healthy, disease and treated
group means. In units of the gene's residual SD (sigma, the moderated
estimate, treated as known),

    x = (D - H) / sigma  ~  N(delta, 1/m_D + 1/m_H)            disease effect
    y = (T - H) / sigma  ~  N(0,     1/m_T + 1/m_H)  if T is rescued (like H)
                          ~  N(delta, 1/m_T + 1/m_H)  if T is not (like D)

with Cov(x, y) = 1/m_H because both contain H. The true disease effect delta
is unknown, but its distribution G across genes is estimated from x alone by
nonparametric maximum likelihood (deconv.npmle), which never sees the treated
group. Integrating delta over G gives, for each gene, the likelihood of its
data under "rescued" (L_c) and "not rescued" (L_n). Three things follow.

  * The likelihood ratio L_c / L_n is the best possible per-gene statistic for
    telling a rescued from an unrescued gene when G is right (Neyman-Pearson);
    its AUC bounds what any classifier of these data can reach.
  * The share of genes whose treated group behaves like healthy tissue, pi,
    is estimated by maximising sum_g log(pi L_c + (1 - pi) L_n). Genes without
    a disease effect have L_c = L_n and carry no weight, so pi is not inflated
    by genes selected by chance: this replaces the share of a selected gene
    list, whose floor is set by those genes.
  * The posterior that a gene is refractory (not rescued, with a real disease
    effect) gives refractory lists whose expected false discovery proportion
    is controlled.

Genes are not independent (they share samples), so the likelihood is a
composite one and its curvature understates the uncertainty of pi; intervals
are therefore taken from validation experiments with known pi, as for the
calibrated position.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _cov(m_h, m_d, m_t, tau2=0.0):
    a = 1.0 / m_d + 1.0 / m_h          # Var(x)
    b = 1.0 / m_t + 1.0 / m_h + tau2   # Var(y), with any extra treated-group
    c = 1.0 / m_h                      # variance; Cov(x, y)
    return a, b, c


def components(x, y, grid, w, m_h, m_d, m_t, c_eff=0.0, df=None, tau2=0.0):
    """Per-gene likelihoods integrated over the effect distribution.

    df: when given, (x, y) is bivariate t with df degrees of freedom (both
    are divided by the same estimated SD); by default bivariate normal.
    tau2: extra variance of the treated group, in residual-variance units: a
    treated group handled apart from the reference groups differs from them
    by more than sampling noise (batch, litter, culture), for rescued and
    unrescued genes alike.
    Returns dict with L_c, L_n (rescued / not rescued), and Ln_eff, the part
    of L_n coming from effects |delta| >= c_eff (a refractory gene must have a
    disease effect to be called one)."""
    x = np.asarray(x, float)[:, None]
    y = np.asarray(y, float)[:, None]
    g = np.asarray(grid, float)[None, :]
    a, b, c = _cov(m_h, m_d, m_t, tau2)
    if df is None or df > 1e5:
        s = np.sqrt(b - c * c / a)
        px = stats.norm.pdf((x - g) / np.sqrt(a)) / np.sqrt(a)   # genes x k
        resid = c / a * (x - g)
        Kc = px * (stats.norm.pdf((y - resid) / s) / s) * w[None, :]
        Kn = px * (stats.norm.pdf((y - g - resid) / s) / s) * w[None, :]
    else:
        det = a * b - c * c
        u = x - g

        def biv_t(v):
            q = (b * u * u - 2 * c * u * v + a * v * v) / det
            return (1 + q / df) ** (-(df + 2) / 2) / (2 * np.pi *
                                                      np.sqrt(det))
        px = stats.t.pdf(u / np.sqrt(a), df) / np.sqrt(a)
        Kc = biv_t(y) * w[None, :]
        Kn = biv_t(y - g) * w[None, :]
    eff = (np.abs(np.asarray(grid)) >= c_eff)[None, :]
    return dict(L_c=Kc.sum(1), L_n=Kn.sum(1), Ln_eff=(Kn * eff).sum(1),
                Lc_eff=(Kc * eff).sum(1), L_x=(px * w[None, :]).sum(1))


def fit_pi(L_c, L_n, weights=None):
    """Maximum (composite) likelihood estimate of the rescued share pi in
    [0, 1]: the log-likelihood is concave in pi, so its derivative is
    monotone and is solved by bisection."""
    L_c = np.maximum(np.asarray(L_c, float), 1e-300)
    L_n = np.maximum(np.asarray(L_n, float), 1e-300)
    wt = np.ones_like(L_c) if weights is None else np.asarray(weights, float)

    def score(p):
        return np.sum(wt * (L_c - L_n) / (p * L_c + (1 - p) * L_n))

    if score(0.0) <= 0:
        return 0.0
    if score(1.0) >= 0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def loglik(L_c, L_n, pi):
    return float(np.sum(np.log(np.maximum(pi * L_c + (1 - pi) * L_n,
                                          1e-300))))


def fit_pi_tau(x, y, grid, w, m_h, m_d, m_t, c_eff=0.0, df=None,
               taus=(0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0,
                     3.0, 5.0, 8.0, 12.0, 20.0)):
    """Rescued share and extra treated-group variance, jointly.

    tau2 is profiled over a grid (in units of the variance of the treated
    group's mean, i.e. multiples of 1/m_t), pi maximised for each. Genes
    without a disease effect have the same likelihood under both hypotheses
    but still measure how far the treated group sits from its source group,
    which is what pins tau2 down. A treated group from another clone, batch
    or cohort differs from its source by about one residual variance (tau
    near m_t) or more. Returns (pi, tau2, components at the optimum)."""
    best = None
    for tf in taus:
        tau2 = tf / m_t
        comp = components(x, y, grid, w, m_h, m_d, m_t, c_eff, df, tau2)
        p = fit_pi(comp["L_c"], comp["L_n"])
        ll = loglik(comp["L_c"], comp["L_n"], p)
        if best is None or ll > best[0]:
            best = (ll, p, tau2, comp)
    return best[1], best[2], best[3]


def information(L_c, L_n, pi):
    """Composite-likelihood information about pi summed over genes, and the
    effective number of fully informative genes it corresponds to."""
    L_c = np.maximum(np.asarray(L_c, float), 1e-300)
    L_n = np.maximum(np.asarray(L_n, float), 1e-300)
    p = min(max(pi, 0.02), 0.98)
    num = (L_c - L_n) ** 2
    den = (p * L_c + (1 - p) * L_n) ** 2
    info = float(np.sum(num / den))
    return info


def posterior(comp, pi):
    """Per-gene posterior probabilities: rescued, refractory with a disease
    effect (|delta| >= c_eff), and the Bayes log-likelihood ratio."""
    L_c = np.maximum(comp["L_c"], 1e-300)
    L_n = np.maximum(comp["L_n"], 1e-300)
    tot = pi * L_c + (1 - pi) * L_n
    return dict(p_rescued=pi * L_c / tot,
                p_refractory=(1 - pi) * comp["Ln_eff"] / tot,
                llr=np.log(L_c) - np.log(L_n))


def ash_lfsr(x, s, nullweight=10.0, iters=500, tol=1e-8):
    """Local false sign rate under ashr's model (Stephens 2017): the effects
    follow a mixture of normals centred at zero, N(0, sigma_k^2), including
    a point mass at zero (sigma_0 = 0), with weights fitted by EM under ashr's
    null-biased Dirichlet penalty (weight `nullweight` on the null). x are the
    estimates and s their standard error (scalar or per gene); ashr's
    default grid of mixture SDs is used. Returns (lfsr, weights, sds)."""
    x = np.asarray(x, float)
    s = np.broadcast_to(np.asarray(s, float), x.shape)
    smin = float(np.min(s)) / 10.0
    smax = 2.0 * np.sqrt(max(np.max(x * x - s * s), smin ** 2 * 4))
    sds = [0.0]
    v = smin
    while v < smax * np.sqrt(2):
        sds.append(v)
        v *= np.sqrt(2)
    sds = np.array(sds)
    tot = np.sqrt(sds[None, :] ** 2 + s[:, None] ** 2)
    L = stats.norm.pdf(x[:, None] / tot) / tot                    # genes x K
    K = len(sds)
    pi = np.full(K, 1.0 / K)
    pen = np.ones(K)
    pen[0] = nullweight
    prev = -np.inf
    for _ in range(iters):
        mix = np.maximum(L @ pi, 1e-300)
        r = L * pi[None, :] / mix[:, None]
        pi = r.sum(0) + (pen - 1)
        pi = np.maximum(pi, 0)
        pi = pi / pi.sum()
        ll = np.log(mix).sum() + np.sum((pen - 1) * np.log(np.maximum(pi,
                                                                       1e-300)))
        if ll - prev < tol * abs(ll):
            break
        prev = ll
    post = L * pi[None, :]
    post = post / np.maximum(post.sum(1, keepdims=True), 1e-300)
    # posterior of delta within component k: N(mu, var)
    sk2 = sds[None, :] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = x[:, None] * sk2 / (sk2 + s[:, None] ** 2)
        sd = np.sqrt(sk2 * s[:, None] ** 2 / (sk2 + s[:, None] ** 2))
        p_pos = np.where(sd > 0, stats.norm.sf(-mu / sd), 0.0)
    p_zero = post[:, 0]
    p_gt = (post[:, 1:] * p_pos[:, 1:]).sum(1)
    p_lt = 1.0 - p_gt - p_zero
    return np.minimum(p_gt + p_zero, p_lt + p_zero), pi, sds


def fdp_list(p_ref, alpha=0.10, min_p=0.5):
    """Largest list of genes, most probably refractory first, whose expected
    false discovery proportion (mean posterior of not being refractory) is at
    most alpha. Returns a boolean mask."""
    p_ref = np.asarray(p_ref, float)
    order = np.argsort(-p_ref)
    fdp = np.cumsum(1 - p_ref[order]) / np.arange(1, len(order) + 1)
    ok = np.where((fdp <= alpha) & (p_ref[order] >= min_p))[0]
    mask = np.zeros(len(p_ref), bool)
    if ok.size:
        mask[order[: ok.max() + 1]] = True
    return mask


# ------------------------------------------------ graded (continuous) rescue
#
# The model above lets a gene be rescued or not. A treatment may instead move
# a gene part of the way: with rescue fraction rho its treated group sits a
# fraction (1 - rho) of the disease effect from healthy tissue, so
#
#     y ~ N((1 - rho) * delta, 1/m_T + 1/m_H)      with Cov(x, y) = 1/m_H.
#
# rho = 1 and rho = 0 are the two states of the model above. Here rho has its
# own distribution F on a grid over [0, 1], estimated, like G, by
# nonparametric maximum likelihood (EM) from all genes at once; genes without
# a disease effect have the same likelihood for every rho and carry no weight.
# The mean of F is the mean rescue fraction, which equals the rescued share
# when each gene is rescued or not and the common fraction when every gene
# moves part of the way, so it is the one experiment-level quantity whose
# truth does not depend on which of the two happened. Each gene gets a
# posterior over rho: a continuous rescue fraction with a credible interval.

RHO_GRID = np.linspace(0.0, 1.0, 21)
TAU_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0,
            20.0)
# version 10 (pre-registered, analysis plan section 3.1c): after the coarse
# profile, tau is refined within the bracket around the coarse optimum on
# this grid together with the coarse points, steps of 0.25 up to 10 and of 1
# from 10 to 20; the version-9 grid stopped at 3, 5, 8, ..., which put one
# real reading exactly on the fit rule's threshold
TAU_FINE = tuple(float(v) for v in np.round(np.concatenate(
    [np.arange(0.0, 10.0 + 1e-9, 0.25), np.arange(11.0, 20.0 + 1e-9, 1.0)]),
    2))


def _prune(grid, w, eps=1e-5):
    """Support of an NPMLE: grid points carrying non-negligible weight (EM
    leaves tiny weights everywhere; dropping mass below eps changes no
    likelihood by more than that share)."""
    grid, w = np.asarray(grid, float), np.asarray(w, float)
    keep = w > eps
    if not keep.any():
        keep = w >= w.max()
    return grid[keep], w[keep] / w[keep].sum()


def graded_likelihood(x, y, grid, w, m_h, m_d, m_t, rho_grid=RHO_GRID,
                      df=None, tau2=0.0, c_eff=0.0):
    """Per-gene likelihood of (x, y) at each rescue fraction rho_k, with the
    disease effect integrated over G. Returns (L, L_eff), genes x K, the
    second counting only effects |delta| >= c_eff."""
    gr, ww = _prune(grid, w)
    x = np.asarray(x, float)[:, None]
    y = np.asarray(y, float)[:, None]
    g = gr[None, :]
    a, b, c = _cov(m_h, m_d, m_t, tau2)
    det = a * b - c * c
    u = x - g
    eff = (np.abs(gr) >= c_eff)[None, :]
    n, K = x.shape[0], len(rho_grid)
    L, Le = np.empty((n, K)), np.empty((n, K))
    norm = 1.0 / (2 * np.pi * np.sqrt(det))
    for k, r in enumerate(rho_grid):
        v = y - (1.0 - r) * g
        q = (b * u * u - 2 * c * u * v + a * v * v) / det
        if df is None or df > 1e5:
            dens = norm * np.exp(-0.5 * q)
        else:
            dens = norm * (1 + q / df) ** (-(df + 2) / 2)
        Kk = dens * ww[None, :]
        L[:, k] = Kk.sum(1)
        Le[:, k] = (Kk * eff).sum(1)
    return L, Le


def fit_rho(L, f0=None, iters=400, tol=1e-9):
    """NPMLE of the distribution F of rescue fractions on the grid, by EM
    accelerated with SQUAREM (Varadhan and Roland 2008), which keeps EM's
    monotone ascent but needs far fewer steps when many genes carry little
    information. Returns (weights, log-likelihood)."""
    L = np.maximum(np.asarray(L, float), 1e-300)
    # genes whose likelihood is the same at every rho say nothing about F
    spread = L.max(1) / L.min(1)
    L = L[spread > 1.0 + 1e-6]
    K = L.shape[1]
    if L.shape[0] == 0:
        return np.full(K, 1.0 / K), 0.0
    L = L / L.max(1, keepdims=True)         # rescale rows: same maximiser

    def em(f):
        mix = L @ f
        g = f * (L / mix[:, None]).mean(0)
        return g / g.sum()

    def ll_of(f):
        return float(np.log(np.maximum(L @ f, 1e-300)).sum())

    f = np.full(K, 1.0 / K) if f0 is None else np.asarray(f0, float).copy()
    f = np.maximum(f, 1e-10)
    f /= f.sum()
    ll = ll_of(f)
    for _ in range(iters):
        f1 = em(f)
        f2 = em(f1)
        r, v = f1 - f, (f2 - f1) - (f1 - f)
        nv = np.sqrt((v * v).sum())
        if nv < 1e-14:
            f_new = f2
        else:
            alpha = min(-np.sqrt((r * r).sum()) / nv, -1.0)
            fp = f - 2 * alpha * r + alpha * alpha * v
            fp = np.maximum(fp, 1e-12)
            f_new = em(fp / fp.sum())
            if ll_of(f_new) < ll_of(f2):
                f_new = f2
        ll_new = ll_of(f_new)
        f = f_new
        if ll_new - ll < tol * max(abs(ll_new), 1.0):
            ll = ll_new
            break
        ll = ll_new
    return f, ll


def fit_graded(x, y, grid, w, m_h, m_d, m_t, rho_grid=RHO_GRID, df=None,
               c_eff=0.5, taus=TAU_GRID, n_sub=4000, seed=0, fine=TAU_FINE):
    """Distribution of rescue fractions with extra treated-group variance
    profiled out (tau2 in multiples of 1/m_t, as in fit_pi_tau).

    Genes without a disease effect pin tau2 down (their treated contrast is
    centred on zero whatever rho is), and genes with one pin F down, so a
    treated group that sits apart from its source group and a treatment that
    moves every gene part of the way are told apart. The profile over tau2 is
    first run over the coarse grid `taus` on a random subset of n_sub genes
    (all genes when there are fewer), then over the points of `fine` and
    `taus` inside the bracket of the coarse optimum on the same genes, and
    finally on all genes at the best value and its two neighbours on that
    combined grid. fine=None gives the version-9 profile. Returns a dict
    with F, the mean rescue fraction, the share of genes rescued at least
    halfway, tau (times m_t), the log-likelihood, and the per-gene
    likelihoods."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    xo, yo = x[ok], y[ok]

    def profile(xs, ys, cand, f0=None):
        best = None
        for tf in cand:
            tau2 = tf / m_t
            L, Le = graded_likelihood(xs, ys, grid, w, m_h, m_d, m_t,
                                      rho_grid, df, tau2, c_eff)
            f, _ = fit_rho(L, f0)
            f0 = f
            # tau2 is compared on the likelihood of every gene, including
            # those that say nothing about rho
            ll = float(np.log(np.maximum(L @ f, 1e-300)).sum())
            if best is None or ll > best["ll"]:
                best = dict(ll=ll, f=f, tau2=tau2, tf=tf, L=L, Le=Le)
        return best

    taus = list(taus)
    if fine is None:
        if len(xo) > n_sub and len(taus) > 3:
            sub = np.random.default_rng(seed).choice(len(xo), n_sub,
                                                     replace=False)
            j = taus.index(profile(xo[sub], yo[sub], taus)["tf"])
            cand = taus[max(j - 1, 0): j + 2]
        else:
            cand = taus
        best = profile(xo, yo, cand)
    else:
        sub = (np.random.default_rng(seed).choice(len(xo), n_sub,
                                                  replace=False)
               if len(xo) > n_sub else np.arange(len(xo)))
        coarse = profile(xo[sub], yo[sub], taus)
        j = taus.index(coarse["tf"])
        lo, hi = taus[max(j - 1, 0)], taus[min(j + 1, len(taus) - 1)]
        comb = sorted(set(taus) | set(fine))
        inside = [v for v in comb if lo <= v <= hi]
        tf = profile(xo[sub], yo[sub], inside, coarse["f"])["tf"]
        k = comb.index(tf)
        cand = comb[max(k - 1, 0): k + 2]
        best = profile(xo, yo, cand)
    f = best["f"]
    rg = np.asarray(rho_grid)
    return dict(f=f, rho_bar=float(f @ rg),
                share_half=float(f[rg >= 0.5].sum()),
                share_full=float(f[rg >= 0.95].sum()),
                tau=best["tau2"] * m_t, ll=best["ll"], L=best["L"],
                Le=best["Le"], ok=ok, rho_grid=rg)


def posterior_graded(fit, level=0.90):
    """Per-gene posterior over rho: mean rescue fraction, a central credible
    interval, the probability of recovering at least half the disease
    effect, and of being refractory (less than half, with a disease effect
    of at least c_eff). Arrays are over the genes used in the fit."""
    L, Le, f, rg = fit["L"], fit["Le"], fit["f"], fit["rho_grid"]
    post = np.maximum(L, 1e-300) * f[None, :]
    tot = post.sum(1)
    post = post / tot[:, None]
    cdf = np.cumsum(post, 1)
    a = (1 - level) / 2
    lo = rg[np.minimum((cdf < a).sum(1), len(rg) - 1)]
    hi = rg[np.minimum((cdf < 1 - a).sum(1), len(rg) - 1)]
    low = rg < 0.5
    p_ref = (Le[:, low] * f[low][None, :]).sum(1) / np.maximum(
        (np.maximum(L, 1e-300) * f[None, :]).sum(1), 1e-300)
    return dict(rho_mean=post @ rg, rho_lo=lo, rho_hi=hi,
                p_half=post[:, ~low].sum(1), p_refractory=p_ref)


def read(h, d, t, sig, m_h, m_d, m_t, grid=None, w=None, c_eff=0.5,
         genes=None):
    """Everything for one experiment from group means and residual SDs.

    grid, w: the effect distribution; estimated here from x by NPMLE when not
    given. `genes` restricts the fit to a subset (e.g. expressed genes)."""
    from deconv import npmle
    x = (d - h) / sig
    y = (t - h) / sig
    ok = np.isfinite(x) & np.isfinite(y)
    if genes is not None:
        ok &= genes
    if grid is None:
        grid, w = npmle(x[ok], 1.0 / m_d + 1.0 / m_h)
    comp = components(x[ok], y[ok], grid, w, m_h, m_d, m_t, c_eff)
    pi = fit_pi(comp["L_c"], comp["L_n"])
    post = posterior(comp, pi)
    return dict(pi=pi, info=information(comp["L_c"], comp["L_n"], pi),
                ok=ok, x=x, y=y, grid=grid, w=w, **post)
