# Copied verbatim from src/theory.py by make_tool.py.
# Do not edit here: edit src/theory.py and rebuild.
"""Closed-form behaviour of the rescue-fraction estimator.

Setting. For one gene, three arm means: H (healthy), D (disease untreated),
T (disease + therapy), estimated from n_H, n_D, n_T independent samples with
common residual SD sigma.

    disease effect   delta = D - H       est  dh = Dh - Hh
    treatment effect tau   = T - D       est  th = Th - Dh
    rescue fraction  rho   = -tau/delta  est  rh = -th/dh = (Dh - Th)/(Dh - Hh)

`rho` is the quantity reported in the literature as "percent normalisation",
"percent rescue", "fraction restored" or "reversal", and it is the basis of the
Rescued / Partially-rescued / Resistant / Worsened taxonomies.

Two structural problems, both derived here in closed form:

R1  dh and th SHARE the disease-arm estimate Dh, with opposite sign, so
        Cov(dh, th) = -Var(Dh) = -sigma^2 / n_D
    and the correlation is NEGATIVE and does not shrink as replicates grow.
    In a balanced design (n_H = n_D = n_T) it equals exactly -1/2 for every
    gene, every sigma and every n.

R2  rho-hat is a ratio of two correlated normals whose numerator and
    denominator share Dh with the SAME sign:
        A = Dh - Th   (numerator),  B = Dh - Hh  (denominator)
        Cov(A, B) = +Var(Dh) = sigma^2 / n_D
    so disease-arm noise alone drives A and B together and manufactures
    apparent rescue. Because thresholding rho-hat at r is the LINEAR event
    {A - r B >= 0}, the probability of any rescue call is an exact bivariate
    normal orthant probability -- no simulation needed.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


# --------------------------------------------------------------- R1
def shared_arm_correlation(n_H: float, n_D: float, n_T: float) -> float:
    """Corr(delta-hat, tau-hat) induced purely by the shared disease arm.

    = -(1/n_D) / sqrt((1/n_D + 1/n_H) (1/n_T + 1/n_D))

    Independent of sigma and of the true effects. Equals -0.5 when balanced.
    """
    vd = 1.0 / n_D + 1.0 / n_H
    vt = 1.0 / n_T + 1.0 / n_D
    return float(-(1.0 / n_D) / np.sqrt(vd * vt))


def ratio_numerator_denominator_moments(delta, tau, sigma, n_H, n_D, n_T):
    """Means and covariance of (A, B) with A = Dh - Th, B = Dh - Hh.

    rho-hat = A / B. Returns (mA, mB, C) with C the 2x2 covariance.
    """
    s2 = float(sigma) ** 2
    mA = -float(tau)          # E[Dh - Th] = D - T = -tau
    mB = float(delta)         # E[Dh - Hh] = delta
    vA = s2 * (1.0 / n_D + 1.0 / n_T)
    vB = s2 * (1.0 / n_D + 1.0 / n_H)
    cAB = s2 * (1.0 / n_D)    # the shared disease arm
    C = np.array([[vA, cAB], [cAB, vB]], dtype=float)
    return mA, mB, C


# --------------------------------------------------------------- R2
def prob_rho_at_least(r, delta, sigma, n_H, n_D, n_T, tau=0.0,
                      require_positive_delta_hat=True) -> float:
    """Exact P(rho-hat >= r [and delta-hat > 0]) for a Gaussian three-arm design.

    Thresholding the ratio is linear:  rho-hat >= r  with B > 0
    <=>  A - r B >= 0  and  B > 0.
    (A - r B, B) is bivariate normal, so this is an orthant probability.

    With tau = 0 (therapy does nothing at all) this is the FALSE RESCUE RATE
    at threshold r.
    """
    mA, mB, C = ratio_numerator_denominator_moments(
        delta, tau, sigma, n_H, n_D, n_T)

    L = np.array([[1.0, -float(r)], [0.0, 1.0]])   # (W1, W2) = (A - rB, B)
    m = L @ np.array([mA, mB])
    V = L @ C @ L.T

    if not require_positive_delta_hat:
        return float(stats.norm.sf(0.0, loc=m[0], scale=np.sqrt(V[0, 0])))

    # P(W1 >= 0, W2 >= 0) = P(-W1 <= 0, -W2 <= 0); flipping both signs
    # leaves the covariance unchanged.
    mvn = stats.multivariate_normal(mean=-m, cov=V, allow_singular=True)
    return float(mvn.cdf(np.zeros(2)))


def false_rescue_rate(r, delta, sigma, n_H, n_D, n_T) -> float:
    """P(rho-hat >= r, delta-hat > 0) when the therapy has NO effect (tau = 0),
    expressed conditional on the gene being called disease-perturbed in the
    direction delta > 0 -- i.e. among genes that enter a rescue analysis.
    """
    joint = prob_rho_at_least(r, delta, sigma, n_H, n_D, n_T, tau=0.0)
    vB = sigma ** 2 * (1.0 / n_D + 1.0 / n_H)
    p_pos = float(stats.norm.sf(0.0, loc=delta, scale=np.sqrt(vB)))
    return joint / p_pos if p_pos > 0 else np.nan


def false_normalisation_rate(delta, sigma, n_H, n_D, n_T, alpha=0.05,
                             crit=None) -> float:
    """P(a gene is called 'normalised' | the therapy did nothing).

    The significance ("Venn") estimand calls a gene normalised when the
    disease contrast D-H is significant AND the treated contrast T-H is not.
    Both contrasts share the healthy arm, so

        Cov(Dh - Hh, Th - Hh) = +Var(Hh) = sigma^2 / n_H,

    and the two tests are positively correlated by construction. When the
    therapy does nothing (T has the same mean as D) a gene is still called
    normalised whenever the two tests disagree by chance -- which they do at
    a rate set entirely by the arm sizes, not by any biology.

    `crit` is the critical value on the standardised scale (default: the
    normal two-sided alpha level). Returns the probability for a gene whose
    true disease effect is `delta`.
    """
    c = float(crit) if crit is not None else float(stats.norm.isf(alpha / 2))
    s2 = float(sigma) ** 2
    v1 = s2 * (1.0 / n_D + 1.0 / n_H)      # Var(Dh - Hh)
    v2 = s2 * (1.0 / n_T + 1.0 / n_H)      # Var(Th - Hh)
    cov = s2 / n_H                          # the shared healthy arm
    a1, a2 = c * np.sqrt(v1), c * np.sqrt(v2)

    C = np.array([[v1, cov], [cov, v2]])
    mvn = stats.multivariate_normal(mean=[delta, delta], cov=C,
                                    allow_singular=True)
    n2 = stats.norm(loc=delta, scale=np.sqrt(v2))

    # P(Z1 > a1, -a2 <= Z2 <= a2)
    p_hi = ((n2.cdf(a2) - mvn.cdf([a1, a2]))
            - (n2.cdf(-a2) - mvn.cdf([a1, -a2])))
    # P(Z1 < -a1, -a2 <= Z2 <= a2)
    p_lo = mvn.cdf([-a1, a2]) - mvn.cdf([-a1, -a2])
    return float(max(p_hi, 0.0) + max(p_lo, 0.0))


def conditional_false_normalisation_rate(delta, sigma, n_H, n_D, n_T,
                                         alpha=0.05, crit=None) -> float:
    """Among genes CALLED disease-disrupted, the fraction called 'normalised'
    when the therapy did nothing.

    This is the quantity directly comparable to a published statement of the
    form "N genes were disrupted; M (x%) were normalised by treatment". It is
    the share of that x% which noise alone would produce.

        P(T-H not significant | D-H significant, tau = 0)
    """
    c = float(crit) if crit is not None else float(stats.norm.isf(alpha / 2))
    joint = false_normalisation_rate(delta, sigma, n_H, n_D, n_T, crit=c)
    se1 = sigma * np.sqrt(1.0 / n_D + 1.0 / n_H)
    z = delta / se1
    p_disrupted = float(stats.norm.sf(c - z) + stats.norm.cdf(-c - z))
    return joint / p_disrupted if p_disrupted > 0 else np.nan


def rho_hat_quantiles(q, delta, sigma, n_H, n_D, n_T, tau=0.0):
    """Quantiles of rho-hat given delta-hat > 0, by inverting prob_rho_at_least.

    Uses the fact that P(rho-hat >= r | delta-hat > 0) is monotone in r.
    """
    q = np.atleast_1d(np.asarray(q, dtype=float))
    out = np.empty_like(q)
    lo, hi = -50.0, 50.0
    for i, qi in enumerate(q):
        target = 1.0 - qi          # P(rho >= r) = 1 - q
        a, b = lo, hi
        for _ in range(200):
            mid = 0.5 * (a + b)
            if false_rescue_rate(mid, delta, sigma, n_H, n_D, n_T) > target:
                a = mid
            else:
                b = mid
        out[i] = 0.5 * (a + b)
    return out if out.size > 1 else float(out[0])


# ------------------------------------------------- the Bayes limit of a call
#
# Telling a rescued gene (treated mean = healthy) from an unrescued one
# (treated mean = disease) is a test between two bivariate normals for the
# standardised contrasts x = (D - H)/sigma and y = (T - H)/sigma:
#
#     rescued      (x, y) ~ N((delta, 0),     S)
#     not rescued  (x, y) ~ N((delta, delta), S),
#     S = [[a, c], [c, b]],  a = 1/n_D + 1/n_H,  b = 1/n_T + 1/n_H,  c = 1/n_H.
#
# Even when the gene's true effect delta is known, the most powerful test
# (Neyman-Pearson) is linear in (x, y) and its separation is
#
#     d' = |delta| / sqrt(b - c^2/a),   AUC* = Phi(d' / sqrt(2)).
#
# A rule that does not know delta, trained or not, can only do worse, so AUC*
# bounds the AUC of every classifier of these data for genes of that effect.
# The test statistic is c x - a y; given x it has the same distribution
# whatever x is, so selecting genes on their disease contrast leaves the bound
# unchanged. In a balanced design (n per group) d'^2 = 2 n delta^2 / 3 and
#
#     AUC* = Phi(|delta| sqrt(n / 3)),
#
# and the statistic is T compared with the midpoint of H and D, which is the
# rescue fraction compared with one half: gene by gene, the statistic studies
# already compute is the optimal one.

def bayes_separation(delta, n_H, n_D, n_T):
    """d' of the most powerful test of rescue against no rescue for a gene
    of standardised effect delta (known), with group sizes n_H, n_D, n_T."""
    a = 1.0 / n_D + 1.0 / n_H
    b = 1.0 / n_T + 1.0 / n_H
    c = 1.0 / n_H
    return np.abs(np.asarray(delta, float)) / np.sqrt(b - c * c / a)


def bayes_auc(delta, n_H, n_D=None, n_T=None):
    """AUC* = Phi(d'/sqrt 2): the AUC no rule can exceed for genes of effect
    delta. Balanced when only n_H is given."""
    n_D = n_H if n_D is None else n_D
    n_T = n_H if n_T is None else n_T
    return stats.norm.cdf(bayes_separation(delta, n_H, n_D, n_T)
                          / np.sqrt(2.0))


def resolvable_effect(n, auc=0.80):
    """Smallest |delta| (residual SDs) whose rescue any rule can call with
    the given AUC at n units per group: z_auc * sqrt(3 / n)."""
    return float(stats.norm.ppf(auc) * np.sqrt(3.0 / n))


def units_needed(delta, auc=0.80):
    """Units per group at which a gene of effect delta reaches the given
    Bayes AUC: 3 z_auc^2 / delta^2."""
    return float(3.0 * stats.norm.ppf(auc) ** 2 / np.asarray(delta) ** 2)


def resolvable_fraction(grid, w, n, auc=0.80):
    """Share of genes, under the effect distribution (grid, w), whose rescue
    any rule could call with the given AUC at n units per group."""
    grid, w = np.asarray(grid, float), np.asarray(w, float)
    return float(w[np.abs(grid) >= resolvable_effect(n, auc)].sum())


def bayes_auc_selected(grid, w, n, alpha=0.05, df=None):
    """Expected Bayes AUC* over the genes a study would select (disease
    contrast significant at alpha, two-sided), and the share of them that
    are resolvable (AUC* >= 0.80), under the effect distribution (grid, w)
    at n units per group, balanced. Selection probability per effect uses
    the normal (or t with df) reference for x ~ N(delta, 2/n)."""
    grid, w = np.asarray(grid, float), np.asarray(w, float)
    se = np.sqrt(2.0 / n)
    crit = (stats.norm.isf(alpha / 2) if df is None
            else stats.t.isf(alpha / 2, df))
    z = grid / se
    p_sel = stats.norm.sf(crit - z) + stats.norm.cdf(-crit - z)
    ws = w * p_sel
    if ws.sum() <= 0:
        return np.nan, np.nan
    ws = ws / ws.sum()
    a = bayes_auc(grid, n)
    return float((ws * a).sum()), float(ws[a >= 0.80].sum())


# ------------------------------------------------- envelope / df inflation
def envelope_df(n_donor: int) -> int:
    """Degrees of freedom actually available for a between-donor envelope."""
    return max(n_donor - 1, 0)


def df_inflation_factor(n_donor: int, n_rep_per_donor: int,
                        conf: float = 0.95) -> float:
    """How much a replicate-level interval understates a donor-level one.

    Ratio of t critical values: t(donor df) / t(replicate df). A value of 2
    means a replicate-level CI is half as wide as it should be.
    """
    d_donor = envelope_df(n_donor)
    d_rep = n_donor * n_rep_per_donor - 1
    if d_donor <= 0:
        return np.inf
    a = 1.0 - (1.0 - conf) / 2.0
    return float(stats.t.ppf(a, d_donor) / stats.t.ppf(a, d_rep))


if __name__ == "__main__":
    print("R1: correlation between the disease effect and the treatment")
    print("    effect induced by sharing the disease arm\n")
    print(f"{'n_H':>4}{'n_D':>5}{'n_T':>5}{'corr(delta,tau)':>18}")
    for n in (2, 3, 4, 6, 10, 50, 1000):
        print(f"{n:>4}{n:>5}{n:>5}{shared_arm_correlation(n, n, n):>18.4f}")
    print("\n    unbalanced examples")
    for nh, nd, nt in [(9, 6, 8), (3, 3, 4), (20, 3, 3), (3, 20, 3)]:
        print(f"{nh:>4}{nd:>5}{nt:>5}"
              f"{shared_arm_correlation(nh, nd, nt):>18.4f}")

    print("\n\nR2: false rescue rate when the therapy does nothing (tau = 0),")
    print("    among genes with delta-hat > 0. sigma = 1.\n")
    hdr = f"{'delta/sigma':>12}" + "".join(
        f"{'r>=' + str(r):>11}" for r in (0.25, 0.5, 0.75, 1.0))
    print(hdr)
    for dz in (0.5, 1.0, 2.0, 3.0, 5.0):
        row = f"{dz:>12.1f}"
        for r in (0.25, 0.5, 0.75, 1.0):
            row += f"{false_rescue_rate(r, dz, 1.0, 3, 3, 4):>11.3f}"
        print(row)

    print("\n\nDegrees-of-freedom inflation from treating replicates as donors")
    print(f"\n{'donors':>7}{'reps/donor':>12}{'donor df':>10}"
          f"{'rep df':>8}{'CI width ratio':>16}")
    for nd, nr in [(2, 3), (2, 4), (3, 3), (3, 4), (4, 3), (6, 3)]:
        print(f"{nd:>7}{nr:>12}{envelope_df(nd):>10}{nd*nr-1:>8}"
              f"{df_inflation_factor(nd, nr):>16.2f}")
