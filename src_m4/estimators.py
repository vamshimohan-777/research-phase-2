"""Rescue classifiers: the three used in the literature, and the proposed one.

All operate on a donor-level summary of a three/four-arm experiment and return
a label per gene drawn from a fixed vocabulary, so they can be scored against
simulated ground truth on equal terms.

Arms:  H healthy, D disease untreated, T disease + therapy,
       S disease + control oligo/vehicle (optional).

The literature classifiers
--------------------------
`classify_significance`  the Venn / "overlapping gene list" approach: a gene is
    Restored if the disease contrast is significant and the treated-vs-healthy
    contrast is not. Absence of evidence is read as evidence of normality.

`classify_ratio`  the "percent normalisation" approach: bin the point estimate
    rho-hat = -tau-hat/delta-hat into Restored / Partial / Refractory /
    Overcorrected / Worsened. No uncertainty is propagated through the ratio.

`classify_ratio_ci`  a more careful version of the same idea: bin rho-hat but
    require its Fieller confidence interval to fall inside one bin. Included to
    show that fixing the interval does not fix the estimand.

The proposed classifier
-----------------------
`classify_envelope`  works in the (delta, r) plane with r = T - H the residual,
    never forming a ratio. A gene is
      Restored     if the disease effect is established AND the residual is
                   demonstrably inside the healthy envelope (equivalence, TOST)
      Refractory   if the disease effect is established AND the residual is
                   demonstrably outside it, in the same direction as disease
      Overcorrected  ... outside it, in the opposite direction
      Treatment-induced  residual outside the envelope with NO established
                   disease effect (a new deviation created by the therapy)
      Indeterminate  everything else -- the experiment cannot tell.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ebayes import bh_fdr, fit_prior

LABELS = ["Restored", "Partial", "Refractory", "Overcorrected",
          "Treatment-induced", "Worsened", "Indeterminate"]


# ------------------------------------------------------------------ summary
@dataclass
class ArmSummary:
    """Donor-level summary of one experiment, per gene.

    means[arm]  : genes x n_donor_in_arm matrix of donor means
    sigma_b     : genes, pooled BETWEEN-DONOR sd (already shrunk)
    df_b        : scalar, degrees of freedom behind sigma_b
    paired      : True if D/T/S come from the same donors (so the treatment
                  contrast is within-donor)
    """
    means: dict
    sigma_b: np.ndarray
    df_b: float
    genes: np.ndarray
    paired: bool = True

    def n(self, arm: str) -> int:
        return self.means[arm].shape[1]

    def mean(self, arm: str) -> np.ndarray:
        return self.means[arm].mean(axis=1)

    # --- contrasts, all on the donor scale -----------------------------
    def delta(self):
        """Disease effect D - H (between donors)."""
        est = self.mean("D") - self.mean("H")
        se = self.sigma_b * np.sqrt(1.0 / self.n("D") + 1.0 / self.n("H"))
        return est, se

    def residual(self):
        """Residual r = T - H (between donors). The primary estimand."""
        est = self.mean("T") - self.mean("H")
        se = self.sigma_b * np.sqrt(1.0 / self.n("T") + 1.0 / self.n("H"))
        return est, se

    def tau(self, reference: str = "D"):
        """Treatment effect T - D (or T - S). Within donor when paired."""
        est = self.mean("T") - self.mean(reference)
        if self.paired:
            d = np.column_stack(
                [self.means["T"][:, i] - self.means[reference][:, i]
                 for i in range(min(self.n("T"), self.n(reference)))])
            nd = d.shape[1]
            se = (d.std(axis=1, ddof=1) / np.sqrt(nd) if nd > 1
                  else self.sigma_b * np.sqrt(2.0 / max(nd, 1)))
        else:
            se = self.sigma_b * np.sqrt(
                1.0 / self.n("T") + 1.0 / self.n(reference))
        return est, se


def summarise(logx: pd.DataFrame, sample_table: pd.DataFrame,
              shrink: bool = True, unit: str = "donor") -> ArmSummary:
    """Summarise an experiment at the donor or the replicate level.

    unit='donor'      replicates are averaged within donor and the error term
                      is BETWEEN-DONOR. This is the correct unit when the
                      question is whether a treated line falls inside the
                      range of healthy lines.
    unit='replicate'  every library is treated as an independent sample and
                      the error term is within-arm across libraries, ignoring
                      donor structure. This is what a default limma/DESeq2
                      analysis without a donor term does, and it is how the
                      published rescue analyses this paper re-examines were
                      produced. It is included so the comparison reflects
                      actual practice rather than a handicapped version of it.

    The between-donor sd is pooled from (a) variation among healthy donors and
    (b) donor x arm variation among the disease donors, then shrunk across
    genes with an empirical-Bayes scaled inverse chi-square prior.
    """
    assert unit in ("donor", "replicate"), unit
    st = sample_table.loc[logx.columns]

    if unit == "replicate":
        arms, ss, df = {}, np.zeros(logx.shape[0]), 0.0
        for arm, sub in st.groupby("arm"):
            m = logx[sub.index].to_numpy()
            arms[arm] = m
            if m.shape[1] > 1:
                ss += ((m - m.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
                df += m.shape[1] - 1
        assert df > 0, "no residual degrees of freedom"
        s2 = ss / df
        if shrink:
            d0, s0_2 = fit_prior(s2, df)
            if np.isfinite(d0):
                s2 = (d0 * s0_2 + df * s2) / (d0 + df)
                df = df + d0
            else:
                s2, df = np.full_like(s2, s0_2), np.inf
        return ArmSummary(means=arms, sigma_b=np.sqrt(s2), df_b=float(df),
                          genes=logx.index.to_numpy(), paired=False)

    arms = {}
    donor_means = {}
    for arm, sub in st.groupby("arm"):
        cols, dons = [], []
        for don, s2 in sub.groupby("donor"):
            cols.append(logx[s2.index].mean(axis=1).to_numpy())
            dons.append(don)
        arms[arm] = np.column_stack(cols)
        donor_means[arm] = dons

    G = logx.shape[0]
    ss, df = np.zeros(G), 0.0

    # (a) between healthy donors
    if "H" in arms and arms["H"].shape[1] > 1:
        m = arms["H"]
        ss += ((m - m.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        df += m.shape[1] - 1

    # (b) donor x arm interaction among disease donors sharing the same donors
    dis = [a for a in ("D", "T", "S") if a in arms]
    if len(dis) > 1:
        common = set(donor_means[dis[0]])
        for a in dis[1:]:
            common &= set(donor_means[a])
        common = sorted(common)
        if len(common) > 1:
            M = np.stack(
                [np.column_stack([arms[a][:, donor_means[a].index(d)]
                                  for d in common]) for a in dis], axis=0)
            # remove arm and donor main effects -> interaction residual
            resid = (M - M.mean(axis=0, keepdims=True)
                     - M.mean(axis=2, keepdims=True)
                     + M.mean(axis=(0, 2), keepdims=True))
            ss += (resid ** 2).sum(axis=(0, 2))
            df += (len(dis) - 1) * (len(common) - 1)

    assert df > 0, "no between-donor degrees of freedom available"
    s2 = ss / df

    if shrink:
        d0, s0_2 = fit_prior(s2, df)
        if np.isfinite(d0):
            s2 = (d0 * s0_2 + df * s2) / (d0 + df)
            df = df + d0
        else:
            s2 = np.full_like(s2, s0_2)
            df = np.inf

    return ArmSummary(means=arms, sigma_b=np.sqrt(s2), df_b=float(df),
                      genes=logx.index.to_numpy(),
                      paired=len(set(donor_means.get("D", [])) &
                                 set(donor_means.get("T", []))) > 1)


# ----------------------------------------------------- literature methods
def classify_significance(s: ArmSummary, alpha: float = 0.05) -> np.ndarray:
    """Venn-style: significant disease effect + non-significant residual."""
    d_est, d_se = s.delta()
    r_est, r_se = s.residual()
    df = s.df_b
    pd_ = 2 * stats.t.sf(np.abs(d_est / d_se), df)
    pr_ = 2 * stats.t.sf(np.abs(r_est / r_se), df)
    qd, qr = bh_fdr(pd_), bh_fdr(pr_)

    out = np.full(len(d_est), "Indeterminate", dtype=object)
    dis = qd < alpha
    out[dis & (qr >= alpha)] = "Restored"
    out[dis & (qr < alpha) & (np.sign(r_est) == np.sign(d_est))] = "Refractory"
    out[dis & (qr < alpha) & (np.sign(r_est) != np.sign(d_est))] = "Overcorrected"
    out[~dis & (qr < alpha)] = "Treatment-induced"
    out[~dis & (qr >= alpha)] = "Indeterminate"
    return out


def _rho_bins(rho: np.ndarray) -> np.ndarray:
    out = np.full(len(rho), "Indeterminate", dtype=object)
    out[rho >= 1.25] = "Overcorrected"
    out[(rho >= 0.75) & (rho < 1.25)] = "Restored"
    out[(rho >= 0.25) & (rho < 0.75)] = "Partial"
    out[(rho > -0.25) & (rho < 0.25)] = "Refractory"
    out[rho <= -0.25] = "Worsened"
    return out


def classify_ratio(s: ArmSummary, alpha: float = 0.05,
                   gate: bool = True) -> np.ndarray:
    """Percent-normalisation binning of the point estimate rho-hat."""
    d_est, d_se = s.delta()
    r_est, _ = s.residual()
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = 1.0 - r_est / d_est      # == -tau/delta, algebraically
    out = _rho_bins(rho)
    if gate:
        pd_ = 2 * stats.t.sf(np.abs(d_est / d_se), s.df_b)
        out[bh_fdr(pd_) >= alpha] = "Indeterminate"
    out[~np.isfinite(rho)] = "Indeterminate"
    return out


def fieller_interval(num_est, num_se, den_est, den_se, cov, df, alpha=0.05):
    """Fieller CI for num/den, the exact interval for a ratio of normals.

    Returns (lo, hi); non-finite where the interval is unbounded (which is
    exactly the regime the ratio estimand breaks down in).
    """
    tc = stats.t.ppf(1 - alpha / 2, df) if np.isfinite(df) else \
        stats.norm.ppf(1 - alpha / 2)
    a = den_est ** 2 - tc ** 2 * den_se ** 2
    b = -2.0 * (num_est * den_est - tc ** 2 * cov)
    c = num_est ** 2 - tc ** 2 * num_se ** 2
    disc = b ** 2 - 4 * a * c
    lo = np.full_like(num_est, -np.inf)
    hi = np.full_like(num_est, np.inf)
    ok = (disc > 0) & (a > 0)
    sq = np.sqrt(np.where(ok, disc, 0.0))
    lo[ok] = ((-b - sq) / (2 * a))[ok]
    hi[ok] = ((-b + sq) / (2 * a))[ok]
    return lo, hi, ok


def classify_ratio_ci(s: ArmSummary, alpha: float = 0.05) -> np.ndarray:
    """rho-hat binned, but only where its Fieller CI lies inside one bin."""
    d_est, d_se = s.delta()
    r_est, r_se = s.residual()
    # rho = 1 - r/delta, so bin r/delta = 1 - rho; covariance of r and delta
    # is Var(Hbar) = sigma_b^2 / n_H (they share the healthy arm).
    cov = s.sigma_b ** 2 / s.n("H")
    lo, hi, ok = fieller_interval(r_est, r_se, d_est, d_se, cov, s.df_b, alpha)
    rho_lo, rho_hi = 1.0 - hi, 1.0 - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = 1.0 - r_est / d_est
    out = _rho_bins(rho)
    same_bin = _rho_bins(rho_lo) == _rho_bins(rho_hi)
    out[~(ok & same_bin & np.isfinite(rho))] = "Indeterminate"
    pd_ = 2 * stats.t.sf(np.abs(d_est / d_se), s.df_b)
    out[bh_fdr(pd_) >= alpha] = "Indeterminate"
    return out


# ------------------------------------------------------- proposed method
def classify_envelope(s: ArmSummary, k: float = 1.0, alpha: float = 0.05,
                      fdr: bool = True) -> np.ndarray:
    """Equivalence-gated classification in the (delta, r) plane.

    margin m = k * sigma_b : the healthy between-donor envelope.

    Disease established  : CI for |delta| lies entirely beyond m
                           (one-sided test of |delta| > m)
    Residual inside      : CI for r lies entirely within [-m, m]  (TOST)
    Residual outside     : CI for r lies entirely beyond m in absolute value
    """
    d_est, d_se = s.delta()
    r_est, r_se = s.residual()
    df = s.df_b
    m = k * s.sigma_b

    sf = (lambda t: stats.t.sf(t, df)) if np.isfinite(df) else stats.norm.sf

    # disease gate: H0 |delta| <= m  vs  H1 |delta| > m
    p_dis = sf((np.abs(d_est) - m) / d_se)

    # equivalence (TOST): H0 |r| >= m  vs  H1 |r| < m ; p = max of two one-sided
    p_eq = np.maximum(sf((m - r_est) / r_se), sf((m + r_est) / r_se))

    # non-equivalence: H0 |r| <= m  vs  H1 |r| > m
    p_ne = sf((np.abs(r_est) - m) / r_se)

    if fdr:
        q_dis, q_eq, q_ne = bh_fdr(p_dis), bh_fdr(p_eq), bh_fdr(p_ne)
    else:
        q_dis, q_eq, q_ne = p_dis, p_eq, p_ne

    dis = q_dis < alpha
    inside = q_eq < alpha
    outside = q_ne < alpha

    out = np.full(len(d_est), "Indeterminate", dtype=object)
    out[dis & inside] = "Restored"
    same = np.sign(r_est) == np.sign(d_est)
    out[dis & outside & same] = "Refractory"
    out[dis & outside & ~same] = "Overcorrected"
    out[~dis & outside] = "Treatment-induced"
    # genes where the residual is resolved but smaller in magnitude than the
    # disease effect and still outside the envelope are partial, not refractory
    partial = dis & outside & same & (np.abs(r_est) < np.abs(d_est) - m)
    out[partial] = "Partial"
    return out


def classify_deseq2_lessabs(s: ArmSummary, lfc_threshold: float = 0.5,
                            alpha: float = 0.05, fdr: bool = True
                            ) -> np.ndarray:
    """The published equivalence test for differential expression.

    DESeq2 offers `results(dds, altHypothesis="lessAbs", lfcThreshold=theta)`,
    which tests H0: |LFC| >= theta against H1: |LFC| < theta by two one-sided
    tests, taking the larger p-value. Applied to the treated-versus-healthy
    contrast it is the closest thing in routine use to a principled
    "the treated arm is no longer different" statement, and is therefore the
    most relevant named alternative to benchmark against.

    Two things distinguish it from the estimand proposed here:
      * the margin `theta` is a fixed absolute log fold change chosen by the
        user, not a quantity derived from how much healthy donors differ from
        one another, so the same theta means different things for a tightly
        and a loosely controlled gene;
      * there is no gate on the disease effect, so a gene that was never
        perturbed in the first place passes the equivalence test trivially and
        is reported as normalised.

    Implemented directly (not via DESeq2) so the comparison runs on identical
    arm summaries and identical variance estimates; see Methods.
    """
    r_est, r_se = s.residual()
    d_est, d_se = s.delta()
    df = s.df_b
    sf = (lambda t: stats.t.sf(t, df)) if np.isfinite(df) else stats.norm.sf

    theta = float(lfc_threshold)
    p_eq = np.maximum(sf((theta - r_est) / r_se), sf((theta + r_est) / r_se))
    p_ne = sf((np.abs(r_est) - theta) / r_se)
    q_eq, q_ne = (bh_fdr(p_eq), bh_fdr(p_ne)) if fdr else (p_eq, p_ne)

    out = np.full(len(r_est), "Indeterminate", dtype=object)
    inside, outside = q_eq < alpha, q_ne < alpha
    same = np.sign(r_est) == np.sign(d_est)
    out[inside] = "Restored"
    out[outside & same] = "Refractory"
    out[outside & ~same] = "Overcorrected"
    return out


def classify_deseq2_lessabs_gated(s: ArmSummary, lfc_threshold: float = 0.5,
                                  alpha: float = 0.05) -> np.ndarray:
    """DESeq2's equivalence test with the SAME disease gate as every other
    classifier: only genes whose disease contrast is significant (BH FDR <
    alpha) are eligible to be called anything. Comparing a gated classifier
    with an ungated one inflates the ungated one's Restored count with genes
    that were never perturbed, which is not a fair comparison."""
    out = classify_deseq2_lessabs(s, lfc_threshold=lfc_threshold, alpha=alpha)
    d_est, d_se = s.delta()
    sf = (lambda t: stats.t.sf(t, s.df_b)) if np.isfinite(s.df_b) else stats.norm.sf
    gate = bh_fdr(2 * sf(np.abs(d_est / d_se))) < alpha
    out = out.copy()
    out[~gate] = "Indeterminate"
    return out


def minimum_certifiable_margin(s: ArmSummary, alpha: float = 0.05,
                               in_sigma_units: bool = True):
    """Smallest envelope half-width at which each gene COULD be certified.

    TOST declares |r| < m only when |r-hat| + t_(1-alpha,df) * SE(r-hat) < m.
    So the smallest margin this design can ever certify for a gene is

        m_min = |r-hat| + t * SE(r-hat)

    Reported in units of the healthy between-donor sd, this is a property of
    the DESIGN, not of the biology: it says how wide the "healthy range" has
    to be before the experiment is allowed to call anything normalised.
    The floor over genes (the |r-hat| = 0 case) is t * SE / sigma_b, which for
    a three-arm design is t * sqrt(1/n_T + 1/n_H).
    """
    r_est, r_se = s.residual()
    tc = (stats.t.ppf(1 - alpha, s.df_b) if np.isfinite(s.df_b)
          else stats.norm.ppf(1 - alpha))
    m_min = np.abs(r_est) + tc * r_se
    floor = tc * np.sqrt(1.0 / s.n("T") + 1.0 / s.n("H"))
    if in_sigma_units:
        m_min = m_min / s.sigma_b
    return m_min, float(floor)


METHODS = {
    "Significance (Venn)": classify_significance,
    "Ratio (percent normalisation)": classify_ratio,
    "Ratio + Fieller CI": classify_ratio_ci,
    "DESeq2 lessAbs equivalence": classify_deseq2_lessabs,
    "Envelope equivalence (proposed)": classify_envelope,
}
