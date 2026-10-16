"""The public interface: plan an experiment, or read a reported share."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .calls import RULES, calls, rates, simulate_rates
from .deconv import npmle, predicted_error_rates
from .ebayes import fit_prior
from .ebrescue import fdp_list, fit_graded, posterior_graded
from .theory import bayes_auc, resolvable_fraction

GATES = ("p05", "fdr05")

# The abstention rules and the interval table of the graded reading, fixed
# on the paper's labelled experiments (written by make_tool.py from
# results/tables/selective_meta.csv and selective_validation.csv).
POWER_BAND = 0.25
TAU_STAR = 5.0
INTERVALS = [
    (0.25, 0.3, -0.75, 0.75),
    (0.3, 0.35, -0.75, 0.75),
    (0.35, 0.4, -0.75, 0.75),
    (0.4, 0.45, -0.75, 0.6777),
    (0.45, 0.5, -0.5373, 0.6781),
    (0.5, 0.55, -0.5272, 0.4517),
    (0.55, 0.6, -0.519, 0.4049),
    (0.6, 0.65, -0.4875, 0.4052),
    (0.65, 0.7, -0.491, 0.3903),
    (0.7, 0.75, -0.491, 0.2794),
    (0.75, 0.8, -0.4999, 0.198),
    (0.8, 1.01, -0.4066, 0.1286)]


def _moderated(H, D):
    """Pooled residual variance, moderated across genes, with its degrees of
    freedom and the prior degrees of freedom."""
    H, D = np.asarray(H, float), np.asarray(D, float)
    df = H.shape[1] + D.shape[1] - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0, d0
    return np.full_like(s2, s02), 1e6, np.inf


def _effects(H, D):
    """Deconvolved distribution of true standardised disease effects."""
    s2, _, d0 = _moderated(H, D)
    x = (np.asarray(D, float).mean(1) - np.asarray(H, float).mean(1)) \
        / np.sqrt(s2)
    nH, nD = np.shape(H)[1], np.shape(D)[1]
    grid, w = npmle(x, 1 / nH + 1 / nD)
    return grid, w, (0.0 if not np.isfinite(d0) else d0)


@dataclass
class Design:
    """What a design can do, before any treated group exists."""
    n_healthy: int
    n_disease: int
    n_treated: int
    floor: dict = field(default_factory=dict)
    ceiling: dict = field(default_factory=dict)
    auc_p05: float = float("nan")
    auc_fdr: float = float("nan")
    auc_all: float = float("nan")
    frac_fdr: float = float("nan")
    gate: str = "p05"

    @property
    def band(self):
        """Mean distance between floor and ceiling over the four criteria."""
        return float(np.mean([self.ceiling[r] - self.floor[r]
                              for r in RULES]))

    @property
    def informative(self):
        """Whether a reported share can be placed at all. Validation showed
        the error standard deviation exceeds 0.6 below a band of 0.25."""
        return self.band >= 0.25

    def __str__(self):
        g = self.gate
        lines = [f"design: {self.n_healthy} healthy, {self.n_disease} "
                 f"untreated, {self.n_treated} treated; disease genes at "
                 f"{'FDR < 0.05' if g == 'fdr05' else 'p < 0.05'}",
                 f"  separation (AUC) among disease genes: {self.auc_p05:.2f}"
                 f"   over all genes: {self.auc_all:.2f}",
                 f"  genes passing FDR < 0.05: {100 * self.frac_fdr:.1f}%",
                 "  criterion                               floor  ceiling"]
        for r in RULES:
            lines.append(f"  {LABEL[r]:<38}  {self.floor[r]:5.2f}   "
                         f"{self.ceiling[r]:5.2f}")
        lines.append(f"  band {self.band:.2f}"
                     + ("" if self.informative else
                        "  -- too narrow to read a share against"))
        return "\n".join(lines)


LABEL = {"direction": "moved toward healthy (any amount)",
         "ratio": "half or more of the effect recovered",
         "venn": "no longer significantly different",
         "reversal": "significantly reversed"}


def plan(healthy, disease, n_treated=None, gate="p05", n_genes=60000, seed=7):
    """Floors, ceilings and resolution for an experiment with these healthy
    and disease groups and `n_treated` treated units.

    healthy, disease : arrays of log2 expression, genes x samples, already
                       filtered and normalised.
    """
    H = np.asarray(healthy, float)
    D = np.asarray(disease, float)
    nH, nD = H.shape[1], D.shape[1]
    nT = int(n_treated or nD)
    grid, w, d0 = _effects(H, D)
    pred = simulate_rates(grid, w, nH, nD, nT, d0, n_genes=n_genes, seed=seed)
    err = predicted_error_rates(grid, w, nH, nD, nT, seed=seed, d0=d0)
    return Design(nH, nD, nT, gate=gate,
                  floor={r: pred[f"{gate}_{r}_n"] for r in RULES},
                  ceiling={r: pred[f"{gate}_{r}_c"] for r in RULES},
                  auc_p05=err["auc_ratio_p05"], auc_fdr=err["auc_ratio_gated"],
                  auc_all=err["auc_ratio"], frac_fdr=err["frac_gated"])


@dataclass
class Reading:
    """A reported share placed between its floor and ceiling."""
    design: Design
    observed: dict
    position: float
    informative: bool

    def __str__(self):
        out = [str(self.design), "  reported share and position:"]
        for r in RULES:
            o = self.observed.get(r, float("nan"))
            if np.isfinite(o):
                f, c = self.design.floor[r], self.design.ceiling[r]
                p = (o - f) / (c - f) if (c - f) > 0.05 else float("nan")
                out.append(f"  {LABEL[r]:<38}  {o:5.2f}   position "
                           + (f"{p:5.2f}" if np.isfinite(p) else "   --"))
        if self.informative:
            out.append(f"  mean position {self.position:.2f} "
                       "(0 = no rescue, 1 = complete rescue)")
        else:
            out.append("  the band is too narrow: this experiment cannot "
                       "distinguish an effective treatment from none")
        return "\n".join(out)


def read_experiment(healthy, disease, treated, gate="p05", **kw):
    """Read a real experiment: its observed shares, floors, ceilings and
    calibrated position. Arrays are genes x samples, on a log2 scale."""
    H, D, T = (np.asarray(a, float) for a in (healthy, disease, treated))
    design = plan(H, D, T.shape[1], gate=gate, **kw)
    s2, dft, _ = _moderated(H, D)
    g, r = calls(H.mean(1), D.mean(1), T.mean(1), s2, dft,
                 H.shape[1], D.shape[1], T.shape[1])
    obs = {k: v for k, v in rates(g, r).items()}
    observed = {rule: obs.get(f"{gate}_{rule}", float("nan"))
                for rule in RULES}
    pos = []
    for rule in RULES:
        f, c = design.floor[rule], design.ceiling[rule]
        o = observed[rule]
        if np.isfinite(o) and (c - f) > 0.05:
            pos.append((o - f) / (c - f))
    return Reading(design, observed,
                   float(np.mean(pos)) if pos else float("nan"),
                   design.informative)


def bayes_limit(delta, n):
    """The highest AUC any rule can reach in telling a rescued from an
    unrescued gene of true standardised effect delta at n units per group:
    Phi(|delta| sqrt(n / 3))."""
    return bayes_auc(delta, n)


def resolvable(healthy, disease, n, auc=0.80):
    """Share of genes whose effect, under the distribution deconvolved from
    these healthy and disease groups, lets the Bayes limit reach `auc` at n
    units per group."""
    grid, w, _ = _effects(healthy, disease)
    return resolvable_fraction(grid, w, n, auc)


def _interval(estimate, band):
    """95% interval of the mean rescue fraction from the errors of answered
    labelled experiments of similar band."""
    for lo_b, hi_b, q_lo, q_hi in INTERVALS:
        if lo_b <= band < hi_b:
            return estimate - q_hi, estimate - q_lo
    return float("nan"), float("nan")


@dataclass
class GradedReading:
    """The graded latent-variable model's reading of an experiment."""
    design: Design
    mean_rescue: float
    share_half: float
    extra_variance: float
    interval: tuple
    power_ok: bool
    fit_ok: bool
    gene_rescue: np.ndarray = field(repr=False, default=None)
    gene_lower: np.ndarray = field(repr=False, default=None)
    gene_upper: np.ndarray = field(repr=False, default=None)
    refractory: np.ndarray = field(repr=False, default=None)

    @property
    def answered(self):
        return bool(self.power_ok and self.fit_ok)

    def __str__(self):
        out = [str(self.design)]
        if not self.power_ok:
            out.append("  abstained (power rule): the band is below "
                       f"{POWER_BAND}; this design cannot tell no rescue "
                       "from complete rescue")
        elif not self.fit_ok:
            out.append("  abstained (fit rule): the treated group's extra "
                       f"variance is {self.extra_variance:g} times that of its "
                       f"mean (threshold {TAU_STAR:g}); it fits neither "
                       "reference group, as a separate clone or batch would")
        else:
            lo, hi = self.interval
            out.append(f"  mean rescue fraction {self.mean_rescue:.2f} "
                       f"(95% interval {lo:.2f} to {hi:.2f}; 0 = none, "
                       "1 = complete)")
            out.append(f"  genes recovering at least half: "
                       f"{self.share_half:.2f}; refractory list "
                       f"(expected false discovery 10%): "
                       f"{int(np.sum(self.refractory))} genes")
        return "\n".join(out)


def read_graded(healthy, disease, treated, **kw):
    """Read an experiment with the graded latent-variable model: the mean
    rescue fraction with its validated interval, each gene's posterior rescue
    fraction and a refractory list, or an abstention. Arrays are genes x
    samples on a log2 scale."""
    H, D, T = (np.asarray(a, float) for a in (healthy, disease, treated))
    nH, nD, nT = H.shape[1], D.shape[1], T.shape[1]
    design = plan(H, D, nT, **kw)
    s2, dft, _ = _moderated(H, D)
    sig = np.sqrt(s2)
    x = (D.mean(1) - H.mean(1)) / sig
    y = (T.mean(1) - H.mean(1)) / sig
    dfe = dft if dft < 1e5 else None
    grid, w = npmle(x, 1 / nH + 1 / nD, n_grid=121, df=dfe)
    fg = fit_graded(x, y, grid, w, nH, nD, nT, df=dfe, c_eff=0.5)
    po = posterior_graded(fg)
    n = len(x)
    full = {k: np.full(n, np.nan) for k in ("m", "lo", "hi")}
    full["m"][fg["ok"]] = po["rho_mean"]
    full["lo"][fg["ok"]] = po["rho_lo"]
    full["hi"][fg["ok"]] = po["rho_hi"]
    refr = np.zeros(n, bool)
    refr[fg["ok"]] = fdp_list(po["p_refractory"], 0.10)
    return GradedReading(design, fg["rho_bar"], fg["share_half"], fg["tau"],
                         _interval(fg["rho_bar"], design.band),
                         design.band >= POWER_BAND, fg["tau"] <= TAU_STAR,
                         full["m"], full["lo"], full["hi"], refr)


def required_n(healthy, disease, target=0.8, gate="p05", among="p05",
               candidates=(3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40),
               seed=7):
    """Smallest group size, among `candidates`, whose predicted separation
    among the selected genes reaches `target`. Returns (n, auc) or
    (None, best auc) if no candidate reaches it."""
    H, D = np.asarray(healthy, float), np.asarray(disease, float)
    grid, w, d0 = _effects(H, D)
    key = {"p05": "auc_ratio_p05", "fdr05": "auc_ratio_gated",
           "all": "auc_ratio"}[among]
    best = (None, 0.0)
    for n in candidates:
        a = predicted_error_rates(grid, w, n, n, n, seed=seed, d0=d0)[key]
        if np.isfinite(a) and a > best[1]:
            best = (n, float(a))
        if np.isfinite(a) and a >= target:
            return n, float(a)
    return None, best[1]
