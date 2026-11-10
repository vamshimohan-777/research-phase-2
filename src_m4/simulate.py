"""Three/four-arm rescue simulator with known ground truth.

Calibrated to GSE290979: mean-expression distribution, the mean-variance
trend, and the ratio of between-donor to within-donor variance all come from
`calibration.json`. Donor effects are shared across the disease arms, as in a
real iPSC experiment where the same lines are treated and untreated.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import DATA_PROC, RANDOM_SEED
from estimators import _rho_bins, summarise

CAL = json.loads((DATA_PROC / "calibration.json").read_text())["meta"]
TREND = pd.DataFrame(CAL["trend"])


@dataclass
class Design:
    n_donor_H: int = 3
    n_donor_dis: int = 2          # donors shared by D, T and S
    n_rep_H: int = 3
    n_rep_D: int = 3
    n_rep_T: int = 4
    n_rep_S: int = 4
    include_S: bool = True

    def label(self) -> str:
        return (f"H {self.n_donor_H}x{self.n_rep_H} / "
                f"dis {self.n_donor_dis}x({self.n_rep_D},{self.n_rep_T})")


@dataclass
class TruthSpec:
    """Mixture of true rescue behaviours among disease-perturbed genes."""
    frac_perturbed: float = 0.20
    # weights for: full, partial, refractory, overcorrected, worsened
    w_full: float = 0.25
    w_partial: float = 0.25
    w_refractory: float = 0.35
    w_over: float = 0.08
    w_worse: float = 0.07
    # treatment-induced deviations among NON-perturbed genes
    frac_treatment_induced: float = 0.02
    ti_effect_sd: float = 1.0
    extras: dict = field(default_factory=dict)


def _sigma_for(mean_expr: np.ndarray):
    """Interpolate the calibrated mean-variance trend."""
    x = TREND["mean_expr"].to_numpy()
    sb = np.interp(mean_expr, x, TREND["sigma_between"].to_numpy())
    sw = np.interp(mean_expr, x, TREND["sigma_within"].to_numpy())
    return sb, sw


def draw_truth(n_genes: int, spec: TruthSpec, rng):
    """Draw mean expression, sigmas, true delta and true rho per gene."""
    q = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    mq = np.array([CAL["mean_expr_quantiles"][str(v)] for v in q])
    u = rng.uniform(0.01, 0.99, n_genes)
    mean_expr = np.interp(u, q, mq)
    sigma_b, sigma_w = _sigma_for(mean_expr)

    perturbed = rng.random(n_genes) < spec.frac_perturbed
    # |delta|/sigma matched to the observed distribution, with a floor so that
    # "perturbed" genes are genuinely perturbed
    dz = np.abs(rng.standard_t(df=4, size=n_genes)) * 1.1 + 0.3
    delta = np.where(perturbed, dz * sigma_b * rng.choice([-1.0, 1.0], n_genes),
                     0.0)

    w = np.array([spec.w_full, spec.w_partial, spec.w_refractory,
                  spec.w_over, spec.w_worse], dtype=float)
    w = w / w.sum()
    kind = rng.choice(5, size=n_genes, p=w)
    rho = np.zeros(n_genes)
    rho[kind == 0] = 1.0
    rho[kind == 1] = rng.uniform(0.30, 0.70, (kind == 1).sum())
    rho[kind == 2] = 0.0
    rho[kind == 3] = rng.uniform(1.30, 1.90, (kind == 3).sum())
    rho[kind == 4] = rng.uniform(-0.90, -0.30, (kind == 4).sum())
    rho[~perturbed] = 0.0

    # residual r = T - H = delta * (1 - rho)
    r_true = delta * (1.0 - rho)

    # treatment-induced deviations in genes with no disease effect
    ti = (~perturbed) & (rng.random(n_genes) < spec.frac_treatment_induced)
    r_true = np.where(ti, rng.normal(0, spec.ti_effect_sd, n_genes) * sigma_b,
                      r_true)

    return dict(mean_expr=mean_expr, sigma_b=sigma_b, sigma_w=sigma_w,
                delta=delta, rho=rho, r_true=r_true, perturbed=perturbed,
                ti=ti, kind=kind)


def truth_labels_envelope(truth, k: float = 1.0) -> np.ndarray:
    """Ground truth under the healthy-envelope definition, using TRUE values."""
    m = k * truth["sigma_b"]
    d, r = truth["delta"], truth["r_true"]
    out = np.full(len(d), "Indeterminate", dtype=object)
    dis = np.abs(d) > m
    inside = np.abs(r) <= m
    same = np.sign(r) == np.sign(d)
    out[dis & inside] = "Restored"
    out[dis & ~inside & same] = "Refractory"
    out[dis & ~inside & ~same] = "Overcorrected"
    out[dis & ~inside & same & (np.abs(r) < np.abs(d) - m)] = "Partial"
    out[~dis & ~inside] = "Treatment-induced"
    out[~dis & inside] = "Indeterminate"
    return out


def truth_labels_rho(truth) -> np.ndarray:
    """Ground truth under the percent-normalisation definition (TRUE rho)."""
    out = _rho_bins(truth["rho"].copy())
    out[~truth["perturbed"]] = "Indeterminate"
    return out


def simulate_once(design: Design, spec: TruthSpec, n_genes: int = 20000,
                  seed: int = RANDOM_SEED):
    """Generate one experiment. Returns (logx, sample_table, truth)."""
    rng = np.random.default_rng(seed)
    truth = draw_truth(n_genes, spec, rng)
    mu_H = truth["mean_expr"]
    sb, sw = truth["sigma_b"], truth["sigma_w"]

    cols, rows = [], []

    # healthy donors: independent lines
    for i in range(design.n_donor_H):
        u = rng.normal(0, 1, n_genes) * sb
        for j in range(design.n_rep_H):
            cols.append(mu_H + u + rng.normal(0, 1, n_genes) * sw)
            rows.append(("H", f"CH{i}", j))

    # disease donors: one donor effect shared across D, T, S, plus a
    # donor x arm interaction of the same magnitude as the donor effect
    arms = [("D", design.n_rep_D), ("T", design.n_rep_T)]
    if design.include_S:
        arms.append(("S", design.n_rep_S))
    for i in range(design.n_donor_dis):
        u = rng.normal(0, 1, n_genes) * sb
        for arm, nrep in arms:
            v = rng.normal(0, 1, n_genes) * sb * 0.5   # donor x arm
            if arm == "D":
                shift = truth["delta"]
            elif arm == "T":
                shift = truth["r_true"]
            else:
                shift = truth["delta"]       # scramble behaves like disease
            for j in range(nrep):
                cols.append(mu_H + shift + u + v +
                            rng.normal(0, 1, n_genes) * sw)
                rows.append((arm, f"DS{i}", j))

    names = [f"{a}_{d}_{j}" for a, d, j in rows]
    logx = pd.DataFrame(np.column_stack(cols), columns=names,
                        index=[f"g{i}" for i in range(n_genes)])
    st = pd.DataFrame({"arm": [r[0] for r in rows],
                       "donor": [r[1] for r in rows],
                       "rep": [r[2] for r in rows]}, index=names)
    return logx, st, truth


# --------------------------------------------------------------- scoring
def score(pred: np.ndarray, truth_lab: np.ndarray, focus=("Restored",
                                                          "Refractory")):
    """Confusion-based metrics. Indeterminate predictions are abstentions."""
    pred = np.asarray(pred, dtype=object)
    truth_lab = np.asarray(truth_lab, dtype=object)
    called = pred != "Indeterminate"
    evaluable = truth_lab != "Indeterminate"
    both = called & evaluable

    out = {
        "n_genes": int(len(pred)),
        "call_rate": float(called.mean()),
        "evaluable_frac": float(evaluable.mean()),
        "accuracy_among_calls": float((pred[both] == truth_lab[both]).mean())
        if both.any() else np.nan,
    }
    for a in focus:
        for b in focus:
            if a == b:
                continue
            sel = evaluable & (truth_lab == b)
            out[f"P(call {a} | true {b})"] = (
                float((pred[sel] == a).mean()) if sel.any() else np.nan)
    for a in focus:
        sel = called & (pred == a) & evaluable
        out[f"precision {a}"] = (
            float((truth_lab[sel] == a).mean()) if sel.any() else np.nan)
        sel2 = evaluable & (truth_lab == a)
        out[f"recall {a}"] = (
            float((pred[sel2] == a).mean()) if sel2.any() else np.nan)
    return out
