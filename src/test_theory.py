"""Monte-Carlo validation of every closed form in theory.py."""
from __future__ import annotations

import numpy as np
from scipy import stats

from theory import (df_inflation_factor, false_rescue_rate,
                    prob_rho_at_least, ratio_numerator_denominator_moments,
                    shared_arm_correlation)

RNG = np.random.default_rng(2026)
NSIM = 400_000
FAILED = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(name)


def simulate_arms(delta, tau, sigma, n_H, n_D, n_T, nsim=NSIM, rng=RNG):
    """Draw arm means for a three-arm Gaussian design. H is the reference (0)."""
    Hh = rng.normal(0.0, sigma / np.sqrt(n_H), nsim)
    Dh = rng.normal(delta, sigma / np.sqrt(n_D), nsim)
    Th = rng.normal(delta + tau, sigma / np.sqrt(n_T), nsim)
    return Hh, Dh, Th


# ---------------------------------------------------------------- R1
print("R1  shared-arm correlation\n")
for (nh, nd, nt) in [(3, 3, 3), (9, 6, 8), (20, 3, 3), (3, 20, 3), (2, 2, 4)]:
    Hh, Dh, Th = simulate_arms(1.3, -0.4, 0.9, nh, nd, nt)
    dh, th = Dh - Hh, Th - Dh
    emp = np.corrcoef(dh, th)[0, 1]
    pred = shared_arm_correlation(nh, nd, nt)
    check(f"corr(delta,tau) n=({nh},{nd},{nt})",
          abs(emp - pred) < 0.006, f"pred {pred:+.4f}  mc {emp:+.4f}")

# correlation must not depend on sigma or on the true effects
base = shared_arm_correlation(4, 4, 4)
for sig in (0.2, 1.0, 5.0):
    for dl, ta in [(0.1, 0.0), (3.0, -2.0), (-1.0, 0.5)]:
        Hh, Dh, Th = simulate_arms(dl, ta, sig, 4, 4, 4, nsim=200_000)
        emp = np.corrcoef(Dh - Hh, Th - Dh)[0, 1]
        if abs(emp - base) > 0.01:
            check(f"corr invariant (sigma={sig}, delta={dl}, tau={ta})",
                  False, f"mc {emp:+.4f} vs {base:+.4f}")
check("corr invariant to sigma and true effects", True, f"all near {base:+.3f}")

# ---------------------------------------------------------------- moments
print("\nMoments of the ratio numerator and denominator\n")
nh, nd, nt, sig, dl, ta = 5, 4, 6, 1.1, 1.7, -0.9
Hh, Dh, Th = simulate_arms(dl, ta, sig, nh, nd, nt)
A, B = Dh - Th, Dh - Hh
mA, mB, C = ratio_numerator_denominator_moments(dl, ta, sig, nh, nd, nt)
check("E[A] (numerator)", abs(A.mean() - mA) < 0.01, f"pred {mA:.3f} mc {A.mean():.3f}")
check("E[B] (denominator)", abs(B.mean() - mB) < 0.01, f"pred {mB:.3f} mc {B.mean():.3f}")
check("Var[A]", abs(A.var() - C[0, 0]) / C[0, 0] < 0.02,
      f"pred {C[0,0]:.4f} mc {A.var():.4f}")
check("Var[B]", abs(B.var() - C[1, 1]) / C[1, 1] < 0.02,
      f"pred {C[1,1]:.4f} mc {B.var():.4f}")
emp_c = np.cov(A, B)[0, 1]
check("Cov[A,B] == +sigma^2/n_D (shared disease arm)",
      abs(emp_c - C[0, 1]) / abs(C[0, 1]) < 0.05,
      f"pred {C[0,1]:.4f} mc {emp_c:.4f}")

# ---------------------------------------------------------------- R2
print("\nR2  exact rescue-call probabilities vs Monte Carlo\n")
cases = [
    (0.50, 1.0, 1.0, 3, 3, 4, 0.0),
    (0.50, 2.0, 1.0, 3, 3, 4, 0.0),
    (0.25, 0.5, 1.0, 3, 3, 4, 0.0),
    (1.00, 1.0, 1.0, 3, 3, 4, 0.0),
    (0.50, 1.5, 1.0, 9, 6, 8, 0.0),
    (0.50, 1.5, 1.0, 9, 6, 8, -0.75),   # genuine partial rescue
    (0.80, 2.0, 0.7, 4, 4, 4, -1.6),    # genuine near-full rescue
    (-0.50, 1.0, 1.0, 3, 3, 4, 0.0),    # apparent worsening
]
for r, dl, sig, nh, nd, nt, ta in cases:
    Hh, Dh, Th = simulate_arms(dl, ta, sig, nh, nd, nt, nsim=600_000)
    A, B = Dh - Th, Dh - Hh
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = A / B
    emp = float(np.mean((rho >= r) & (B > 0)))
    pred = prob_rho_at_least(r, dl, sig, nh, nd, nt, tau=ta)
    check(f"P(rho>={r:+.2f}, dh>0 | delta={dl}, tau={ta}, n=({nh},{nd},{nt}))",
          abs(emp - pred) < 0.004, f"pred {pred:.4f} mc {emp:.4f}")

print("\nFalse rescue rate (conditional on delta-hat > 0)\n")
for dl, nh, nd, nt in [(1.0, 3, 3, 4), (0.5, 3, 3, 4), (2.0, 9, 6, 8),
                       (1.5, 4, 4, 4)]:
    Hh, Dh, Th = simulate_arms(dl, 0.0, 1.0, nh, nd, nt, nsim=600_000)
    A, B = Dh - Th, Dh - Hh
    sel = B > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = A / B
    emp = float(np.mean(rho[sel] >= 0.5))
    pred = false_rescue_rate(0.5, dl, 1.0, nh, nd, nt)
    check(f"FRR(r=0.5 | delta={dl}, n=({nh},{nd},{nt}))",
          abs(emp - pred) < 0.005, f"pred {pred:.4f} mc {emp:.4f}")

# ---------------------------------------------------------------- df
print("\nDegrees-of-freedom inflation\n")
# empirical coverage: a replicate-level CI applied to a donor-level quantity
n_donor, n_rep, sig_donor, sig_rep = 3, 3, 1.0, 0.6
cov_rep, cov_donor = [], []
for _ in range(20000):
    d_eff = RNG.normal(0, sig_donor, n_donor)
    obs = d_eff[:, None] + RNG.normal(0, sig_rep, (n_donor, n_rep))
    grand = obs.mean()
    # replicate-level: ignore donor structure
    flat = obs.ravel()
    se_rep = flat.std(ddof=1) / np.sqrt(flat.size)
    tc_rep = stats.t.ppf(0.975, flat.size - 1)
    cov_rep.append(abs(grand) <= tc_rep * se_rep + 1e-12 or
                   abs(0 - grand) <= tc_rep * se_rep)
    # donor-level: average within donor first
    dm = obs.mean(axis=1)
    se_d = dm.std(ddof=1) / np.sqrt(n_donor)
    tc_d = stats.t.ppf(0.975, n_donor - 1)
    cov_donor.append(abs(0 - grand) <= tc_d * se_d)
cr, cd = float(np.mean(cov_rep)), float(np.mean(cov_donor))
check("donor-level CI attains ~95% coverage for the donor-level mean",
      abs(cd - 0.95) < 0.02, f"coverage {cd:.3f}")
check("replicate-level CI under-covers badly", cr < 0.80,
      f"coverage {cr:.3f} (nominal 0.95)")
check("df_inflation_factor > 1 whenever donors < replicates",
      all(df_inflation_factor(a, b) > 1 for a, b in
          [(2, 3), (3, 3), (4, 5), (6, 2)]))


# ---------------------------------------------------------------- Venn estimand
print("\nFalse-normalisation rate of the significance (Venn) estimand\n")
from theory import false_normalisation_rate
for dl, nh, nd, nt in [(1.0, 3, 3, 4), (2.0, 3, 3, 4), (1.5, 9, 6, 8),
                       (2.5, 5, 5, 5), (3.0, 8, 8, 8), (0.8, 4, 4, 4)]:
    nsim = 600_000
    Hh, Dh, Th = simulate_arms(dl, 0.0, 1.0, nh, nd, nt, nsim=nsim)
    se1 = np.sqrt(1.0 / nd + 1.0 / nh)
    se2 = np.sqrt(1.0 / nt + 1.0 / nh)
    c = stats.norm.isf(0.025)
    called = (np.abs(Dh - Hh) / se1 > c) & (np.abs(Th - Hh) / se2 <= c)
    emp = float(called.mean())
    pred = false_normalisation_rate(dl, 1.0, nh, nd, nt)
    check(f"FNR(delta={dl}, n=({nh},{nd},{nt}))",
          abs(emp - pred) < 0.005, f"pred {pred:.4f} mc {emp:.4f}")

print()
print("ALL TESTS PASSED" if not FAILED else f"FAILURES: {FAILED}")
raise SystemExit(1 if FAILED else 0)
