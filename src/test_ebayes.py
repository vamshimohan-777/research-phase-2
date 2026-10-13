"""Validation of the ebayes module against independent references."""
from __future__ import annotations

import numpy as np
from scipy import special, stats

from ebayes import _trigamma_inverse, bh_fdr, contrast, ebayes, fit_lm, fit_prior

RNG = np.random.default_rng(7)
FAILED = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        FAILED.append(name)
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))


# 1. trigamma inverse
x = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0])
y = _trigamma_inverse(x)
back = special.polygamma(1, y)
check("trigamma_inverse inverts polygamma(1,.)",
      np.allclose(back, x, rtol=1e-8),
      f"max rel err {np.max(np.abs(back - x) / x):.2e}")

# 2. unmoderated contrast == scipy equal-variance two-sample t-test
n1 = n2 = 6
G = 300
Y = np.concatenate(
    [RNG.normal(0.0, 1.0, (G, n1)), RNG.normal(0.7, 1.0, (G, n2))], axis=1)
X = np.zeros((n1 + n2, 2))
X[:n1, 0] = 1.0
X[n1:, 1] = 1.0
fit = fit_lm(Y, X)
res = contrast(fit, np.array([-1.0, 1.0]), moderated=False)
sp_t, sp_p = stats.ttest_ind(Y[:, n1:], Y[:, :n1], axis=1, equal_var=True)
check("unmoderated t matches scipy ttest_ind",
      np.allclose(res["t"], sp_t, rtol=1e-9) and
      np.allclose(res["p"], sp_p, rtol=1e-9),
      f"max |dt| {np.max(np.abs(res['t'] - sp_t)):.2e}")

# 3. prior recovery: simulate s2 ~ s0_2 * d0/chi2_d0 scaled chi-square
d0_true, s0_2_true, df_r = 8.0, 0.45, 10.0
Gp = 40000
sigma2_g = s0_2_true * d0_true / RNG.chisquare(d0_true, Gp)
s2_obs = sigma2_g * RNG.chisquare(df_r, Gp) / df_r
d0_hat, s0_2_hat = fit_prior(s2_obs, df_r)
check("fit_prior recovers d0", abs(d0_hat - d0_true) / d0_true < 0.10,
      f"d0 true {d0_true} est {d0_hat:.3f}")
check("fit_prior recovers s0_2", abs(s0_2_hat - s0_2_true) / s0_2_true < 0.10,
      f"s0_2 true {s0_2_true} est {s0_2_hat:.4f}")

# 4. moderation shrinks variance toward the prior and never increases spread
fit2 = ebayes(fit_lm(Y, X))
check("moderated variance spread < raw variance spread",
      np.std(np.log(fit2.s2_post)) < np.std(np.log(fit2.s2)),
      f"sd log s2 {np.std(np.log(fit2.s2)):.3f} -> "
      f"{np.std(np.log(fit2.s2_post)):.3f}")
check("moderated df exceeds residual df",
      fit2.df_total > fit2.df_resid,
      f"{fit2.df_resid} -> {fit2.df_total:.2f}")

# 5. null calibration: with no real effect, moderated p should be ~uniform
Y0 = RNG.normal(0, 1, (20000, n1 + n2))
f0 = ebayes(fit_lm(Y0, X))
p0 = contrast(f0, np.array([-1.0, 1.0]))["p"]
ks = stats.kstest(p0, "uniform")
check("moderated p-values uniform under the null",
      ks.pvalue > 0.01, f"KS p = {ks.pvalue:.3f}, "
      f"frac p<0.05 = {(p0 < 0.05).mean():.4f}")

# 6. BH matches statsmodels
try:
    from statsmodels.stats.multitest import multipletests
    pr = RNG.uniform(0, 1, 5000) ** 2
    mine = bh_fdr(pr)
    theirs = multipletests(pr, method="fdr_bh")[1]
    check("bh_fdr matches statsmodels fdr_bh",
          np.allclose(mine, theirs, rtol=1e-10),
          f"max diff {np.max(np.abs(mine - theirs)):.2e}")
except ImportError:
    print("[SKIP] statsmodels unavailable")

# 7. rank deficiency is caught
try:
    Xb = np.column_stack([np.ones(12), np.ones(12)])
    fit_lm(Y[:, :12], Xb)
    check("rank-deficient design rejected", False, "no assertion raised")
except AssertionError:
    check("rank-deficient design rejected", True)

print()
print("ALL TESTS PASSED" if not FAILED else f"FAILURES: {FAILED}")
raise SystemExit(1 if FAILED else 0)
