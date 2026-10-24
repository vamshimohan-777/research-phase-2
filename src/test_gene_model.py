"""Checks of the gene-level model on synthetic likelihoods.

Rows have Gaussian log-likelihoods in rho around rho_true + noise, with
precision varying by gene; rho_true depends on feature 0 only. The fitted
model must recover that dependence out of fold, a feature-permuted refit
must gain much less, and SHAP must rank feature 0 first.

    python test_gene_model.py
"""
from __future__ import annotations

import numpy as np

import gene_model as gm
from rescue_lik import RHO


def synthetic(n_exp=24, n_gene=3000, beta=0.3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_exp * n_gene, 6))
    exp = np.repeat(np.arange(n_exp), n_gene)
    series = exp // 2                       # two experiments per series
    rho0_e = rng.uniform(0.2, 0.8, n_exp)[exp]
    rho_true = rho0_e + beta * np.tanh(X[:, 0])
    prec = rng.gamma(0.6, 2.0, len(exp))    # many genes carry little information
    obs = rho_true + rng.normal(size=len(exp)) / np.sqrt(prec)
    logL = -0.5 * prec[:, None] * (RHO[None, :] - obs[:, None]) ** 2
    affected = prec > 1.0
    names = [f"f{j}" for j in range(6)]
    rows = gm.Rows(logL, rho0_e, X, series, exp, affected, names,
                   {"g0": [0], "g1": [1, 2], "g2": [3, 4, 5]})
    return rows, rho_true


def main():
    rows, rho_true = synthetic()
    # derivatives of the interpolation against the analytic Gaussian
    r = np.full(len(rows.rho0), 0.37)
    _, d1, d2 = gm.interp(rows.logL[:50], r[:50])
    prec = -np.diff(rows.logL[:50], 2, axis=1)[:, 0] / gm.STEP ** 2
    # tables are stored in float32 (as rescue_lik writes them)
    assert np.allclose(d2, -prec, rtol=1e-3, atol=1e-3), "second derivative"
    p = dict(num_leaves=7, min_data_in_leaf=200)
    cv = gm.cross_validate(rows, 4, seed=1, params=p, return_models=True)
    rng = np.random.default_rng(2)
    perm = gm.permute_within(rows, [0, 1, 2, 3, 4, 5], rng)
    cvp = gm.cross_validate(perm, 4, seed=1, params=p)
    m = rows.affected
    r_fit = np.corrcoef(cv["rho_hat"][m] - rows.rho0[m],
                        rho_true[m] - rows.rho0[m])[0, 1]
    print(f"held-out gain {cv['gain']:.1f}; permuted {cvp['gain']:.1f}; "
          f"correlation of fitted and true deviations {r_fit:.3f}")
    assert cv["gain"] > 0 and cv["gain"] > 5 * max(cvp["gain"], 1.0)
    assert r_fit > 0.8
    idx, sv = gm.shap_values(cv["models"], rows, background_n=300)
    imp = np.abs(sv).mean(0)
    print("mean |SHAP| by feature:", np.round(imp, 4))
    assert int(np.argmax(imp)) == 0
    print("gene_model: all checks passed")


if __name__ == "__main__":
    main()
