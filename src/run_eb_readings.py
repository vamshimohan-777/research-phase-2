"""Empirical-Bayes readings of the real controls and the treatment experiments.

The same reading as in run_eb_validation.py (ebrescue.py with t noise),
applied to every experiment with a real treated group: the 40 controls of
known status (run_real_controls.py) and the treatment experiments
(ndd_datasets.STUDIES). For each: the estimated share of genes whose treated
group behaves like healthy tissue (pi, and pi with extra treated-group
variance profiled out), and the empirical-Bayes refractory list at an
expected false discovery proportion of 10%. Intervals are added in
analyse_v3.py from the validation errors of experiments with the same band
between floor and ceiling, as for the calibrated position, so that the two
readings can be compared like for like.

    python run_eb_readings.py  ->  results/tables/eb_readings.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import TABDIR

C_EFF = 0.5


def read(lx, st):
    from deconv import npmle
    from ebayes import fit_prior
    from ebrescue import (components, fdp_list, fit_graded, fit_pi,
                          fit_pi_tau, information, posterior,
                          posterior_graded)
    X = lx.to_numpy(float)
    A = {a: X[:, (st["arm"] == a).to_numpy()] for a in ("H", "D", "T")}
    nH, nD, nT = (A[a].shape[1] for a in ("H", "D", "T"))
    df = nH + nD - 2
    s2 = (((A["H"] - A["H"].mean(1, keepdims=True)) ** 2).sum(1) +
          ((A["D"] - A["D"].mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    else:
        s2, dft = np.full_like(s2, s02), 1e6
    sig = np.sqrt(s2)
    h, d, t = (A[a].mean(1) for a in ("H", "D", "T"))
    x, y = (d - h) / sig, (t - h) / sig
    dfe = dft if dft < 1e5 else None
    grid, w = npmle(x, 1 / nH + 1 / nD, n_grid=121, df=dfe)
    comp = components(x, y, grid, w, nH, nD, nT, C_EFF, df=dfe)
    pi = fit_pi(comp["L_c"], comp["L_n"])
    post = posterior(comp, pi)
    lst = fdp_list(post["p_refractory"], 0.10)
    pk, tau2, ck = fit_pi_tau(x, y, grid, w, nH, nD, nT, C_EFF, df=dfe)
    lk = fdp_list(posterior(ck, pk)["p_refractory"], 0.10)
    # the graded reading: a distribution of rescue fractions, extra
    # treated-group variance profiled, and a refractory list from it
    fg = fit_graded(x, y, grid, w, nH, nD, nT, df=dfe, c_eff=C_EFF)
    lg = fdp_list(posterior_graded(fg)["p_refractory"], 0.10)
    return dict(n_H=nH, n_D=nD, n_T=nT, pi_eb=pi,
                info_eb=information(comp["L_c"], comp["L_n"], pi),
                eb_list_n=int(lst.sum()), pi_ebk=pk, tau_ebk=tau2 * nT,
                ebk_list_n=int(lk.sum()), rho_bar=fg["rho_bar"],
                share_half=fg["share_half"], tau_g=fg["tau"],
                g_list_n=int(lg.sum()))


if __name__ == "__main__":
    from ndd_datasets import STUDIES, build, build_frame
    from run_real_controls import CONTROLS
    pd.set_option("display.width", 220)
    rows = []
    for spec in CONTROLS:
        key, series, kind, source, loader, normalised = spec[:6]
        try:
            df, arm = loader()
            lx, st = build_frame(df, arm, normalised, name=key)
            r = read(lx, st)
        except Exception as e:                            # noqa: BLE001
            print(f"{key}: FAILED {e!r}", flush=True)
            continue
        rows.append(dict(key=key, series=series, kind=kind, source=source,
                         **r))
        print(f"  {key:<22} {kind:<9} pi {r['pi_eb']:.2f} "
              f"(tau-profiled {r['pi_ebk']:.2f}) list {r['eb_list_n']}; "
              f"graded {r['rho_bar']:.2f} tau {r['tau_g']:g}",
              flush=True)
    for study in STUDIES:
        try:
            lx, st = build(study)
            if "T" not in set(st["arm"]):
                continue
            r = read(lx, st)
        except Exception as e:                            # noqa: BLE001
            print(f"{study.key}: FAILED {e!r}", flush=True)
            continue
        rows.append(dict(key=study.key, series=study.accession,
                         kind="treatment", source=study.group, **r))
        print(f"  {study.key:<22} treatment pi {r['pi_eb']:.2f} "
              f"(tau-profiled {r['pi_ebk']:.2f}) list {r['eb_list_n']}; "
              f"graded {r['rho_bar']:.2f} tau {r['tau_g']:g}",
              flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABDIR / "eb_readings.csv", index=False)
    print(f"written -> {TABDIR / 'eb_readings.csv'}")
