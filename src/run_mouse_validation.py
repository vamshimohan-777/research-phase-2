"""Labelled experiments from the mouse corpus (analysis plan v10, section 2.5;
amendment 1, N8; design: deviation 15).

For each mouse contrast (ndd_mouse_corpus.py):
- exchangeability, by the version-9 rule: each group split into random
  halves 20 times; the dataset is structured when more than 5% of the 40
  comparisons give 10 or more genes at FDR < 0.05;
- 4 splits into reference and held-out halves, each giving six treated
  arms on the log scale, as in version 9:
    mosaic   H2 for a share pi in {0, 0.5, 1} of genes, D2 for the rest
    graded   rho H2 + (1 - rho) D2 plus the noise of a group mean,
             rho in {0.25, 0.5, 0.75};
- each experiment read as a real one (run_thinned_validation.read): the
  graded model, the two-state model, the calibrated position and the band
  (the band computed once per split);
- the resolvable fractions at 3, 6 and 12 animals per group (exploratory).

    python run_mouse_validation.py [workers]
        -> results/tables/v10_mouse_validation_raw.csv
           results/tables/v10_mouse_resolvable.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys                                                    # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
from scipy import stats                                       # noqa: E402

from config import DATA_PROC, TABDIR                          # noqa: E402

CORPUS = DATA_PROC / "mouse_corpus"
N_SPLITS = 4
PIS = (0.0, 0.5, 1.0)
RHOS = (0.25, 0.5, 0.75)
N_EXCH = 20


def structured(X, arm, rng):
    """Version-9 exchangeability check on one dataset."""
    from ebayes import bh_fdr, fit_prior
    hits = []
    for a in ("H", "D"):
        idx = np.where(arm == a)[0]
        h = len(idx) // 2
        if h < 2:
            continue
        for _ in range(N_EXCH):
            p = rng.permutation(idx)
            A, B = X[:, p[:h]], X[:, p[h:2 * h]]
            df = 2 * (h - 1)
            s2 = (A.var(1, ddof=1) + B.var(1, ddof=1)) / 2
            d0, s02 = fit_prior(s2, df)
            s2m = ((d0 * s02 + df * s2) / (d0 + df) if np.isfinite(d0)
                   else np.full_like(s2, s02))
            dft = df + d0 if np.isfinite(d0) else 1e6
            t = (A.mean(1) - B.mean(1)) / np.sqrt(s2m * 2 / h)
            pv = 2 * stats.t.sf(np.abs(t), dft)
            hits.append(int((bh_fdr(pv) < 0.05).sum()))
    hits = np.array(hits)
    return bool((hits >= 10).mean() > 0.05) if len(hits) else False, \
        float((hits >= 10).mean()) if len(hits) else np.nan


def one(path):
    from deconv import npmle
    from ebayes import fit_prior
    from run_corpus import prepare, seed_of
    from run_thinned_validation import band_of, read, standardised
    from run_units import resolvability, two_group
    from sham2 import split_units
    key = path.stem
    lx, st, nH, nD = prepare(path)
    X = lx.to_numpy(float)
    arm = st["arm"].to_numpy()
    rng = np.random.default_rng(seed_of(key.split("_")[0]) +
                                sum(map(ord, key)) + 91)
    is_str, share = structured(X, arm, rng)
    rows = []
    for k in range(N_SPLITS):
        sp = split_units(st, rng)
        if sp is None:
            break
        H1, H2, D1, D2 = sp
        m = len(H1)
        h1, d1 = lx[H1].to_numpy(float), lx[D1].to_numpy(float)
        th, td = lx[H2].to_numpy(float).mean(1), lx[D2].to_numpy(float).mean(1)
        df = 2 * (m - 1)
        s2 = (((h1 - h1.mean(1, keepdims=True)) ** 2).sum(1) +
              ((d1 - d1.mean(1, keepdims=True)) ** 2).sum(1)) / df
        d0, s02 = fit_prior(s2, df)
        s2m = ((d0 * s02 + df * s2) / (d0 + df) if np.isfinite(d0)
               else np.full_like(s2, s02))
        truths = []
        for pi in PIS:
            pick = rng.random(len(th)) < pi
            truths.append(("mosaic", pi, np.where(pick, th, td)))
        for rho in RHOS:
            e = rng.normal(0, 1, len(th)) * np.sqrt(2 * rho * (1 - rho) *
                                                    s2m / m)
            truths.append(("graded", rho, rho * th + (1 - rho) * td + e))
        x, d0b = standardised(h1, d1)
        band = band_of(x, m, d0b, seed_of(key.split("_")[0]) + 100 * k)
        for kind, truth, t in truths:
            # a treated group of m copies of the constructed mean: its mean
            # is the arm mean, which is all the readings use
            T = np.repeat(t[:, None], m, axis=1)
            res, _ = read(h1, d1, T, seed_of(key.split("_")[0]) + 100 * k,
                          band=band)
            rows.append(dict(gse=key, series=key.split("_")[0], split=k, m=m,
                             kind=kind, truth=truth, structured=is_str,
                             exch_share=share, **res))
    x, v, dft = two_group(X[:, arm == "H"], X[:, arm == "D"])
    resv = dict(gse=key, series=key.split("_")[0], n_H=int(nH), n_D=int(nD),
                structured=is_str, **resolvability(x, v, dft))
    return rows, resv


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    paths = sorted(CORPUS.glob("*.npz"), key=lambda p: -p.stat().st_size)
    print(f"{len(paths)} mouse contrasts", flush=True)
    rows, res = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, rv in ex.map(one, paths):
            rows.extend(r)
            res.append(rv)
            print(f"  {rv['gse']}: {len(r)} experiments, structured "
                  f"{rv['structured']}", flush=True)
    d = pd.DataFrame(rows)
    d["err_rho_bar"] = d["rho_bar"] - d["truth"]
    d["err_pi_ebk"] = d["pi_ebk"] - d["truth"]
    d["err_position"] = d["position"] - d["truth"]
    d.to_csv(TABDIR / "v10_mouse_validation_raw.csv", index=False)
    pd.DataFrame(res).to_csv(TABDIR / "v10_mouse_resolvable.csv", index=False)
    ex_ = d[~d["structured"]]
    print(f"{len(d)} experiments; exchangeable {len(ex_)}; tau 99th "
          f"percentile (exchangeable) {np.quantile(ex_['tau_g'], 0.99):.2f}")
