"""A posterior for the fraction of genes rescued, bounded by 0 and 1.

The calibrated position divides an observed share by the distance between its
predicted floor and ceiling. It is median-unbiased where partial rescue is
known, but it is a ratio: its empirical interval can run below 0 and above 1,
and it carries no probability statement.

Here the same information is used to compute a posterior instead. For a given
design and fitted effect distribution, and for each candidate fraction pi on a
grid in [0, 1], rescue experiments are simulated in which that fraction of
disease genes is rescued and the rest is not, and the distribution of the four
reported shares is recorded. The likelihood of the shares a study actually
reported is read off those simulations, under a normal approximation with the
simulated mean and standard deviation per criterion, and multiplied by a
uniform prior on pi. The result is a proper posterior on [0, 1]: it cannot
leave the range, and it reports a probability that rescue exceeds any level.

Validation is the same as for the position: in the splits where a known
fraction was rescued, we check how often the equal-tailed 90, 95 and 99%
credible intervals contain it, and how wide they are.

    python run_posterior.py  ->  results/tables/posterior_validation.csv
                                 results/tables/posterior_cohort.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from calls import RULES, calls, rates
from config import DATA_PROC, RANDOM_SEED, TABDIR
from deconv import draw_noise, sample_mu

GRID = np.linspace(0.0, 1.0, 41)
LEVELS = (0.90, 0.95, 0.99)
N_GENES = 20000
N_REP = 24                 # simulated experiments per grid point


def share_distribution(grid_g, w, n_H, n_D, n_T, d0, seed=0,
                       pis=GRID, n_genes=N_GENES, n_rep=N_REP):
    """Mean and SD of each criterion's reported share, per true fraction.

    Genes are rescued independently with probability pi, so the treated mean
    is the healthy level for a rescued gene and the disease level otherwise:
    the same mixture the position was validated against.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for pi in pis:
        acc = []
        for _ in range(n_rep):
            mu = sample_mu(grid_g, w, n_genes, rng)
            s2_true, s2, dft = draw_noise(n_genes, n_H + n_D - 2, d0, rng)
            sd = np.sqrt(s2_true)
            h = rng.normal(0, 1 / np.sqrt(n_H), n_genes) * sd
            d = (mu + rng.normal(0, 1 / np.sqrt(n_D), n_genes)) * sd
            rescued = rng.random(n_genes) < pi
            t = (np.where(rescued, 0.0, mu)
                 + rng.normal(0, 1 / np.sqrt(n_T), n_genes)) * sd
            g, r = calls(h, d, t, s2, dft, n_H, n_D, n_T)
            acc.append(rates(g, r))
        a = pd.DataFrame(acc)
        out[float(pi)] = {rule: (float(a[f"p05_{rule}"].mean()),
                                 float(a[f"p05_{rule}"].std(ddof=1)))
                          for rule in RULES}
    return out


# The shares are predicted from an effect distribution estimated from the
# same few units per group, and that estimate has its own error: the paper
# measures a mean absolute error of 0.04 to 0.06 for predicted floors and
# ceilings. A posterior that conditions on the fitted distribution ignores it
# and is grossly overconfident (26% coverage at a nominal 95%). We therefore
# add that systematic component to the simulation spread in quadrature.
PRED_SD = 0.06


def posterior(observed, dist, pis=GRID, pred_sd=PRED_SD, combine="mean"):
    """Posterior over pi given the observed shares, uniform prior.

    The four criteria are computed on the same genes and are strongly
    correlated, so treating them as independent evidence would again
    overstate the information. By default they are reduced to their mean,
    which is the quantity the calibrated position also averages.
    """
    obs = [observed.get(r) for r in RULES]
    keep = [i for i, o in enumerate(obs) if o is not None and np.isfinite(o)]
    if not keep:
        return None
    logp = np.zeros(len(pis))
    for j, pi in enumerate(pis):
        mu = np.array([dist[float(pi)][RULES[i]][0] for i in keep])
        sd = np.array([dist[float(pi)][RULES[i]][1] for i in keep])
        o = np.array([obs[i] for i in keep])
        if combine == "mean":
            # one statistic: the mean share, with the simulation spread of
            # that mean plus the prediction error of the distribution itself
            s = np.sqrt((sd.mean()) ** 2 + pred_sd ** 2)
            logp[j] = -0.5 * ((o.mean() - mu.mean()) / s) ** 2 - np.log(s)
        else:
            s = np.sqrt(sd ** 2 + pred_sd ** 2)
            logp[j] = float((-0.5 * ((o - mu) / s) ** 2 - np.log(s)).sum())
    logp -= logp.max()
    p = np.exp(logp)
    return p / p.sum()


def summarise(p, pis=GRID):
    c = np.cumsum(p)
    out = {"mean": float((p * pis).sum()),
           "median": float(pis[np.searchsorted(c, 0.5)])}
    for lev in LEVELS:
        a = (1 - lev) / 2
        lo = float(pis[max(np.searchsorted(c, a) - 1, 0)])
        hi = float(pis[min(np.searchsorted(c, 1 - a), len(pis) - 1)])
        out[f"lo{int(lev * 100)}"], out[f"hi{int(lev * 100)}"] = lo, hi
    out["p_any_rescue"] = float(p[pis > 0].sum())
    out["p_complete"] = float(p[pis >= 1.0].sum())
    return out


def fit_G(lx, st):
    from run_cohort_predict import deconvolve
    (grid_g, w), nH, nD, d0, _ = deconvolve(lx, st)
    return grid_g, w, nH, nD, d0


# --------------------------------------------------------------- validation
def validate(max_datasets=24, seed=RANDOM_SEED):
    """Coverage of the credible intervals where the truth is known."""
    from run_corpus import prepare, seed_of
    from sham2 import split_units
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = list(cur.loc[cur["decision"] == "include", "gse"])[:max_datasets]
    rows = []
    for gse in keep:
        p = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
        if not p.exists():
            continue
        lx, st, nH, nD = prepare(p)
        rng = np.random.default_rng(seed_of(gse) + 31)
        sp = split_units(st, rng)
        if sp is None:
            continue
        H1, H2, D1, D2 = sp
        m = len(H1)
        ref = pd.DataFrame({"arm": ["H"] * m + ["D"] * m},
                           index=list(H1) + list(D1))
        grid_g, w, _, _, d0 = fit_G(lx[ref.index], ref)
        dist = share_distribution(grid_g, w, m, m, m, d0,
                                  seed=seed_of(gse))
        X = lx.to_numpy(float)
        cols = {c: i for i, c in enumerate(lx.columns)}
        A = {k: X[:, [cols[c] for c in v]]
             for k, v in (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
        from ebayes import fit_prior
        df = 2 * (m - 1)
        s2 = sum(((A[k] - A[k].mean(1, keepdims=True)) ** 2).sum(1)
                 for k in ("H1", "D1")) / df
        dd0, s02 = fit_prior(s2, df)
        s2m, dft = ((dd0 * s02 + df * s2) / (dd0 + df), df + dd0) \
            if np.isfinite(dd0) else (np.full_like(s2, s02), 1e6)
        h, d = A["H1"].mean(1), A["D1"].mean(1)
        for pi_true in (0.0, 0.25, 0.5, 0.75, 1.0):
            pick = rng.random(len(h)) < pi_true
            t = np.where(pick, A["H2"].mean(1), A["D2"].mean(1))
            g, r = calls(h, d, t, s2m, dft, m, m, m)
            obs = rates(g, r)
            o = {x: obs.get(f"p05_{x}") for x in RULES}
            # naive: conditions on the fitted effect distribution.
            # corrected: adds the measured error of the predicted shares.
            for tag, sd in (("naive", 0.0), ("corrected", PRED_SD)):
                post = posterior(o, dist, pred_sd=sd)
                if post is None:
                    continue
                s = summarise(post)
                row = dict(gse=gse, m=m, pi=pi_true, variant=tag, **s)
                for lev in LEVELS:
                    lv = int(lev * 100)
                    row[f"cov{lv}"] = bool(row[f"lo{lv}"] <= pi_true
                                           <= row[f"hi{lv}"])
                    row[f"width{lv}"] = row[f"hi{lv}"] - row[f"lo{lv}"]
                rows.append(row)
        print(f"  {gse} (m={m}) done", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- cohort
def cohort(seed=RANDOM_SEED):
    from ndd_datasets import STUDIES, build
    calls_t = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    calls_t = calls_t[calls_t["gate"] == "p05"].set_index(["study", "rule"])
    rows = []
    for s in STUDIES:
        try:
            lx, st = build(s)
        except Exception as e:                        # noqa: BLE001
            print(f"{s.key}: skipped ({e!r})", flush=True)
            continue
        grid_g, w, nH, nD, d0 = fit_G(lx, st)
        nT = int((st["arm"] == "T").sum())
        dist = share_distribution(grid_g, w, nH, nD, nT, d0,
                                  seed=abs(hash(s.key)) % 1000)
        obs = {}
        for rule in RULES:
            try:
                obs[rule] = float(calls_t.loc[(s.key, rule), "observed"])
            except KeyError:
                obs[rule] = np.nan
        post = posterior(obs, dist)
        if post is None:
            continue
        rows.append(dict(study=s.key, series=s.accession, **summarise(post)))
        r = rows[-1]
        print(f"  {s.key:<16} median {r['median']:.2f} "
              f"95% [{r['lo95']:.2f}, {r['hi95']:.2f}] "
              f"P(any)={r['p_any_rescue']:.2f}", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("both", "validate"):
        v = validate()
        v.to_csv(TABDIR / "posterior_validation.csv", index=False)
        print("\ncoverage of the credible intervals")
        for lev in LEVELS:
            lv = int(lev * 100)
            print(f"  {lv}%: {v[f'cov{lv}'].mean():.3f} "
                  f"(median width {v[f'width{lv}'].median():.2f})")
        print(v.groupby("pi")[["median", "cov95", "width95"]].mean().round(3))
    if what in ("both", "cohort"):
        c = cohort()
        c.to_csv(TABDIR / "posterior_cohort.csv", index=False)
        print(f"\n{len(c)} experiments -> posterior_cohort.csv")
