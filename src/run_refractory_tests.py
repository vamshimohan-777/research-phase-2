"""How decisive are refractory gene lists?

Three questions the replication test of run_replication_asd.py leaves open:

  1. Which pair-level results survive correction for the six pairs tested
     (Holm), and does excess overlap differ between pairs given the same
     treatment and pairs given different treatments, tested directly
     rather than by contrasting a significant with a non-significant
     result?
  2. How large a shared refractory core could each pair have detected?
     A core of c genes refractory in both experiments is planted into the
     observed lists (keeping their sizes); the smallest core detected with
     80% power at one-sided alpha 0.05 against the stratified null is the
     minimum detectable overlap.
  3. How many genes on a refractory list are in truth rescued? With the
     effect distributions of the 26 neurodevelopmental datasets, rescue
     experiments are simulated in which a fraction (10-50%) of disease
     genes is truly refractory (treated level equal to disease) and the
     rest completely rescued; the false-discovery proportion is the share
     of genes called refractory (rescue fraction below 0.5) that were in
     truth rescued.

    python run_refractory_tests.py  ->  results/tables/refractory_pairs.csv
                                        results/tables/refractory_fdp.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, RANDOM_SEED, TABDIR
from deconv import draw_noise, sample_mu
from ebayes import bh_fdr
from run_replication import strat_null_jaccard
from run_replication_asd import PAIRS, per_gene

SAME = {"mia_plx_hpc_f", "mia_plx_pfc_f", "dup_aso4", "cdkl5_abe1"}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def planted_power(refA, refB, strata, core, null95, rng, n_sim=300):
    """Power to detect a shared core of `core` genes, planted so that both
    lists keep their observed sizes."""
    n = len(refA)
    a, b = int(refA.sum()), int(refB.sum())
    hits = 0
    for _ in range(n_sim):
        idx = rng.permutation(n)
        shared = idx[:core]
        rest = idx[core:]
        A = np.zeros(n, bool)
        B = np.zeros(n, bool)
        A[shared] = B[shared] = True
        A[rng.choice(rest, a - core, replace=False)] = True
        B[rng.choice(rest, b - core, replace=False)] = True
        j = np.sum(A & B) / np.sum(A | B)
        hits += j > null95
    return hits / n_sim


def pairs():
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for a, b, label in PAIRS:
        A, B = per_gene(a), per_gene(b)
        common = A.index.intersection(B.index)
        A, B = A.loc[common], B.loc[common]
        both = ((A["p"] < 0.05) & (B["p"] < 0.05)).to_numpy()
        refA = (A["rho"].to_numpy() < 0.5)[both]
        refB = (B["rho"].to_numpy() < 0.5)[both]
        j = np.sum(refA & refB) / np.sum(refA | refB)
        mag = (np.abs(A["delta"]) + np.abs(B["delta"])).to_numpy()[both]
        strata = pd.qcut(mag, 5, labels=False, duplicates="drop")
        null = strat_null_jaccard(refA, refB, strata, 2000, rng)
        mu, sd = float(np.nanmean(null)), float(np.nanstd(null))
        n95 = float(np.nanquantile(null, 0.95))
        # smallest planted core detected with 80% power
        small = int(min(refA.sum(), refB.sum()))
        mdo = np.nan
        for frac in np.arange(0.05, 1.0001, 0.05):
            core = max(1, int(round(frac * small)))
            if planted_power(refA, refB, strata, core, n95, rng) >= 0.8:
                mdo = float(frac)
                break
        rows.append(dict(pair=label, a=a, b=b,
                         same_treatment=a in SAME,
                         shared_disease_genes=int(both.sum()),
                         refractory_a=int(refA.sum()),
                         refractory_b=int(refB.sum()),
                         jaccard=j, null_mean=mu, null_sd=sd, null_95=n95,
                         z=(j - mu) / sd if sd > 0 else np.nan,
                         p=float((np.sum(null >= j) + 1) / (len(null) + 1)),
                         min_detectable_core=mdo))
        print(f"{label}: J={j:.3f} null {mu:.3f}+/-{sd:.3f} "
              f"z={(j - mu) / sd:+.2f} MDO={mdo}", flush=True)
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"])
    for name, sub in (("all", t), ("without_cdkl5",
                                   t[t["a"] != "cdkl5_abe1"])):
        s, d = sub[sub.same_treatment], sub[~sub.same_treatment]
        diff = s["z"].mean() - d["z"].mean()
        se = np.sqrt(1 / len(s) + 1 / len(d))
        t.attrs[name] = (diff, 2 * stats.norm.sf(abs(diff / se)))
        print(f"same minus different treatment ({name}): mean z difference "
              f"{diff:+.2f}, p = {2 * stats.norm.sf(abs(diff / se)):.3f}")
    contrast = pd.DataFrame([dict(scope=k, z_difference=v[0], p=v[1])
                             for k, v in t.attrs.items()])
    contrast.to_csv(TABDIR / "refractory_contrast.csv", index=False)
    t.to_csv(TABDIR / "refractory_pairs.csv", index=False)
    return t


def fdp():
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = cur[cur["decision"] == "include"]
    rng = np.random.default_rng(RANDOM_SEED + 1)
    rows = []
    for r in keep.itertuples():
        z = np.load(DATA_PROC / "ndd_corpus_deconv" / f"{r.gse}.npz")
        grid, w, d0 = z["grid"], z["w"], float(z["d0"])
        for n in (3, 6, 12):
            for prev in (0.1, 0.2, 0.3, 0.4, 0.5):
                g = 60000
                mu = sample_mu(grid, w, g, rng)
                s2_true, s2, dft = draw_noise(g, 2 * n - 2, d0, rng)
                sd = np.sqrt(s2_true)
                h = rng.normal(0, 1 / np.sqrt(n), g) * sd
                d = (mu + rng.normal(0, 1 / np.sqrt(n), g)) * sd
                refr = rng.random(g) < prev
                t = (np.where(refr, mu, 0.0)
                     + rng.normal(0, 1 / np.sqrt(n), g)) * sd
                p = 2 * stats.t.sf(np.abs(d - h) / np.sqrt(s2 * 2 / n), dft)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rho = (d - t) / (d - h)
                for gate, sel in (("p05", p < 0.05),
                                  ("fdr05", bh_fdr(p) < 0.05)):
                    called = sel & (rho < 0.5)
                    if sel.sum() < 30 or called.sum() < 10:
                        continue
                    rows.append(dict(
                        gse=r.gse, category=r.category, n=n, prevalence=prev,
                        gate=gate, n_gated=int(sel.sum()),
                        n_called=int(called.sum()),
                        fdp=float((~refr[called]).mean()),
                        sensitivity=float((rho[sel & refr] < 0.5).mean()),
                        called_share=float(called.sum() / sel.sum())))
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "refractory_fdp.csv", index=False)
    print(t.groupby(["gate", "n", "prevalence"])[["fdp", "sensitivity"]]
          .median().unstack("prevalence").round(2))
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    fdp()
    pairs()
