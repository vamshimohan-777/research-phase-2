"""Do per-gene rescue calls replicate across independent experiments?

Falsifiable prediction from the design-resolution analysis: if per-gene
refractory lists from experiments of three to five animals per arm are
dominated by noise, lists from INDEPENDENT experiments on the same disease and
tissue should agree little beyond chance -- even though the disease signature
itself, measured in the same experiments, agrees well.

Three independent SMA mouse series are compared pairwise: two of spinal
cord, GSE206400 (nusinersen) and GSE207181 (Smn1 cDNA), both of which
restore SMN, and one of skeletal muscle, GSE150510 (harmine). The spinal-cord
pair is the like-for-like comparison; pairs involving the muscle series
differ in tissue and therapeutic mechanism and are reported for
completeness. The disease signature is the positive control: the same
disease should give correlated delta-hat across series.

For each pair, on Ensembl genes expressed in both:
  * disease-signature agreement   Spearman(delta-hat_1, delta-hat_2)
  * residual agreement            Spearman(r-hat_1, r-hat_2) on genes with a
                                  disease effect (FDR < 0.05) in BOTH series
  * refractory-list agreement     Jaccard of {gated, rho-hat < 0.5}, against a
                                  null that permutes genes within |delta-hat|
                                  strata, so effect size is held fixed
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from estimators import summarise
from ndd_datasets import STUDIES, build

SERIES = {"sma_nusinersen": "GSE206400 nusinersen",
          "sma_cdna": "GSE207181 Smn1 cDNA",
          "sma_harmine": "GSE150510 harmine"}


def per_gene(key):
    study = [s for s in STUDIES if s.key == key][0]
    lx, st = build(study)
    lx.index = lx.index.astype(str).str.split(".").str[0]
    lx = lx[~lx.index.duplicated()]
    s = summarise(lx, st, shrink=True, unit="donor")
    d, dse = s.delta()
    r, _ = s.residual()
    q = bh_fdr(2 * stats.t.sf(np.abs(d / dse), s.df_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = 1 - r / d
    return pd.DataFrame({"delta": d, "r": r, "rho": rho, "q": q},
                        index=lx.index)


def strat_null_jaccard(a_ref, b_ref, strata, n_perm, rng):
    """Expected Jaccard if refractory status were assigned at random within
    strata of disease-effect size (so the effect-size profile is kept)."""
    out = []
    for _ in range(n_perm):
        b_perm = b_ref.copy()
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            b_perm[idx] = rng.permutation(b_ref[idx])
        inter = np.sum(a_ref & b_perm)
        union = np.sum(a_ref | b_perm)
        out.append(inter / union if union else np.nan)
    return np.array(out)


if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_SEED)
    tabs = {k: per_gene(k) for k in SERIES}
    rows = []
    for a, b in itertools.combinations(SERIES, 2):
        A, B = tabs[a], tabs[b]
        common = A.index.intersection(B.index)
        A, B = A.loc[common], B.loc[common]
        sig_rho = stats.spearmanr(A["delta"], B["delta"]).statistic

        both = (A["q"] < 0.05) & (B["q"] < 0.05)
        res_rho = (stats.spearmanr(A.loc[both, "r"], B.loc[both, "r"]).statistic
                   if both.sum() > 30 else np.nan)
        # the same quantity on random gene pairings: what correlation of
        # residuals looks like when there is nothing shared
        ar = A.loc[both, "r"].to_numpy()
        br = B.loc[both, "r"].to_numpy()
        res_null = np.array([stats.spearmanr(ar, rng.permutation(br)).statistic
                             for _ in range(200)])

        # residual agreement BEYOND the disease signature: within each series
        # regress r-hat on delta-hat over the shared disease genes and keep
        # the regression residual ("more or less rescued than its disease
        # effect predicts"). This also removes the within-series coupling of
        # r-hat and delta-hat through the shared healthy arm.
        def excess(T):
            x = T.loc[both, "delta"].to_numpy()
            y = T.loc[both, "r"].to_numpy()
            b = np.polyfit(x, y, 1)
            return y - np.polyval(b, x)
        ea, eb = excess(A), excess(B)
        exc_rho = stats.spearmanr(ea, eb).statistic if both.sum() > 30 else np.nan
        exc_null = np.array([stats.spearmanr(ea, rng.permutation(eb)).statistic
                             for _ in range(200)])

        refA = (both & (A["rho"] < 0.5)).to_numpy()
        refB = (both & (B["rho"] < 0.5)).to_numpy()
        sub = both.to_numpy()
        inter, union = np.sum(refA[sub] & refB[sub]), np.sum(refA[sub] | refB[sub])
        jac = inter / union if union else np.nan
        mag = (np.abs(A["delta"]) + np.abs(B["delta"])).to_numpy()[sub]
        strata = pd.qcut(mag, 5, labels=False, duplicates="drop")
        jnull = strat_null_jaccard(refA[sub], refB[sub], strata, 400, rng)

        rows.append(dict(pair=f"{SERIES[a]}  vs  {SERIES[b]}",
                         genes_common=len(common),
                         disease_signature_spearman=sig_rho,
                         genes_disease_in_both=int(both.sum()),
                         residual_spearman=res_rho,
                         residual_null_95pct=float(np.quantile(np.abs(res_null), 0.95)),
                         excess_residual_spearman=exc_rho,
                         excess_null_95pct=float(np.quantile(np.abs(exc_null), 0.95)),
                         refractory_A=int(refA[sub].sum()),
                         refractory_B=int(refB[sub].sum()),
                         refractory_jaccard=jac,
                         jaccard_null_mean=float(np.nanmean(jnull)),
                         jaccard_null_95pct=float(np.nanquantile(jnull, 0.95)),
                         jaccard_excess_p=float(np.mean(jnull >= jac))))
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "replication.csv", index=False)
    pd.set_option("display.width", 220)
    print("=" * 96)
    print("DO PER-GENE RESCUE CALLS REPLICATE ACROSS INDEPENDENT SMA SERIES?")
    print("=" * 96)
    for _, r in df.iterrows():
        print(f"\n  {r['pair']}")
        print(f"    disease signature agreement (Spearman, {r['genes_common']} genes) "
              f": {r['disease_signature_spearman']:+.3f}   [positive control]")
        print(f"    residual agreement on {r['genes_disease_in_both']} shared disease genes "
              f": {r['residual_spearman']:+.3f}   (|null| 95% {r['residual_null_95pct']:.3f})")
        print(f"    residual agreement BEYOND disease effect            "
              f": {r['excess_residual_spearman']:+.3f}   (|null| 95% {r['excess_null_95pct']:.3f})")
        print(f"    refractory lists {r['refractory_A']} vs {r['refractory_B']} genes; "
              f"Jaccard {r['refractory_jaccard']:.3f} vs effect-matched null "
              f"{r['jaccard_null_mean']:.3f} (95% {r['jaccard_null_95pct']:.3f}), "
              f"p = {r['jaccard_excess_p']:.3f}")
    print(f"\nwritten -> {TABDIR / 'replication.csv'}")
