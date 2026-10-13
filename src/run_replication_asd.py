"""Do refractory gene lists replicate in autism models?

If a list of disease genes that a treatment failed to rescue described a
residue of the condition that treatment cannot reach, independent experiments
in the same model and tissue should report overlapping lists, beyond what the
size of the disease effects alone produces. Pairs:

  * Mecp2-null cortex: AAV9 MECP2 gene therapy (GSE300534) and recombinant
    NGF (GSE260963), two laboratories and two treatments;
  * Fmr1-KO hippocampus: cannabidiol (GSE295664) and Nutlin-3 (GSE198403);
  * maternal immune activation, the same CSF1R inhibitor in independent
    female and male offspring (GSE307181), hippocampus and prefrontal cortex;
  * MECP2 duplication hippocampus, the same antisense oligonucleotide in
    independent animals at 4 and 8 weeks (GSE71233, GSE71234);
  * CDKL5 deficiency, base editing in two differentiation batches of human
    neurons (GSE325168).

Few autism-model experiments have genes passing FDR < 0.05, so disease genes
are those at p < 0.05 in both series, as most studies select them. The
statistics are those of run_replication.py: agreement of the disease effect
(positive control), agreement of rescue beyond what the disease effect
predicts, and the Jaccard overlap of refractory lists (rescue fraction below
0.5) against a null that permutes genes within strata of effect size.

    python run_replication_asd.py  ->  results/tables/replication_asd.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from estimators import summarise
from ndd_datasets import STUDIES, build
from run_replication import strat_null_jaccard

PAIRS = [
    ("rtt_aav_cx", "rtt_ngf", "Mecp2-null cortex: gene therapy vs NGF"),
    ("fxs_cbd", "fxs_nutlin", "Fmr1-KO hippocampus: cannabidiol vs Nutlin-3"),
    ("mia_plx_hpc_f", "mia_plx_hpc_m",
     "MIA hippocampus: PLX5622, female vs male"),
    ("mia_plx_pfc_f", "mia_plx_pfc_m",
     "MIA prefrontal cortex: PLX5622, female vs male"),
    # the same treatment in independent animals or differentiations
    ("dup_aso4", "dup_aso8",
     "MECP2-duplication hippocampus: antisense, 4 vs 8 weeks"),
    ("cdkl5_abe1", "cdkl5_abe2",
     "CDKL5 human neurons: base editing, batch 1 vs 2"),
]


def per_gene(key):
    study = [s for s in STUDIES if s.key == key][0]
    lx, st = build(study)
    lx.index = lx.index.astype(str).str.split(".").str[0]
    lx = lx[~lx.index.duplicated()]
    s = summarise(lx, st, shrink=True, unit="donor")
    d, dse = s.delta()
    r, _ = s.residual()
    p = 2 * stats.t.sf(np.abs(d / dse), s.df_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = 1 - r / d
    return pd.DataFrame({"delta": d, "r": r, "rho": rho, "p": p,
                         "q": bh_fdr(p)}, index=lx.index)


if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for a, b, label in PAIRS:
        A, B = per_gene(a), per_gene(b)
        common = A.index.intersection(B.index)
        A, B = A.loc[common], B.loc[common]
        sig_rho = stats.spearmanr(A["delta"], B["delta"]).statistic
        both = (A["p"] < 0.05) & (B["p"] < 0.05)

        def excess(T):
            x = T.loc[both, "delta"].to_numpy()
            y = T.loc[both, "r"].to_numpy()
            return y - np.polyval(np.polyfit(x, y, 1), x)
        ea, eb = excess(A), excess(B)
        exc_rho = stats.spearmanr(ea, eb).statistic
        exc_null = np.array([stats.spearmanr(ea, rng.permutation(eb)).statistic
                             for _ in range(400)])
        sub = both.to_numpy()
        refA = (both & (A["rho"] < 0.5)).to_numpy()[sub]
        refB = (both & (B["rho"] < 0.5)).to_numpy()[sub]
        inter, union = np.sum(refA & refB), np.sum(refA | refB)
        jac = inter / union if union else np.nan
        mag = (np.abs(A["delta"]) + np.abs(B["delta"])).to_numpy()[sub]
        strata = pd.qcut(mag, 5, labels=False, duplicates="drop")
        jnull = strat_null_jaccard(refA, refB, strata, 1000, rng)
        rows.append(dict(
            pair=label, a=a, b=b, genes_common=len(common),
            fdr_genes_a=int((A["q"] < 0.05).sum()),
            fdr_genes_b=int((B["q"] < 0.05).sum()),
            disease_signature_spearman=sig_rho,
            genes_disease_in_both=int(both.sum()),
            excess_residual_spearman=exc_rho,
            excess_null_95pct=float(np.quantile(np.abs(exc_null), 0.95)),
            excess_p=float(np.mean(np.abs(exc_null) >= abs(exc_rho))),
            refractory_A=int(refA.sum()), refractory_B=int(refB.sum()),
            refractory_jaccard=jac,
            jaccard_null_mean=float(np.nanmean(jnull)),
            jaccard_null_95pct=float(np.nanquantile(jnull, 0.95)),
            jaccard_excess_p=float(np.mean(jnull >= jac))))
        r = rows[-1]
        print(f"{label}\n  disease agreement {sig_rho:+.3f} over {len(common)}"
              f" genes; {r['genes_disease_in_both']} disease genes in both "
              f"(FDR genes {r['fdr_genes_a']}, {r['fdr_genes_b']})\n"
              f"  rescue beyond effect size {exc_rho:+.3f} (null 95% "
              f"{r['excess_null_95pct']:.3f}, p = {r['excess_p']:.3f})\n"
              f"  refractory {r['refractory_A']} and {r['refractory_B']}; "
              f"Jaccard {jac:.3f} vs {r['jaccard_null_mean']:.3f} expected, "
              f"p = {r['jaccard_excess_p']:.3f}")
    pd.DataFrame(rows).to_csv(TABDIR / "replication_asd.csv", index=False)
    print(f"written -> {TABDIR / 'replication_asd.csv'}")
