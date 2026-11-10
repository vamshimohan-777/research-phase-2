"""Idiopathic autism at the largest open sample sizes, used as the truth.

The two largest idiopathic-autism datasets of the corpus are post-mortem
dorsolateral prefrontal cortex (GSE102741, 39 controls, 13 autism) and
isolated Purkinje neurons (GSE211154, 19 / 20). Constructed experiments are
built in them at m = 2 to the largest size the smaller group allows. Because
the reference halves H1, D1 use only 2m of the samples, everything else in
the dataset is an independent check on what the small experiment selected:

  precision   among disease genes selected in H1 against D1 (p < 0.05, and
              FDR < 0.05), the share whose effect in all remaining samples
              points the same way (50% when nothing is real), and the share
              that reaches p < 0.05 there;
  external    for the cortex dataset, the share of selected genes that the
              PsychENCODE cross-cortex analysis called differentially
              expressed in autism in the same direction (direction only is
              public), against the share among all genes;
  resolution  the separation of complete from absent rescue among the
              selected genes, observed, and predicted from H1 and D1 alone
              (the pilot), at the same size and at the largest size measured.

    python run_asd_large.py  ->  results/tables/asd_large.csv
"""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, DATA_RAW, TABDIR

DATASETS = ("GSE102741", "GSE211154")
N_SPLITS = 10


def psychencode_asd():
    """Entrez ID -> +1 / -1 for genes PsychENCODE called up / down in ASD."""
    pe = pd.read_csv(DATA_RAW / "psychencode" / "DER-13_Disorder_DEX_Genes.csv")
    pe = pe[pe["Disorder.DGE_RegulationDirection"].str.startswith("ASD")]
    sign = pe.set_index("Ensembl_Name")["Disorder.DGE_RegulationDirection"] \
        .map(lambda v: 1 if v.endswith("up") else -1)
    gi = pd.read_csv(DATA_RAW / "annot" / "Homo_sapiens.gene_info.gz",
                     sep="\t", usecols=["GeneID", "dbXrefs"])
    ens = gi["dbXrefs"].str.extract(r"Ensembl:(ENSG\d+)")[0]
    m = dict(zip(ens, gi["GeneID"].astype(str)))
    return {m[e]: s for e, s in sign.items() if e in m}


def moderated(A, B):
    df = A.shape[1] + B.shape[1] - 2
    s2 = (((A - A.mean(1, keepdims=True)) ** 2).sum(1) +
          ((B - B.mean(1, keepdims=True)) ** 2).sum(1)) / df
    from ebayes import fit_prior
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0, d0
    return np.full_like(s2, s02), 1e6, np.inf


def run(gse, pe_sign):
    from calls import calls
    from deconv import npmle, predicted_error_rates
    from ebayes import bh_fdr
    from run_corpus import prepare
    from run_null_diagnosis import load
    from sham2 import auc
    _, genes, _, arm, keep, X = load(DATA_PROC / "ndd_corpus" / f"{gse}.npz")
    gk = genes[keep]
    iH, iD = np.where(arm == "H")[0], np.where(arm == "D")[0]
    pe = np.array([pe_sign.get(g, 0) for g in gk])
    rng = np.random.default_rng(int(gse[3:]) % 2**31 + 41)
    mmax = min(len(iH), len(iD)) // 2
    rows = []
    for m in range(2, mmax + 1):
        for k in range(N_SPLITS):
            pH, pD = rng.permutation(iH), rng.permutation(iD)
            H1, H2, D1, D2 = pH[:m], pH[m:2 * m], pD[:m], pD[m:2 * m]
            Hr, Dr = pH[m:], pD[m:]                    # everything but H1, D1
            s2, dft, d0 = moderated(X[:, H1], X[:, D1])
            h, d = X[:, H1].mean(1), X[:, D1].mean(1)
            x = (d - h) / np.sqrt(s2)
            p = 2 * stats.t.sf(np.abs(x) / np.sqrt(2 / m), dft)
            sel = {"p05": p < 0.05, "fdr05": bh_fdr(p) < 0.05}
            # held-out effect, from samples the selection never saw
            s2r, dfr, _ = moderated(X[:, Hr], X[:, Dr])
            dr = X[:, Dr].mean(1) - X[:, Hr].mean(1)
            pr = 2 * stats.t.sf(np.abs(dr) / np.sqrt(
                s2r * (1 / len(Hr) + 1 / len(Dr))), dfr)
            tc, tn = X[:, H2].mean(1), X[:, D2].mean(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                rc, rn = (d - tc) / (d - h), (d - tn) / (d - h)
            _, r_c = calls(h, d, tc, s2, dft, m, m, m)
            _, r_n = calls(h, d, tn, s2, dft, m, m, m)
            grid, w = npmle(x, 2 / m)
            pred = predicted_error_rates(grid, w, m, m, m, n_genes=15000,
                                         seed=k, d0=d0)
            pred_max = predicted_error_rates(grid, w, mmax, mmax, mmax,
                                             n_genes=15000, seed=k, d0=d0)
            row = dict(gse=gse, m=m, split=k, n_held_H=len(Hr),
                       n_held_D=len(Dr),
                       pred_auc_p05=pred["auc_ratio_p05"],
                       pred_auc_p05_at_max=pred_max["auc_ratio_p05"])
            base_pe = float((pe != 0).mean())
            for gname, msk in sel.items():
                n = int(msk.sum())
                row[f"{gname}_n"] = n
                if n < 10:
                    continue
                same = np.sign(dr[msk]) == np.sign((d - h)[msk])
                row[f"{gname}_same_sign"] = float(same.mean())
                row[f"{gname}_replicated"] = float((same & (pr[msk] < 0.05))
                                                   .mean())
                if gse == "GSE102741":
                    agree = pe[msk] == np.sign((d - h)[msk])
                    row[f"{gname}_psychencode"] = float(agree.mean())
                    row[f"{gname}_psychencode_any"] = float((pe[msk] != 0)
                                                            .mean())
                    row["psychencode_background"] = base_pe
                if n >= 30:
                    row[f"{gname}_auc"] = auc(rc[msk], rn[msk])
                    for rule in ("direction", "venn"):
                        row[f"{gname}_floor_{rule}"] = float(
                            r_n[rule][msk].mean())
            rows.append(row)
        print(f"  {gse} m={m}: done", flush=True)
    return rows


if __name__ == "__main__":
    pe = psychencode_asd()
    print(f"PsychENCODE ASD genes mapped: {len(pe)}")
    rows = []
    for g in DATASETS:
        rows.extend(run(g, pe))
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "asd_large.csv", index=False)
    pd.set_option("display.width", 220)
    cols = [c for c in df.columns if c not in ("gse", "m", "split")]
    print(df.groupby(["gse", "m"])[cols].median().round(3).T.to_string())
    print(f"written -> {TABDIR / 'asd_large.csv'}")
