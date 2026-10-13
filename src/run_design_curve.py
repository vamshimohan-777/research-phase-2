"""Gene-level rescue resolution as a function of units per arm.

For each of the 135 effect-size distributions deconvolved from the corpus,
predict the separation of complete from absent rescue achievable by a
balanced rescue experiment with n units per arm, for the rescue fraction
over all genes, the rescue fraction over disease-gated genes, and the oracle.
The spread across the 135 distributions is the range of biology an experiment
of that size might face. Published studies can then be placed on the curve by
their sample size alone, which is reported in the text even when counts are
not deposited.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from config import DATA_PROC, TABDIR

DECONV = DATA_PROC / "corpus_deconv"
NS = (2, 3, 4, 5, 6, 8, 10, 12, 16, 24)


def one(path):
    from deconv import predicted_error_rates
    z = np.load(path)
    grid, w = z["grid"], z["w"]
    d0 = float(z["d0"])            # prior df of the series' variances
    rows = []
    from calls import simulate_rates
    for n in NS:
        r = predicted_error_rates(grid, w, n, n, n, n_genes=20000, seed=n,
                                  d0=d0)
        # shares of disease genes each published rule calls rescued when
        # the treated arm is untreated (floor) or healthy (ceiling)
        c = simulate_rates(grid, w, n, n, n, d0, n_genes=20000, seed=n)
        rows.append(dict(gse=path.stem, n=n, d0=d0, **r,
                         **{f"cr_{k}": v for k, v in c.items()}))
    return rows


if __name__ == "__main__":
    import sys
    from run_corpus import SETS
    which = sys.argv[1] if len(sys.argv) > 1 else "general"
    _, DECONV, res_name = SETS[which]
    paths = sorted(DECONV.glob("GSE*.npz"))
    res = pd.read_csv(TABDIR / res_name)
    keep = set(res.loc[res["status"] == "ok", "gse"])
    if which == "ndd":
        cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
        keep &= set(cur.loc[cur["decision"] == "include", "gse"])
    paths = [p for p in paths if p.stem in keep]
    print(f"{len(paths)} deconvolved effect distributions")
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one, paths):
            rows.extend(r)
    df = pd.DataFrame(rows)
    tag = "" if which == "general" else "_ndd"
    df.to_csv(TABDIR / f"design_curve{tag}_raw.csv", index=False)

    def q(s, p):
        return s.quantile(p)
    curve = df.groupby("n").agg(
        ratio_med=("auc_ratio", "median"),
        ratio_q25=("auc_ratio", lambda s: q(s, .25)),
        ratio_q75=("auc_ratio", lambda s: q(s, .75)),
        gated_med=("auc_ratio_gated", "median"),
        gated_q25=("auc_ratio_gated", lambda s: q(s, .25)),
        gated_q75=("auc_ratio_gated", lambda s: q(s, .75)),
        gated_available=("auc_ratio_gated", lambda s: s.notna().mean()),
        p05_med=("auc_ratio_p05", "median"),
        p05_q25=("auc_ratio_p05", lambda s: q(s, .25)),
        p05_q75=("auc_ratio_p05", lambda s: q(s, .75)),
        oracle_med=("auc_oracle", "median"),
        missed_med=("missed_rescue", "median"),
        false_med=("false_rescue", "median"))
    curve.to_csv(TABDIR / f"design_curve{tag}.csv")
    pd.set_option("display.width", 200)
    print("\nPREDICTED GENE-LEVEL RESOLUTION BY UNITS PER ARM "
          "(median and IQR over 135 real effect distributions)")
    print(curve.round(3).to_string())
    print("\n  gated_available: share of effect distributions for which at "
          "least 30 genes pass the disease filter at that n")
