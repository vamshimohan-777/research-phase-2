"""Runtime and memory scaling of the estimator.

NAR Genomics and Bioinformatics requires methods to be shown suitable for
large-scale data. The estimator is a fixed number of vectorised passes over a
genes x arms array, so cost is linear in genes and independent of the number
of replicates beyond the initial collapse to donor means. This script measures
that directly.
"""
from __future__ import annotations

import time
import tracemalloc

import numpy as np
import pandas as pd

from config import RANDOM_SEED, TABDIR
from estimators import METHODS, summarise
from simulate import Design, TruthSpec, simulate_once


def time_once(n_genes: int, design: Design, spec: TruthSpec, repeats: int = 3):
    logx, st, _ = simulate_once(design, spec, n_genes, RANDOM_SEED)
    # summarise once (shared by all classifiers), then time classification
    t0 = time.perf_counter()
    for _ in range(repeats):
        s = summarise(logx, st, shrink=True, unit="donor")
    t_summarise = (time.perf_counter() - t0) / repeats

    s = summarise(logx, st, shrink=True, unit="donor")
    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(repeats):
        for mname, fn in METHODS.items():
            fn(s, k=1.0) if "Envelope" in mname else fn(s)
    t_classify = (time.perf_counter() - t0) / repeats
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return dict(n_genes=n_genes,
                n_samples=logx.shape[1],
                summarise_s=t_summarise,
                classify_all_s=t_classify,
                total_s=t_summarise + t_classify,
                us_per_gene=(t_summarise + t_classify) / n_genes * 1e6,
                peak_mem_mb=peak / 1024 ** 2)


if __name__ == "__main__":
    spec = TruthSpec()
    rows = []

    print("=" * 78)
    print("Scaling in the number of genes (GSE290979 design, 31 libraries)")
    print("=" * 78)
    for n in (2_000, 10_000, 20_000, 60_000, 200_000):
        rows.append(time_once(n, Design(), spec))
        r = rows[-1]
        print(f"  {n:>8,} genes  summarise {r['summarise_s']:7.3f}s  "
              f"classify {r['classify_all_s']:7.3f}s  "
              f"total {r['total_s']:7.3f}s  "
              f"{r['us_per_gene']:6.2f} us/gene  "
              f"peak {r['peak_mem_mb']:6.1f} MB")
    genes_df = pd.DataFrame(rows)
    genes_df.to_csv(TABDIR / "scalability_genes.csv", index=False)

    print("\n" + "=" * 78)
    print("Scaling in the number of samples (20,000 genes)")
    print("=" * 78)
    rows2 = []
    for nd in (2, 5, 10, 25, 50, 100):
        d = Design(n_donor_H=nd, n_donor_dis=nd)
        r = time_once(20_000, d, spec, repeats=2)
        r["n_donor"] = nd
        rows2.append(r)
        print(f"  {nd:>4} donors/arm  {r['n_samples']:>5} libraries  "
              f"total {r['total_s']:7.3f}s  peak {r['peak_mem_mb']:6.1f} MB")
    samp_df = pd.DataFrame(rows2)
    samp_df.to_csv(TABDIR / "scalability_samples.csv", index=False)

    # linearity check
    g = genes_df
    slope = np.polyfit(np.log(g["n_genes"]), np.log(g["total_s"]), 1)[0]
    print("\n" + "-" * 78)
    print(f"log-log slope of runtime vs gene count : {slope:.3f} "
          f"(1.0 = linear)")
    print(f"throughput at 200,000 genes            : "
          f"{200_000 / genes_df['total_s'].iloc[-1]:,.0f} genes/s")
    print(f"peak memory at 200,000 genes x 31      : "
          f"{genes_df['peak_mem_mb'].iloc[-1]:.1f} MB")
    print(f"whole-transcriptome analysis (20k)     : "
          f"{genes_df.loc[genes_df['n_genes'] == 20000, 'total_s'].iloc[0]:.2f} s")
    print("\n  The estimator is a fixed sequence of vectorised array passes;")
    print("  genes are independent, so the problem is embarrassingly parallel")
    print("  and partitions across cores or nodes without communication.")
    print(f"\nwritten -> {TABDIR}")
