"""Counts -> filtered, size-factor-normalised log expression for GSE290979."""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from config import COUNT_MATRIX, load_sample_table


def load_counts() -> pd.DataFrame:
    """Gene x sample raw count matrix. Duplicate gene symbols are summed."""
    with gzip.open(COUNT_MATRIX, "rt") as fh:
        df = pd.read_csv(fh, sep=r"\s+", index_col=0)
    df.index.name = "gene"
    if df.index.duplicated().any():
        df = df.groupby(level=0).sum()
    return df.astype(np.int64)


def size_factors(counts: pd.DataFrame) -> pd.Series:
    """DESeq2-style median-of-ratios size factors.

    Uses genes detected in every sample so the geometric mean is finite.
    """
    mat = counts.to_numpy(dtype=float)
    keep = (mat > 0).all(axis=1)
    sub = np.log(mat[keep])
    log_gm = sub.mean(axis=1, keepdims=True)
    sf = np.exp(np.median(sub - log_gm, axis=0))
    sf = sf / np.exp(np.mean(np.log(sf)))  # centre at 1
    return pd.Series(sf, index=counts.columns, name="size_factor")


def filter_genes(counts: pd.DataFrame, sample_table: pd.DataFrame,
                 min_cpm: float = 1.0) -> pd.Index:
    """Keep genes with CPM >= min_cpm in at least `n_smallest_group` samples."""
    cpm = counts / counts.sum(axis=0) * 1e6
    grp = sample_table.loc[counts.columns, "arm"].astype(str) + "_" + \
        sample_table.loc[counts.columns, "donor"].astype(str)
    n_min = int(grp.value_counts().min())
    keep = (cpm >= min_cpm).sum(axis=1) >= n_min
    return counts.index[keep]


def build(labeling: str = "meta", min_cpm: float = 1.0):
    """Assemble the analysis matrices.

    labeling: 'meta' uses the GEO characteristics/title treatment field;
              'lib'  uses the treatment parsed from the library name.
              These disagree for the SMA morpholino arms (see resolve_labels).

    Returns (logx, counts, sample_table, size_factors) where logx is
    log2(normalised count + 1), genes x samples, filtered.
    """
    from config import arm_from_treatment

    st = load_sample_table()
    counts = load_counts()

    missing = set(st.index) - set(counts.columns)
    assert not missing, f"count matrix missing samples: {sorted(missing)[:5]}"
    counts = counts[st.index]

    col = {"meta": "treatment_meta", "lib": "treatment_lib"}[labeling]
    st = st.copy()
    st["treatment"] = st[col]
    st["arm"] = [arm_from_treatment(g, t)
                 for g, t in zip(st["genotype"], st["treatment"])]

    sf = size_factors(counts)
    keep = filter_genes(counts, st, min_cpm=min_cpm)
    norm = counts.loc[keep].div(sf, axis=1)
    logx = np.log2(norm + 1.0)
    return logx, counts.loc[keep], st, sf


if __name__ == "__main__":
    import sys

    logx, counts, st, sf = build("meta")
    print(f"genes after filtering : {logx.shape[0]}")
    print(f"samples               : {logx.shape[1]}")
    print(f"size factor range     : {sf.min():.3f} - {sf.max():.3f}")
    print(f"library size range (M): {counts.sum(0).min()/1e6:.1f} - "
          f"{counts.sum(0).max()/1e6:.1f}")
    print()
    print("Arm x donor layout (labeling='meta'):")
    print(pd.crosstab(st["arm"], st["donor"]))
    print()
    stl = build("lib")[2]
    print("Arm x donor layout (labeling='lib'):")
    print(pd.crosstab(stl["arm"], stl["donor"]))
    print()
    print(f"samples whose two treatment labels conflict: "
          f"{int(st['label_conflict'].sum())} / {len(st)}")
    print(st.loc[st["label_conflict"],
                 ["gsm", "title", "library_name"]].to_string())
