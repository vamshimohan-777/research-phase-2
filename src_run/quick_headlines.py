"""The headline numbers in well under an hour on a laptop.

Downloads (if not cached) only the 26 neurodevelopmental datasets of the
paper, as curated in results/tables/ndd_corpus_curation.csv, and recomputes,
with fewer splits than the full pipeline:

  * separation of complete from absent rescue among disease genes at
    p < 0.05, and how many datasets reach the pre-specified 0.80;
  * how many datasets give at least 30 genes at FDR < 0.05;
  * the floors of the four criteria at p < 0.05;
  * the within-group check: two halves of one group compared by the moderated
    t test, and how often a gene passes FDR < 0.05 where nothing differs.

It prints them beside the values recorded for the paper
(results/tables/v3_numbers.json). With five splits instead of fifteen they
agree to within split-to-split noise, not to the last digit.

    python quick_headlines.py [n_splits]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROC, TABDIR

RULES = ("direction", "ratio", "venn", "reversal")


def ensure(gse):
    """The dataset's counts and groups, downloaded and built if missing."""
    import build_corpus as bc
    path = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        bc.CORPUS = path.parent
        r = bc.process({"gse": gse, "title": ""})
        if r.get("status") != "included":
            raise RuntimeError(f"{gse}: {r.get('reason')}")
    return path


def one(path, n_splits, rng):
    from calls import calls
    from ebayes import bh_fdr
    from nullcheck import two_group_t
    from run_corpus import prepare
    from sham2 import auc, split_units
    lx, st, nH, nD = prepare(path)
    X = lx.to_numpy(float)
    out = dict(auc=[], fdr30=[], **{f"floor_{r}": [] for r in RULES},
               null_any=[])
    for _ in range(n_splits):
        H1, H2, D1, D2 = (lx[c].to_numpy(float) for c in split_units(st, rng))
        m = H1.shape[1]
        from run_variance_check import moderate
        s2, dft = moderate([H1, D1])
        h, d = H1.mean(1), D1.mean(1)
        g, r_n = calls(h, d, D2.mean(1), s2, dft, m, m, m)
        _, r_c = calls(h, d, H2.mean(1), s2, dft, m, m, m)
        sel = g["p05"]
        with np.errstate(divide="ignore", invalid="ignore"):
            rc = (d - H2.mean(1)) / (d - h)
            rn = (d - D2.mean(1)) / (d - h)
        out["auc"].append(auc(rc[sel], rn[sel]))
        out["fdr30"].append(int(g["fdr05"].sum()) >= 30)
        for r in RULES:
            out[f"floor_{r}"].append(float(r_n[r][sel].mean()))
    # the within-group check, each group split in two
    arm = st["arm"].to_numpy()
    for a in ("H", "D"):
        idx = np.where(arm == a)[0]
        k = len(idx) // 2
        if k < 2:
            continue
        for _ in range(n_splits):
            p_ = rng.permutation(idx)
            p = two_group_t(X[:, p_[:k]], X[:, p_[k:2 * k]])
            out["null_any"].append(bool((bh_fdr(p) < 0.05).any()))
    return dict(auc=float(np.nanmean(out["auc"])),
                fdr30=float(np.mean(out["fdr30"])) > 0.5,
                null_any=float(np.mean(out["null_any"])),
                **{f"floor_{r}": float(np.mean(out[f"floor_{r}"]))
                   for r in RULES})


def main():
    n_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    gses = sorted(cur.loc[cur["decision"] == "include", "gse"])
    rng = np.random.default_rng(20261015)
    t0, rows = time.time(), []
    for gse in gses:
        rows.append(dict(gse=gse, **one(ensure(gse), n_splits, rng)))
        print(f"  {gse}: done ({time.time() - t0:.0f}s)", flush=True)
    d = pd.DataFrame(rows)
    rec = {k: v["value"] for k, v in json.loads(
        (TABDIR / "v3_numbers.json").read_text()).items()}
    now = {"median separation, disease genes at p<0.05": d["auc"].median(),
           "datasets reaching 0.80": int((d["auc"] >= 0.8).sum()),
           "datasets with 30 genes at FDR<0.05": int(d["fdr30"].sum()),
           **{f"floor at p<0.05, {r}": d[f"floor_{r}"].median()
              for r in RULES},
           "within-group comparisons with an FDR gene": d["null_any"].mean()}
    paper = {"median separation, disease genes at p<0.05":
             rec.get("auc_p05_ndd_median", rec.get("ndd_auc_p05_median")),
             "datasets reaching 0.80": rec.get("reliable_ndd_p05"),
             "datasets with 30 genes at FDR<0.05": rec.get("reliable_ndd_fdr"),
             **{f"floor at p<0.05, {r}": rec.get(f"ndd_cr_p05_{r}_floor_med")
                for r in RULES},
             "within-group comparisons with an FDR gene":
             rec.get("nullcal_ndd_random_two_any_fdr")}
    print(f"\n{'quantity':<46} {'quick':>8} {'paper':>8}")
    for k, v in now.items():
        pv = paper.get(k)
        fmt = (lambda x: f"{x:8.3f}") if isinstance(v, float) else \
            (lambda x: f"{x:8d}" if isinstance(x, int) else f"{x!s:>8}")
        print(f"{k:<46} {fmt(v)} {fmt(pv) if pv is not None else '      --'}")
    print(f"\n{len(d)} datasets, {n_splits} splits each, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
