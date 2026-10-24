"""The mixology titration as a second real benchmark of graded rescue
(amendment 1, N9).

GSE64098 (Holik et al. 2017) sequenced two lung adenocarcinoma cell lines and
their 75:25, 50:50 and 25:75 mixtures, four replicate libraries each, with
two library protocols (total RNA, poly(A) mRNA). Taking one pure line as
healthy, the other as disease and a mixture as the treated group gives
experiments in which every gene is partly rescued by an amount set by the
design, as in the SEQC mixtures (run_seqc_mixtures.py).

Each experiment uses 2 libraries per arm (the four replicates of a pure line
split 2 + 2): the reference arms are one pair of each pure line, and the
truth comes from the other, held-out pair, so that no library is both
reference and truth.
- The mixture's mRNA shares are fitted from the held-out pure profiles
  (run_seqc_mixtures.mixing).
- Each gene's expected rescue fraction is (d - t) / (d - h) on the analysis
  scale of the expected profiles.
- The experiment's truth is the mean over genes with a true disease effect of
  at least one residual SD.

Readings are those of the frozen model (run_thinned_validation.read): the
graded model, the two-state model, the calibrated position and the band.
Rules and intervals: the fit rule (v10_fit_rule.json), the power rule
(band >= 0.25), and the 95% interval of run_selective from labelled
experiments passing the fit rule. Per protocol and mixture level there are
8 random splits.

    python run_mixology.py [workers] -> results/tables/v10_mixology.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip                                                   # noqa: E402
import json                                                   # noqa: E402
import re                                                     # noqa: E402
import sys                                                    # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from config import DATA_PROC, RANDOM_SEED, TABDIR             # noqa: E402

WORK = DATA_PROC / "v10_mixology"
N_SPLITS = 8
LEVELS = ("025", "050", "075")
SEED = RANDOM_SEED + 111


def libraries(protocol):
    """Counts (Entrez genes x libraries) and (replicate, level) per column."""
    cols, keys = {}, []
    for p in sorted(WORK.glob(f"GSM*_{protocol}.txt.gz")):
        m = re.match(r"GSM\d+_(R\w+)_(\d{3})_", p.name)
        with gzip.open(p, "rt") as fh:
            s = pd.read_csv(fh, sep="\t", index_col=0)["Count"]
        cols[p.name] = s
        keys.append((m.group(1), m.group(2)))
    df = pd.DataFrame(cols).fillna(0)
    return df, keys


def one(job):
    from run_seqc_mixtures import mixing, size_factors
    from run_thinned_validation import read
    protocol, level, k = job
    df, keys = libraries(protocol)
    cnt = df.to_numpy(float)
    rep = np.array([r for r, _ in keys])
    lev = np.array([lv for _, lv in keys])
    rng = np.random.default_rng(SEED + 1000 * k + int(level) +
                                (0 if protocol == "TotalRNA" else 500))
    a_idx = rng.permutation(np.where(lev == "000")[0])
    b_idx = rng.permutation(np.where(lev == "100")[0])
    t_idx = rng.permutation(np.where(lev == level)[0])[:2]
    refA, holdA = a_idx[:2], a_idx[2:4]
    refB, holdB = b_idx[:2], b_idx[2:4]
    use = np.concatenate([refA, refB, t_idx])
    x_ = cnt[:, use]
    cpm = x_ / x_.sum(axis=0) * 1e6
    keep = (cpm >= 1.0).sum(axis=1) >= 2
    x_ = x_[keep]
    lx = np.log2(x_ / size_factors(x_) + 1.0)
    H, D, T = lx[:, :2], lx[:, 2:4], lx[:, 4:6]
    # truth from the held-out pure libraries
    cpm_all = cnt / cnt.sum(axis=0) * 1e6
    A = cpm_all[:, holdA].mean(axis=1)
    B = cpm_all[:, holdB].mean(axis=1)
    M = cpm_all[:, t_idx].mean(axis=1)
    al, be = mixing(A, B, M)
    depth = cnt[:, use].sum(axis=0)
    prof = np.column_stack([A, A, B, B, al * A + be * B, al * A + be * B])
    tr = (prof * depth / 1e6)[keep]
    ltr = np.log2(tr / size_factors(tr) + 1.0)
    th, td, tt = (ltr[:, i:i + 2].mean(axis=1) for i in (0, 2, 4))
    res, p_aff = read(H, D, T, SEED + k)
    # the residual SD as the reading moderates it
    from ebayes import fit_prior
    s2 = (H.var(1, ddof=1) + D.var(1, ddof=1)) / 2
    d0, s02 = fit_prior(s2, 2)
    sig = np.sqrt((d0 * s02 + 2 * s2) / (d0 + 2) if np.isfinite(d0)
                  else np.full_like(s2, s02))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_true = (td - tt) / (td - th)
    dis = (np.abs(td - th) / sig >= 1.0) & np.isfinite(rho_true)
    return dict(protocol=protocol, level=level, split=k, n=2,
                alpha=al, beta=be, genes=int(keep.sum()),
                truth_genes=int(dis.sum()),
                truth=float(rho_true[dis].mean()),
                truth_median=float(np.median(rho_true[dis])), **res)


def summarise(d):
    from run_selective import interval, validation_frame
    rule = json.loads((TABDIR / "v10_fit_rule.json").read_text())
    tau_star = float(rule["threshold"])
    pool = validation_frame()
    pool_fit = pool[pool["tau_g"] <= tau_star]
    d["fit_ok"] = d["tau_g"] <= tau_star
    d["power_ok"] = d["band"] >= 0.25
    d["answered"] = d["fit_ok"] & d["power_ok"]
    lo, hi = zip(*[interval(r["rho_bar"], r["band"], pool_fit, "err_rho_bar")
                   for _, r in d.iterrows()])
    d["lo"], d["hi"] = lo, hi
    d["covered"] = (d["lo"] <= d["truth"]) & (d["truth"] <= d["hi"])
    d["position_clipped"] = d["position"].clip(0, 1)
    for e in ("rho_bar", "pi_ebk", "position_clipped"):
        d[f"abs_err_{e}"] = (d[e] - d["truth"]).abs()
    d["abs_err_constant"] = (0.5 - d["truth"]).abs()
    return d


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    jobs = [(p, lv, k) for p in ("TotalRNA", "mRNA") for lv in LEVELS
            for k in range(N_SPLITS)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(one, jobs))
    d = summarise(pd.DataFrame(rows))
    d.to_csv(TABDIR / "v10_mixology.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.groupby(["protocol", "level"])[
        ["truth", "rho_bar", "pi_ebk", "position", "tau_g", "band",
         "answered", "covered"]].mean().round(3).to_string())
    a = d[d["answered"]]
    print(f"answered {len(a)} of {len(d)}; coverage of answered "
          f"{a['covered'].mean():.2f}; MAE graded {a['abs_err_rho_bar'].mean():.3f}"
          f" vs constant {a['abs_err_constant'].mean():.3f}")
