"""Real-data null experiments: sham rescue and sham complete rescue.

The benchmark elsewhere in this work is simulated. These two experiments are
not: they use the real expression matrices and construct arms whose true
rescue is known by construction, with no model for the data at all.

  SHAM COMPLETE RESCUE.  Split the healthy arm at random into two halves and
  use one as the healthy arm and the other as the "treated" arm, keeping the
  real disease arm. The treated arm is healthy tissue, so the true residual
  is zero and the true rescue is complete for every gene. Any gene reported
  as Refractory or as less than half rescued is a false call, and the rate is
  a direct measurement of the missed-rescue error on real data.

  SHAM RESCUE.  Split the disease arm instead, using one half as the disease
  arm and the other as the "treated" arm. The treated arm is untreated
  disease tissue, so the true rescue is exactly zero for every gene. Any gene
  reported as Restored is a false call.

Splitting halves the available units, so these designs are smaller than the
originals; they are reported alongside the original arm sizes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import RANDOM_SEED, TABDIR
from estimators import METHODS, summarise
from ndd_datasets import STUDIES, build

SHORT = {"Significance (Venn)": "Venn",
         "Ratio (percent normalisation)": "Ratio",
         "Ratio + Fieller CI": "Ratio+CI",
         "DESeq2 lessAbs equivalence": "DESeq2",
         "Envelope equivalence (proposed)": "Envelope"}


def sham_split(logx, st, source_arm, rng):
    """Relabel half of `source_arm` as the treated arm."""
    idx = list(st.index[st["arm"] == source_arm])
    if len(idx) < 4:
        return None
    perm = list(rng.permutation(idx))
    half = len(perm) // 2
    keep_src, as_t = perm[:half], perm[half:]

    other = "D" if source_arm == "H" else "H"
    other_idx = list(st.index[st["arm"] == other])
    cols = keep_src + as_t + other_idx

    new = pd.DataFrame(index=cols)
    new["arm"] = ([source_arm] * len(keep_src) + ["T"] * len(as_t)
                  + [other] * len(other_idx))
    new["donor"] = new.index
    return logx[cols], new


def run_one(study, mode, n_rep=40, k=1.0, seed=RANDOM_SEED):
    """mode='complete' splits the healthy arm; mode='none' splits disease."""
    logx, st = build(study)
    src = "H" if mode == "complete" else "D"
    rng = np.random.default_rng(seed)
    acc = {v: [] for v in SHORT.values()}
    ratio_low, ratio_high, n_eval = [], [], []

    for _ in range(n_rep):
        out = sham_split(logx, st, src, rng)
        if out is None:
            return None
        lx, s_tab = out
        s = summarise(lx, s_tab, shrink=True, unit="donor")

        d_est, _ = s.delta()
        r_est, _ = s.residual()
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = 1.0 - r_est / d_est
        ok = np.isfinite(rho)
        if mode == "complete":
            ratio_low.append(float(np.mean(rho[ok] < 0.5)))
            ratio_high.append(float(np.mean(rho[ok] > 1.5)))
        else:
            ratio_low.append(float(np.mean(rho[ok] >= 0.5)))
            ratio_high.append(np.nan)
        n_eval.append(int(ok.sum()))

        for mname, fn in METHODS.items():
            pred = fn(s, k=k) if "Envelope" in mname else fn(s)
            if mode == "complete":
                bad = np.mean(pred == "Refractory")     # should be none
            else:
                bad = np.mean(pred == "Restored")       # should be none
            acc[SHORT[mname]].append(float(bad))

    row = dict(study=study.key, disorder=study.disorder, mode=mode,
               n_eval_genes=int(np.mean(n_eval)),
               ratio_err=float(np.mean(ratio_low)),
               ratio_err_upper=float(np.nanmean(ratio_high)))
    for v in SHORT.values():
        row[f"{v}_false"] = float(np.mean(acc[v]))
    return row


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    rows = []
    for mode in ("complete", "none"):
        for s in STUDIES:
            try:
                r = run_one(s, mode)
            except Exception as e:
                print(f"  FAILED {s.key} ({mode}): {type(e).__name__}: {e}")
                continue
            if r is None:
                continue
            rows.append(r)
            print(f"  done {s.key} ({mode})")
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "sham_nulls.csv", index=False)

    print("\n" + "=" * 94)
    print("SHAM COMPLETE RESCUE: the 'treated' arm is real healthy tissue,")
    print("so every gene is truly and completely rescued. Any Refractory")
    print("call, and any rho-hat below 0.5, is a false call on real data.")
    print("=" * 94)
    a = df[df["mode"] == "complete"]
    cols = ["study", "n_eval_genes", "ratio_err", "ratio_err_upper"] + \
           [f"{v}_false" for v in SHORT.values()]
    print(a[cols].to_string(index=False,
                            float_format=lambda v: f"{v:.3f}"))
    print("\n  ratio_err        Pr(reported <50% rescued) -- the missed-rescue error")
    print("  ratio_err_upper  Pr(reported >150%)         -- the opposite tail")

    print("\n" + "=" * 94)
    print("SHAM RESCUE: the 'treated' arm is real untreated disease tissue,")
    print("so the true rescue is exactly zero. Any Restored call is false.")
    print("=" * 94)
    b = df[df["mode"] == "none"]
    cols = ["study", "n_eval_genes", "ratio_err"] + \
           [f"{v}_false" for v in SHORT.values()]
    print(b[cols].to_string(index=False,
                            float_format=lambda v: f"{v:.3f}"))
    print("\n  ratio_err  Pr(reported >=50% rescued) -- the false-rescue error")

    print("\n" + "=" * 94)
    print("SUMMARY (real data, no simulation)")
    print("=" * 94)
    print(f"  missed-rescue error, range over studies : "
          f"{a['ratio_err'].min():.3f}-{a['ratio_err'].max():.3f}")
    print(f"  opposite tail (>150%), range            : "
          f"{a['ratio_err_upper'].min():.3f}-{a['ratio_err_upper'].max():.3f}")
    print(f"  asymmetry (low minus high), median      : "
          f"{(a['ratio_err'] - a['ratio_err_upper']).median():.3f}")
    print(f"  false-rescue error, range               : "
          f"{b['ratio_err'].min():.3f}-{b['ratio_err'].max():.3f}")
    for v in SHORT.values():
        print(f"  {v:<10} false Refractory {a[f'{v}_false'].mean():.4f} | "
              f"false Restored {b[f'{v}_false'].mean():.4f}")
    print(f"\nwritten -> {TABDIR / 'sham_nulls.csv'}")
