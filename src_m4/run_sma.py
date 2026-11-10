"""Application to GSE290979: SMA spinal cord organoids, r6-morpholino rescue.

Four things:
  1. a sanity check against the published differential-expression counts
  2. an attempt to resolve the treated/scramble annotation conflict from the
     data, using only the undisputed healthy and untreated-disease samples
  3. how much the rescue calls move when the disputed labels are swapped
  4. every classifier at both analysis units, plus the design's resolution
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from estimators import (METHODS, minimum_certifiable_margin, summarise)
from load_data import build

DISPUTED_A = [f"BULK-SAM-{i}" for i in (150, 151, 152, 153, 161, 162, 163, 164)]
DISPUTED_B = [f"BULK-SAM-{i}" for i in (154, 155, 156, 157, 165, 166, 167, 168)]


# ------------------------------------------------------------------- 1. DE
def de_counts(logx, st, unit, alpha=0.05, lfc=0.0):
    s = summarise(logx, st, shrink=True, unit=unit)
    d_est, d_se = s.delta()
    p = 2 * stats.t.sf(np.abs(d_est / d_se), s.df_b)
    q = bh_fdr(p)
    sig = (q < alpha) & (np.abs(d_est) > lfc)
    return dict(unit=unit, df=s.df_b, n_sig=int(sig.sum()),
                n_up=int((sig & (d_est > 0)).sum()),
                n_down=int((sig & (d_est < 0)).sum()))


# --------------------------------------------------- 2. label resolution
def disease_axis_score(logx, st, n_top=500):
    """Score every sample on a disease axis built from H and D samples only.

    The axis is defined by the healthy-vs-untreated-disease contrast, which
    does not involve any disputed sample, so the scoring of the disputed
    groups is independent of how they are labelled.
    """
    und = st[st["arm"].isin(["H", "D"])]
    sub = logx[und.index]
    s = summarise(sub, und, shrink=True, unit="donor")
    d_est, d_se = s.delta()
    t = d_est / d_se
    top = np.argsort(-np.abs(t))[:n_top]

    w = np.sign(d_est[top])                     # +1 if up in disease
    X = logx.iloc[top]
    Z = X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1, ddof=1) + 1e-12, axis=0)
    score = pd.Series(w @ Z.to_numpy() / len(top), index=logx.columns,
                      name="disease_score")
    return score, top


def resolve_labels(logx, st, n_perm=20000, seed=RANDOM_SEED):
    score, top = disease_axis_score(logx, st)
    rng = np.random.default_rng(seed)

    rows = []
    for arm in ("H", "D"):
        idx = st.index[st["arm"] == arm]
        rows.append(dict(group=f"{arm} (undisputed)", n=len(idx),
                         mean_score=float(score[idx].mean()),
                         sd=float(score[idx].std(ddof=1))))
    for name, idx in (("disputed A (150-153,161-164)", DISPUTED_A),
                      ("disputed B (154-157,165-168)", DISPUTED_B)):
        rows.append(dict(group=name, n=len(idx),
                         mean_score=float(score[idx].mean()),
                         sd=float(score[idx].std(ddof=1))))
    summary = pd.DataFrame(rows)

    # within-donor paired comparison of the two disputed groups
    donor = st["donor"]
    diffs = []
    for d in sorted(set(donor[DISPUTED_A])):
        a = [i for i in DISPUTED_A if donor[i] == d]
        b = [i for i in DISPUTED_B if donor[i] == d]
        diffs.append(score[a].mean() - score[b].mean())
    obs = float(np.mean(diffs))

    # permutation null: shuffle the A/B assignment within donor
    allidx = DISPUTED_A + DISPUTED_B
    null = np.empty(n_perm)
    for k in range(n_perm):
        dd = []
        for d in sorted(set(donor[allidx])):
            grp = [i for i in allidx if donor[i] == d]
            perm = rng.permutation(grp)
            half = len(grp) // 2
            dd.append(score[list(perm[:half])].mean()
                      - score[list(perm[half:])].mean())
        null[k] = np.mean(dd)
    p_perm = float((np.abs(null) >= abs(obs)).mean())

    # how far apart are H and D on this axis, for scale
    sep = float(score[st.index[st["arm"] == "H"]].mean()
                - score[st.index[st["arm"] == "D"]].mean())
    return summary, obs, p_perm, sep, score


# --------------------------------------------------- 3 & 4. classification
def classify_all(logx, st, k=1.0):
    rows = {}
    for unit in ("replicate", "donor"):
        s = summarise(logx, st, shrink=True, unit=unit)
        for mname, fn in METHODS.items():
            pred = fn(s, k=k) if "Envelope" in mname else fn(s)
            rows[(unit, mname)] = pd.Series(pred, index=logx.index)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 200)

    print("=" * 90)
    print("GSE290979 -- SMA spinal cord organoids, r6-morpholino rescue")
    print("=" * 90)

    logx_m, counts, st_m, sf = build("meta")
    logx_l, _, st_l, _ = build("lib")
    assert (logx_m.columns == logx_l.columns).all()

    print(f"\n{logx_m.shape[0]} genes x {logx_m.shape[1]} samples after "
          f"filtering")

    # ---- 1
    print("\n" + "-" * 90)
    print("1. Disease signature: healthy vs untreated SMA "
          "(does not involve disputed samples)")
    print("-" * 90)
    rows = [de_counts(logx_m, st_m, u) for u in ("replicate", "donor")]
    rows += [{**de_counts(logx_m, st_m, u, lfc=1.0), "extra": "|lfc|>1"}
             for u in ("replicate", "donor")]
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n  Faravelli et al. report 666 up / 463 down for this contrast.")
    print("  The replicate-level row is the comparable analysis; the "
          "donor-level\n  row is what the same data support once the three "
          "control lines and two\n  SMA lines are treated as the experimental "
          "units.")

    # ---- 2
    print("\n" + "-" * 90)
    print("2. Can the treated/scramble conflict be resolved from the data?")
    print("-" * 90)
    summary, obs, p_perm, sep, score = resolve_labels(logx_m, st_m)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print(f"\n  healthy - untreated separation on this axis : {sep:+.4f}")
    print(f"  disputed A - disputed B (paired within donor): {obs:+.4f}")
    print(f"  permutation p                               : {p_perm:.4f}")
    frac = abs(obs) / abs(sep) if sep else np.nan
    print(f"  |A-B| as a fraction of the disease separation: {frac:.3f}")

    # ---- 3
    print("\n" + "-" * 90)
    print("3. Sensitivity of the rescue calls to the annotation conflict")
    print("-" * 90)
    cm = classify_all(logx_m, st_m)
    cl = classify_all(logx_l, st_l)
    rows = []
    for col in cm.columns:
        a, b = cm[col], cl[col]
        called = (a != "Indeterminate") | (b != "Indeterminate")
        agree = (a == b)
        rows.append(dict(unit=col[0], method=col[1],
                         n_called_either=int(called.sum()),
                         agreement_all=float(agree.mean()),
                         agreement_among_called=float(agree[called].mean())
                         if called.any() else np.nan))
    agree_df = pd.DataFrame(rows)
    agree_df.to_csv(TABDIR / "sma_label_swap_agreement.csv", index=False)
    print(agree_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- 4
    print("\n" + "-" * 90)
    print("4. Rescue classification of GSE290979 (title/characteristics "
          "labelling)")
    print("-" * 90)
    tab = pd.concat([cm[c].value_counts().rename(c) for c in cm.columns],
                    axis=1).fillna(0).astype(int)
    print(tab.to_string())
    tab.to_csv(TABDIR / "sma_classification_counts.csv")

    print("\n" + "-" * 90)
    print("5. What this design can resolve")
    print("-" * 90)
    for unit in ("replicate", "donor"):
        s = summarise(logx_m, st_m, shrink=True, unit=unit)
        m_min, floor = minimum_certifiable_margin(s)
        print(f"\n  unit={unit:<10} df={s.df_b:7.2f}")
        print(f"    floor on the certifiable margin      : "
              f"{floor:.3f} x sigma_between")
        print(f"    median gene needs a margin of        : "
              f"{np.median(m_min):.3f} x sigma_between")
        for kk in (1.0, 2.0, 3.0):
            print(f"    genes certifiable at k={kk:.0f}            : "
                  f"{int((m_min < kk).sum()):6d} "
                  f"({(m_min < kk).mean()*100:.2f}%)")

    # SMN positive control
    print("\n" + "-" * 90)
    print("6. SMN genes (positive control)")
    print("-" * 90)
    smn = [g for g in logx_m.index if g.upper().startswith("SMN")]
    print(f"  SMN-named genes retained after filtering: {smn}")
    if smn:
        s = summarise(logx_m, st_m, shrink=True, unit="replicate")
        d_est, d_se = s.delta()
        r_est, r_se = s.residual()
        t_est, t_se = s.tau("S")
        ix = {g: i for i, g in enumerate(logx_m.index)}
        rows = []
        for g in smn:
            i = ix[g]
            rows.append(dict(gene=g, delta=d_est[i], residual=r_est[i],
                             tau_vs_scramble=t_est[i],
                             sigma_b=s.sigma_b[i]))
        print(pd.DataFrame(rows).to_string(
            index=False, float_format=lambda v: f"{v:+.4f}"))

    print(f"\nwritten -> {TABDIR}")
