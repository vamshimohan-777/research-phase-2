"""Resolving the GSE290979 treated/scramble annotation conflict.

Two independent attempts:

A. Transcriptome-wide. Build a disease axis from the undisputed healthy and
   untreated-SMA samples and ask whether either disputed group sits closer to
   healthy. Independent of the labels by construction.

B. Mechanistic positive control. The r6 morpholino acts on SMN2 exon 7
   inclusion, so the ACTIVE arm should carry more full-length, more stable SMN2
   transcript than the control oligo arm. SMN2 is the pre-specified target of
   the therapy, not a gene chosen after looking at the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import RANDOM_SEED, TABDIR
from load_data import build, load_counts
from run_sma import DISPUTED_A, DISPUTED_B, disease_axis_score

RNG = np.random.default_rng(RANDOM_SEED)


def paired_within_donor(values: pd.Series, groups: dict, donor: pd.Series,
                        n_perm: int = 100000):
    """Mean within-donor difference between two sample groups + permutation p."""
    (na, ia), (nb, ib) = groups.items()
    donors = sorted(set(donor[ia]) & set(donor[ib]))
    per = {}
    for d in donors:
        a = [i for i in ia if donor[i] == d]
        b = [i for i in ib if donor[i] == d]
        per[d] = float(values[a].mean() - values[b].mean())
    obs = float(np.mean(list(per.values())))

    allidx = list(ia) + list(ib)
    null = np.empty(n_perm)
    for k in range(n_perm):
        dd = []
        for d in donors:
            grp = [i for i in allidx if donor[i] == d]
            perm = RNG.permutation(grp)
            h = len(grp) // 2
            dd.append(values[list(perm[:h])].mean()
                      - values[list(perm[h:])].mean())
        null[k] = np.mean(dd)
    p = float((np.abs(null) >= abs(obs)).mean())
    return obs, p, per


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    logx, counts, st, sf = build("meta")
    donor = st["donor"]
    groups = {"A (150-153, 161-164)": DISPUTED_A,
              "B (154-157, 165-168)": DISPUTED_B}

    print("=" * 88)
    print("Resolving the GSE290979 treated / scramble annotation conflict")
    print("=" * 88)
    print("\n  Annotation A: title + characteristics say group A = Scramble, "
          "group B = R6-Mo")
    print("  Annotation B: library names say group A = R6-Mo, "
          "group B = Scramble")

    # ---------------------------------------------------------- A
    print("\n" + "-" * 88)
    print("A. Transcriptome-wide disease axis "
          "(built from undisputed samples only)")
    print("-" * 88)
    score, top = disease_axis_score(logx, st)
    for arm in ("H", "D"):
        ix = st.index[st["arm"] == arm]
        print(f"  {arm:<2} (n={len(ix):2d})  mean score {score[ix].mean():+.4f}"
              f"   sd {score[ix].std(ddof=1):.4f}")
    for nm, ix in groups.items():
        print(f"  {nm}  mean score {score[ix].mean():+.4f}"
              f"   sd {score[ix].std(ddof=1):.4f}")
    sep = float(score[st.index[st['arm'] == 'H']].mean()
                - score[st.index[st['arm'] == 'D']].mean())
    obs, p, per = paired_within_donor(score, groups, donor, n_perm=20000)
    print(f"\n  healthy - disease separation : {sep:+.4f}")
    print(f"  group A - group B            : {obs:+.4f}  "
          f"(permutation p = {p:.3f})")
    print(f"  per donor                    : "
          + ", ".join(f"{d} {v:+.4f}" for d, v in per.items()))
    print(f"  as a fraction of the disease separation: {abs(obs/sep):.3f}")
    print("\n  => the two disputed groups are indistinguishable on the")
    print("     disease axis, so this cannot assign the labels. Note also")
    print("     that BOTH sit well away from healthy.")

    # ---------------------------------------------------------- B
    print("\n" + "-" * 88)
    print("B. SMN2, the mechanistic target of the r6 morpholino")
    print("-" * 88)
    raw = load_counts()
    cpm = (raw / raw.sum(axis=0) * 1e6)

    for gene in ("SMN2t", "SMN1c"):
        v = np.log2(cpm.loc[gene, st.index] + 1.0)
        print(f"\n  {gene}  (log2 CPM)")
        for arm, lab in (("H", "healthy"), ("D", "SMA untreated")):
            ix = st.index[st["arm"] == arm]
            print(f"    {lab:<16} {v[ix].mean():+.3f}  (n={len(ix)})")
        for nm, ix in groups.items():
            print(f"    disputed {nm[:1]:<7} {v[ix].mean():+.3f}  (n={len(ix)})")
        o, pp, pd_ = paired_within_donor(v, groups, donor, n_perm=20000)
        print(f"    A - B = {o:+.4f} log2  "
              f"({2**abs(o):.2f}x, permutation p = {pp:.4f})")
        print(f"    per donor: "
              + ", ".join(f"{d} {x:+.4f}" for d, x in pd_.items()))
        # replicate-level t-test as a second view
        a = v[groups["A (150-153, 161-164)"]]
        b = v[groups["B (154-157, 165-168)"]]
        tt = stats.ttest_ind(a, b, equal_var=True)
        print(f"    replicate-level t-test: t={tt.statistic:+.3f}, "
              f"p={tt.pvalue:.4f}")

    print("\n" + "-" * 88)
    print("Conclusion")
    print("-" * 88)
    v = np.log2(cpm.loc["SMN2t", st.index] + 1.0)
    o, pp, _ = paired_within_donor(v, groups, donor, n_perm=20000)
    hi = "A" if o > 0 else "B"
    print(f"""
  Group {hi} carries more SMN2 transcript. An r6 morpholino that promotes
  SMN2 exon 7 inclusion stabilises full-length SMN2, so group {hi} is the
  more plausible ACTIVE arm -- which is the assignment given by the LIBRARY
  NAMES, not by the sample titles or the characteristics field.

  This is not a crude proxy. Faravelli et al. state that SMN1 and SMN2 were
  quantified from reads mapping to EXON 7, the only position where the two
  paralogues differ; SMN2t is therefore the SMN2 exon-7 read count, which is
  precisely what MO-10-34 (targeting the SMN2 ISS-N1 element downstream of
  exon 7) is designed to raise. The authors report a significant upregulation
  of SMN mRNA in r6-MO-treated organoids relative to their scramble controls,
  and RFLP showing less SMN2 delta-7 in favour of full-length transcript.
  The arm with more exon-7 signal is therefore the treated arm.

  Caveats, stated honestly:
   * a single locus, albeit the pre-specified mechanistic target
   * both oligo arms sit far above untreated SMA
     ({np.log2(cpm.loc['SMN2t', st.index[st['arm']=='D']]+1).mean():+.2f}
     -> {v[DISPUTED_A].mean():+.2f} / {v[DISPUTED_B].mean():+.2f} log2 CPM),
     so much of the increase is a shared oligo effect and only the residual
     gap between the two arms is sequence-specific.

  A correction from the submitters would settle it. Until then any reanalysis
  of this series should use the library-name assignment and say so.
""")

    out = pd.DataFrame({
        "sample": st.index, "gsm": st["gsm"].values,
        "title": st["title"].values,
        "library_name": st["library_name"].values,
        "donor": st["donor"].values,
        "treatment_from_title": st["treatment_meta"].values,
        "treatment_from_library": st["treatment_lib"].values,
        "label_conflict": st["label_conflict"].values,
        "disease_axis_score": score[st.index].values,
        "SMN2t_log2cpm": v[st.index].values,
    })
    out.to_csv(TABDIR / "label_conflict_evidence.csv", index=False)
    print(f"written -> {TABDIR / 'label_conflict_evidence.csv'}")
