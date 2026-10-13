"""Re-audit of published rescue claims.

For each study we record, from the paper itself: the estimand used, the number
of INDEPENDENT units per arm, the significance threshold, and the headline
rescue figure. We then compute, from the closed forms, what fraction of that
headline figure noise alone would produce at that design -- i.e. the share of
a reported "x% normalised" that is attributable to the two tests disagreeing
by chance rather than to the therapy.

Every field marked `source` is quoted or directly derived from the publication;
nothing here is inferred from data we do not have.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from config import TABDIR
from theory import (conditional_false_normalisation_rate,
                    false_normalisation_rate, shared_arm_correlation)


@dataclass
class Study:
    key: str
    label: str
    disorder: str
    intervention: str
    estimand: str
    n_H: int | None
    n_D: int | None
    n_T: int | None
    unit: str                 # what the n counts
    threshold: str
    crit: float               # critical value on the standardised scale
    headline: str
    reported_rescued_pct: float | None
    deposited: str
    notes: str = ""


# Critical values. An unadjusted two-sided 0.05 test has crit 1.96. A BH-FDR
# analysis has no single critical value; we use 3.0 as a representative
# standardised threshold for an FDR-controlled list of a few thousand genes,
# and report sensitivity across 1.96-3.5 in the sweep below.
C_NOMINAL = float(stats.norm.isf(0.025))
C_FDRISH = 3.0

STUDIES = [
    Study(
        key="xlmtm",
        label="Dupont et al. 2019 (XLMTM dogs)",
        disorder="X-linked myotubular myopathy",
        intervention="AAV8-cMTM1 gene replacement",
        estimand="significance (Venn)",
        n_H=2, n_D=3, n_T=2,
        unit="animals",
        threshold="unadjusted p<0.05 and FC>2",
        crit=C_NOMINAL,
        headline="52.1% / 42.7% of DE genes 'Rescued' (Biceps / Vastus) "
                 "at therapeutic dose; 6.1% / 7.5% at sub-therapeutic dose",
        reported_rescued_pct=52.1,
        deposited="counts not deposited in a public repository",
        notes="'Rescued genes were defined as the XLMTM-associated DE genes "
              "that were no longer significantly different from healthy "
              "controls in rAAV-treated dogs.' Group sizes confirmed from the "
              "analysis code printed in the paper (columns 1,7 / 4,8,10 / "
              "12,13). Dogs were not age-matched because of premature death "
              "in the untreated and low-dose arms. No multiple-testing "
              "correction.",
    ),
    Study(
        key="rett",
        label="Gogliotti et al. 2022 (Mecp2+/-, VU595)",
        disorder="Rett syndrome",
        intervention="M1 PAM VU0453595, 30 min post-dose",
        estimand="significance (Venn)",
        n_H=None, n_D=None, n_T=None,
        unit="animals",
        threshold="not stated for the RNA-seq",
        crit=C_NOMINAL,
        headline="64.6% (brainstem) and 84.1% (hippocampus) of disrupted "
                 "genes 'normalized'",
        reported_rescued_pct=64.6,
        deposited="no accession; RNA-seq methods defer to a prior paper",
        notes="'A total of 2,141 genes were significantly disrupted ... "
              "1,384 (64.6%) was normalized, while 757 remained disrupted.' "
              "The paper reports N for every other experiment (autopsy "
              "N=40/12, Western N=5/group, behaviour N=13/11 and N=15/22) but "
              "states no N for the RNA-seq. The authors describe MeCP2 loss "
              "as causing 'a broad, but modest disruption of global gene "
              "expression' -- the small-effect regime where the artifact is "
              "largest.",
    ),
    Study(
        key="sma",
        label="Faravelli et al. 2025 (SMA organoids)",
        disorder="Spinal muscular atrophy",
        intervention="r6-morpholino (MO-10-34) vs scramble",
        estimand="splicing-level; gene-level counts deposited",
        n_H=3, n_D=2, n_T=2,
        unit="donor lines",
        threshold="BH FDR<0.05",
        crit=C_FDRISH,
        headline="restored isoforms in 98 genes; 2,614 splicing events "
                 "modified by treatment",
        reported_rescued_pct=None,
        deposited="GSE290979 (counts); SRA PRJNA1231113",
        notes="9/6/8/8 libraries from 3 control and 2 SMA lines. Treated and "
              "scramble arms are transposed between the GEO sample titles and "
              "the library names (this work). Analysed here at both the "
              "library and the donor-line level.",
    ),
]


def audit_row(s: Study, delta_grid=(0.5, 1.0, 1.5, 2.0, 3.0)):
    row = {
        "study": s.label,
        "disorder": s.disorder,
        "estimand": s.estimand,
        "unit": s.unit,
        "n_H": s.n_H, "n_D": s.n_D, "n_T": s.n_T,
        "threshold": s.threshold,
        "reported": s.headline,
        "deposited": s.deposited,
    }
    if None in (s.n_H, s.n_D, s.n_T):
        row["corr_delta_tau"] = np.nan
        row["resolution_floor_sd"] = np.nan
        for d in delta_grid:
            row[f"FNR@d={d}"] = np.nan
        return row

    row["corr_delta_tau"] = shared_arm_correlation(s.n_H, s.n_D, s.n_T)
    # narrowest certifiable envelope, in healthy between-unit SDs
    df = s.n_H + s.n_D + s.n_T - 3
    tc = stats.t.ppf(0.95, df) if df > 0 else np.inf
    row["resolution_floor_sd"] = tc * np.sqrt(1.0 / s.n_T + 1.0 / s.n_H)
    for d in delta_grid:
        row[f"FNR@d={d}"] = conditional_false_normalisation_rate(
            d, 1.0, s.n_H, s.n_D, s.n_T, crit=s.crit)
    return row


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    delta_grid = (0.5, 1.0, 1.5, 2.0, 3.0)

    print("=" * 100)
    print("RE-AUDIT OF PUBLISHED RESCUE CLAIMS")
    print("=" * 100)

    for s in STUDIES:
        print(f"\n--- {s.label}")
        print(f"    disorder     : {s.disorder}")
        print(f"    intervention : {s.intervention}")
        print(f"    estimand     : {s.estimand}")
        print(f"    units/arm    : "
              f"{'NOT REPORTED' if s.n_H is None else f'{s.n_H} / {s.n_D} / {s.n_T} {s.unit}'}")
        print(f"    threshold    : {s.threshold}")
        print(f"    reported     : {s.headline}")
        print(f"    data         : {s.deposited}")

    rows = [audit_row(s, delta_grid) for s in STUDIES]
    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "published_rescue_audit.csv", index=False)

    print("\n" + "=" * 100)
    print("COMPUTED: share of a reported 'normalised' percentage that noise")
    print("alone produces at the study's own design, if the therapy did")
    print("nothing (conditional on the gene passing the disease filter)")
    print("=" * 100)
    show = df[["study", "n_H", "n_D", "n_T", "corr_delta_tau",
               "resolution_floor_sd"] + [f"FNR@d={d}" for d in delta_grid]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n  FNR@d = P(called 'normalised' | called disease-disrupted, "
          "therapy did nothing),")
    print("  for a gene whose true disease effect is d between-unit SDs.")

    # ---- the XLMTM headline, directly ---------------------------------
    x = [s for s in STUDIES if s.key == "xlmtm"][0]
    print("\n" + "-" * 100)
    print("Worked example: the XLMTM 'Rescued' figure")
    print("-" * 100)
    print(f"\n  reported: {x.reported_rescued_pct}% of DE genes Rescued "
          f"(Biceps, therapeutic dose)")
    print(f"  design  : n = {x.n_H} healthy / {x.n_D} untreated / {x.n_T} "
          f"treated animals, unadjusted p<0.05\n")
    print(f"{'true disease effect (SDs)':>26}{'expected % Rescued':>22}"
          f"{'if therapy did nothing':>24}")
    for d in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        f = conditional_false_normalisation_rate(d, 1.0, x.n_H, x.n_D, x.n_T,
                                                 crit=x.crit)
        print(f"{d:>26.1f}{f*100:>22.1f}{'%':>3}")
    print("\n  A gene with NO true disease effect that entered the DE list as")
    print("  a false positive is called Rescued with probability ~1-alpha =")
    print("  95%, because the second test is simply another coin flip. With")
    print("  an uncorrected threshold the DE list's false-positive content is")
    print("  not controlled, so this channel is not negligible.")

    # ---- sensitivity to the threshold ---------------------------------
    print("\n" + "-" * 100)
    print("Sensitivity: how the critical value changes the picture")
    print("-" * 100)
    print(f"\n{'crit':>6}{'approx test':>16}" +
          "".join(f"{'d=' + str(d):>9}" for d in delta_grid))
    for c, lab in [(1.645, "p<0.10"), (1.96, "p<0.05"), (2.58, "p<0.01"),
                   (3.0, "FDR-ish"), (3.5, "strict FDR")]:
        line = f"{c:>6.2f}{lab:>16}"
        for d in delta_grid:
            line += f"{conditional_false_normalisation_rate(d, 1.0, 2, 3, 2, crit=c)*100:>8.1f}%"
        print(line)
    print("\n  (computed at the XLMTM design, n = 2/3/2)")

    print(f"\nwritten -> {TABDIR / 'published_rescue_audit.csv'}")
