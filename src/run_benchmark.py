"""Benchmark: can each rescue classifier recover known ground truth?

Factorial over {classifier} x {analysis unit}, so the contribution of the
wrong ERROR UNIT (replicates treated as donors) can be separated from the
contribution of the wrong ESTIMAND (a ratio, or a non-significance test).

Run with no arguments. Writes results/tables/benchmark_*.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import RANDOM_SEED, TABDIR
from estimators import METHODS, minimum_certifiable_margin, summarise
from simulate import (Design, TruthSpec, score, simulate_once,
                      truth_labels_envelope, truth_labels_rho)

N_GENES = 20000
N_REPS = 10
UNITS = ("replicate", "donor")


def run_design(design: Design, spec: TruthSpec, n_reps=N_REPS,
               n_genes=N_GENES, k=1.0, seed0=RANDOM_SEED):
    rows = []
    for rep in range(n_reps):
        logx, st, truth = simulate_once(design, spec, n_genes,
                                        seed0 + rep * 977)
        t_env = truth_labels_envelope(truth, k=k)
        t_rho = truth_labels_rho(truth)
        for unit in UNITS:
            s = summarise(logx, st, shrink=True, unit=unit)
            for mname, fn in METHODS.items():
                pred = fn(s, k=k) if "Envelope" in mname else fn(s)
                for tname, tl in (("envelope", t_env), ("rho-bin", t_rho)):
                    sc = score(pred, tl)
                    sc.update(method=mname, unit=unit, truth=tname, rep=rep,
                              design=design.label(),
                              n_donor_H=design.n_donor_H,
                              n_donor_dis=design.n_donor_dis,
                              df_used=s.df_b)
                    rows.append(sc)
    return pd.DataFrame(rows)


def show(df: pd.DataFrame, truth: str) -> pd.DataFrame:
    sub = df[df["truth"] == truth]
    g = sub.groupby(["unit", "method"]).agg(
        call_rate=("call_rate", "mean"),
        acc=("accuracy_among_calls", "mean"),
        false_restored=("P(call Restored | true Refractory)", "mean"),
        false_refractory=("P(call Refractory | true Restored)", "mean"),
        prec_restored=("precision Restored", "mean"),
        rec_restored=("recall Restored", "mean"),
        prec_refractory=("precision Refractory", "mean"),
        df_used=("df_used", "mean"),
    )
    return g


if __name__ == "__main__":
    spec = TruthSpec()
    real = Design()

    print("=" * 96)
    print("BENCHMARK 1 -- the GSE290979 design: "
          "3 control lines x3, 2 SMA lines x(3 untreated, 4 treated, 4 scramble)")
    print(f"  {N_REPS} simulated experiments x {N_GENES} genes, "
          "truth known by construction")
    print("=" * 96)
    df = run_design(real, spec)
    df.to_csv(TABDIR / "benchmark_real_design_raw.csv", index=False)

    for truth in ("rho-bin", "envelope"):
        note = ("each method judged on the percent-normalisation taxonomy it "
                "targets" if truth == "rho-bin"
                else "healthy-envelope taxonomy")
        print(f"\n--- ground truth: {truth}  ({note})")
        g = show(df, truth)
        print(g.to_string(float_format=lambda v: f"{v:.3f}"))
        g.to_csv(TABDIR / f"benchmark_real_design_{truth}.csv")

    print("\n" + "=" * 96)
    print("BENCHMARK 2 -- donor sweep: how many independent lines are needed?")
    print("=" * 96)
    rows = []
    for nd in (2, 3, 4, 6, 10, 16):
        d = Design(n_donor_H=nd, n_donor_dis=nd)
        sub = run_design(d, spec, n_reps=5)
        sub["n_donor"] = nd
        rows.append(sub)
    sweep = pd.concat(rows, ignore_index=True)
    sweep.to_csv(TABDIR / "benchmark_donor_sweep_raw.csv", index=False)

    def safe(name: str) -> str:
        bad = '<>:"/\\|?*'
        return "".join("_" if c in bad else c for c in name).replace(" ", "_")

    for metric, lab in [("P(call Restored | true Refractory)",
                         "P(call Restored | truly Refractory)  [the key error]"),
                        ("accuracy_among_calls", "accuracy among calls"),
                        ("call_rate", "call rate (1 - abstention)"),
                        ("precision Restored", "precision of Restored calls")]:
        print(f"\n--- envelope truth --- {lab}")
        piv = (sweep[sweep["truth"] == "envelope"]
               .pivot_table(index="n_donor", columns=["unit", "method"],
                            values=metric, aggfunc="mean"))
        print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
        piv.to_csv(TABDIR / f"benchmark_donor_sweep_{safe(metric)[:40]}.csv")

    # ---- what margin can each design certify at all? -----------------
    print("\n" + "=" * 96)
    print("BENCHMARK 3 -- design resolution: the narrowest healthy envelope")
    print("              that can ever be certified, in units of the healthy")
    print("              between-donor sd")
    print("=" * 96)
    rows = []
    for nd in (2, 3, 4, 6, 10, 16, 25):
        d = Design(n_donor_H=nd, n_donor_dis=nd)
        logx, st, truth = simulate_once(d, spec, 8000, RANDOM_SEED + 5)
        for unit in UNITS:
            s = summarise(logx, st, shrink=True, unit=unit)
            m_min, floor = minimum_certifiable_margin(s)
            rows.append(dict(n_donor=nd, unit=unit, df=s.df_b,
                             floor_k=floor,
                             median_m_min=float(np.median(m_min)),
                             q25=float(np.quantile(m_min, 0.25)),
                             frac_certifiable_at_k1=float((m_min < 1.0).mean()),
                             frac_certifiable_at_k2=float((m_min < 2.0).mean())))
    res = pd.DataFrame(rows)
    res.to_csv(TABDIR / "design_resolution.csv", index=False)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print(f"\nwritten -> {TABDIR}")
