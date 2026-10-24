"""Fresh clone and line controls (analysis plan v10, section 3.6; A7; H6).

Version 9's labelled experiments split libraries. In datasets with several
libraries per clone, line or donor, the held-out treated arm therefore
shared its units with the reference arms. Here the units themselves are
split (ndd_units.py), for every in vitro dataset of the human corpus with
at least two independent units per group:
- the reference arms H and D use one set of clones, lines or donors;
- the treated arm is the libraries of held-out units of one genotype.
  Healthy units give a truth of complete rescue (rho = 1); disease units give
  a truth of no rescue (rho = 0).

In GSE135131 each line carries both genotypes, so lines are held out whole.
Each dataset gets up to 8 distinct unit splits. Each control is read with the
frozen model and rules:
- rescue_lik.table gives the graded model, tau and the band;
- fit rule from v10_fit_rule.json; power rule band >= 0.25;
- the 95% interval of run_selective, from labelled experiments of other
  datasets that pass the fit rule.

Version 9's claim is supported if the fit rule abstains on at least 80% of
these controls and answered intervals cover the truth in at least 90%.

    python run_clone_controls.py read [workers]  -> v10_clone_controls_raw.csv
    python run_clone_controls.py summarise       -> v10_clone_controls.csv
                                                    v10_clone_controls_summary.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json                                                   # noqa: E402
import sys                                                    # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

from config import DATA_PROC, TABDIR                          # noqa: E402

N_SPLITS = 8
SHARED_LINES = {"GSE135131"}       # both genotypes in every line
POWER_BAND = 0.25


def eligible():
    summ = pd.read_csv(TABDIR / "v10_unit_summary.csv")
    corpus = pd.read_csv(TABDIR / "v3_ndd_corpus.csv").set_index("gse")
    in_vitro = ~corpus["model"].str.contains("post-mortem")
    ok = summ[(summ["units_H"] >= 2) & (summ["units_D"] >= 2) &
              summ["gse"].map(in_vitro).fillna(False)]
    return list(ok["gse"])


def partitions(gse, units, arm, rng):
    """Up to N_SPLITS distinct choices of held-out units (one set per arm,
    or one set of lines for both arms)."""
    out, seen = [], set()
    if gse in SHARED_LINES:
        line = np.array([u.split(":")[1].split("_")[0] for u in units])
        pool = sorted(set(line))
        for _ in range(500):
            held = tuple(sorted(rng.choice(pool, len(pool) // 2,
                                           replace=False)))
            if held not in seen:
                seen.add(held)
                out.append(np.isin(line, held))
            if len(out) == N_SPLITS:
                break
        return out
    uH = sorted(set(units[arm == "H"]))
    uD = sorted(set(units[arm == "D"]))
    for _ in range(500):
        hH = tuple(sorted(rng.choice(uH, len(uH) // 2, replace=False)))
        hD = tuple(sorted(rng.choice(uD, len(uD) // 2, replace=False)))
        if (hH, hD) not in seen:
            seen.add((hH, hD))
            out.append(np.isin(units, hH + hD))
        if len(out) == N_SPLITS:
            break
    return out


def one(gse):
    from rescue_lik import table
    from run_corpus import prepare, seed_of
    path = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
    z = np.load(path, allow_pickle=False)
    gsms = list(z["cols"].astype(str))
    ann = pd.read_csv(TABDIR / "v10_unit_annotation.csv")
    a = ann[ann["gse"] == gse].set_index("gsm").loc[gsms]
    units = a["unit"].to_numpy().astype(str)
    arm = a["arm"].to_numpy().astype(str)
    lx, st, _, _ = prepare(path)
    X = lx.to_numpy(float)
    rng = np.random.default_rng(seed_of(gse) + 60011)
    rows = []
    for k, held in enumerate(partitions(gse, units, arm, rng)):
        H = X[:, (arm == "H") & ~held]
        D = X[:, (arm == "D") & ~held]
        for truth, t_arm in ((1.0, "H"), (0.0, "D")):
            T = X[:, (arm == t_arm) & held]
            tab = table(H, D, T, seed=seed_of(gse) + 100 * k, with_band=True)
            rows.append(dict(
                gse=gse, split=k, truth=truth,
                units_H=len(set(units[(arm == "H") & ~held])),
                units_D=len(set(units[(arm == "D") & ~held])),
                units_T=len(set(units[(arm == t_arm) & held])),
                **{q: v for q, v in tab.items()
                   if not isinstance(v, np.ndarray)}))
    return rows


def summarise():
    from run_selective import interval, validation_frame
    rule = json.loads((TABDIR / "v10_fit_rule.json").read_text())
    tau_star = float(rule["threshold"])
    d = pd.read_csv(TABDIR / "v10_clone_controls_raw.csv")
    pool = validation_frame()
    pool_fit = pool[pool["tau_g"] <= tau_star]
    d["fit_ok"] = d["tau"] <= tau_star
    d["power_ok"] = d["band"] >= POWER_BAND
    d["answered"] = d["fit_ok"] & d["power_ok"]
    lo, hi = [], []
    for _, r in d.iterrows():
        a, b = interval(r["rho_bar"], r["band"],
                        pool_fit[pool_fit["gse"] != r["gse"]], "err_rho_bar")
        lo.append(a)
        hi.append(b)
    d["lo"], d["hi"] = lo, hi
    d["covered"] = (d["lo"] <= d["truth"]) & (d["truth"] <= d["hi"])
    d.to_csv(TABDIR / "v10_clone_controls.csv", index=False)
    rows = []
    for scope, s in [("all", d)] + [(f"truth={t:g}", x)
                                    for t, x in d.groupby("truth")] + \
            [(f"gse={g}", x) for g, x in d.groupby("gse")]:
        ans = s[s["answered"]]
        rows.append(dict(scope=scope, controls=len(s),
                         datasets=s["gse"].nunique(),
                         fit_abstain=float((~s["fit_ok"]).mean()),
                         power_abstain=float((~s["power_ok"]).mean()),
                         answered=len(ans),
                         coverage_answered=(float(ans["covered"].mean())
                                            if len(ans) else np.nan),
                         median_tau=float(s["tau"].median()),
                         median_err=float((s["rho_bar"] - s["truth"])
                                          .median())))
    out = pd.DataFrame(rows)
    # dataset-level view, so that large datasets do not dominate
    by = d.groupby("gse").agg(abstain=("fit_ok", lambda v: 1 - v.mean()))
    out["fit_abstain_dataset_median"] = float(by["abstain"].median())
    out["tau_star"] = tau_star
    out.to_csv(TABDIR / "v10_clone_controls_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    s = out.iloc[0]
    print(f"H6: fit rule abstains on {s['fit_abstain']:.0%} (criterion >= 80%);"
          f" answered coverage {s['coverage_answered']:.0%} of "
          f"{int(s['answered'])} (criterion >= 90%)")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        jobs = eligible()
        print(f"{len(jobs)} in vitro datasets with at least 2 units per group:"
              f" {', '.join(jobs)}", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(one, jobs):
                rows.extend(r)
                if r:
                    print(f"  {r[0]['gse']}: {len(r)} controls", flush=True)
        pd.DataFrame(rows).to_csv(TABDIR / "v10_clone_controls_raw.csv",
                                  index=False)
    else:
        summarise()
