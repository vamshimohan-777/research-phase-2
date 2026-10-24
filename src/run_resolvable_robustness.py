"""Uncertainty and sensitivity of the resolvable fractions (amendment 1, N5).

For the 26 NDD datasets, library and unit analyses (run_units.py):
  (a) percentile bootstrap CIs, samples (or units) resampled within groups
      with replacement, B = 200, the whole estimate recomputed each time.
      With 3-6 samples per group, resampling with replacement shrinks the
      within-group variance (duplicated samples), so the registered
      bootstrap is biased towards resolvability; a parametric bootstrap from
      the fitted effect distribution (effects drawn from it, noise at the
      dataset's design, the distribution re-estimated) is reported beside it
      and labelled as not pre-specified.
  (b) a smooth unimodal prior: ashr's scale mixture of normals at zero
      (ash_fit.R), fitted to the same standardised effects with their known
      sampling SD, in place of the NPMLE;
  (c) the resolvability standard at AUC 0.75 and 0.85 as well as 0.80.
(b) and (c) are also applied to the large cohorts (run_large_cohorts.py).
The H3 contrast is repeated under (b) and (c).

    python run_resolvable_robustness.py [workers]
        -> results/tables/v10_resolvable_robustness.csv
           results/tables/v10_resolvable_robustness_h3.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import subprocess                                             # noqa: E402
import sys                                                    # noqa: E402
from concurrent.futures import ProcessPoolExecutor            # noqa: E402
from pathlib import Path                                      # noqa: E402

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
from scipy import stats                                       # noqa: E402

from config import DATA_PROC, RANDOM_SEED, TABDIR             # noqa: E402

NS = (3, 6, 12)
B = 200            # registered bootstrap
B_PAR = 100        # parametric bootstrap (not pre-specified)
AUCS = (0.75, 0.80, 0.85)
RSCRIPT = r"C:\Users\kasiv\AppData\Local\Programs\R\R-4.6.1\bin\Rscript.exe"
WORK = DATA_PROC / "v10_ash"
SEED = RANDOM_SEED + 81


def _res(grid, w, auc=0.80):
    from theory import resolvable_fraction
    return {n: resolvable_fraction(grid, w, n, auc) for n in NS}


def _arms(gse):
    """Library-level and (when sufficient) unit-level H and D matrices."""
    from run_corpus import prepare
    ann = pd.read_csv(TABDIR / "v10_unit_annotation.csv")
    summ = pd.read_csv(TABDIR / "v10_unit_summary.csv").set_index("gse")
    path = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
    z = np.load(path, allow_pickle=False)
    gsms = list(z["cols"].astype(str))
    lx, st, _, _ = prepare(path)
    X = lx.to_numpy(float)
    arm = st["arm"].to_numpy()
    out = {"library": (X[:, arm == "H"], X[:, arm == "D"])}
    if summ.loc[gse, "sufficient"]:
        a = ann[ann["gse"] == gse].set_index("gsm").loc[gsms]
        units = a["unit"].to_numpy()
        uniq = pd.unique(units)
        U = np.column_stack([X[:, units == u].mean(1) for u in uniq])
        ua = np.array([u.split(":")[0] for u in uniq])
        out["unit"] = (U[:, ua == "H"], U[:, ua == "D"])
    return out


def one(gse):
    from deconv import npmle
    from run_units import two_group
    rng = np.random.default_rng(SEED + int(gse[3:]) % 100000)
    rows = []
    for analysis, (H, D) in _arms(gse).items():
        x, v, df = two_group(H, D)
        grid, w = npmle(x, v)
        row = dict(gse=gse, analysis=analysis, n_H=H.shape[1], n_D=D.shape[1])
        for auc in AUCS:
            for n, r in _res(grid, w, auc).items():
                row[f"res{n}_auc{int(auc * 100)}"] = r
        # (a) registered bootstrap: samples resampled within groups
        boot = {n: [] for n in NS}
        for _ in range(B):
            hb = H[:, rng.integers(0, H.shape[1], H.shape[1])]
            db = D[:, rng.integers(0, D.shape[1], D.shape[1])]
            xb, vb, _ = two_group(hb, db)
            ok = np.isfinite(xb)
            gb, wb = npmle(xb[ok], vb)
            for n, r in _res(gb, wb).items():
                boot[n].append(r)
        # parametric bootstrap (not pre-specified): effects from the fitted
        # distribution, noise at the design, distribution re-estimated
        pboot = {n: [] for n in NS}
        for _ in range(B_PAR):
            mu = rng.choice(grid, size=len(x), p=w / w.sum())
            noise = rng.standard_normal(len(x)) * np.sqrt(v)
            if np.isfinite(df):
                noise *= np.sqrt(df / rng.chisquare(df, len(x)))
            gp, wp = npmle(mu + noise, v)
            for n, r in _res(gp, wp).items():
                pboot[n].append(r)
        for n in NS:
            row[f"res{n}_boot_lo"] = float(np.quantile(boot[n], 0.025))
            row[f"res{n}_boot_hi"] = float(np.quantile(boot[n], 0.975))
            row[f"res{n}_pboot_lo"] = float(np.quantile(pboot[n], 0.025))
            row[f"res{n}_pboot_hi"] = float(np.quantile(pboot[n], 0.975))
        # (b) inputs for ashr
        WORK.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(x=x, se=np.sqrt(v), df=df if np.isfinite(df)
                          else 1e6)).to_csv(WORK / f"{gse}_{analysis}.csv",
                                            index=False)
        rows.append(row)
    return rows


def cohorts():
    """(b) inputs and (c) values for the large cohorts."""
    import run_large_cohorts as rlc
    from deconv import npmle
    kept = []

    def capture(d, v, **key):
        d = d[np.isfinite(d)]
        kept.append((d, v, key))
        return dict(**key)
    rlc.summarise = capture
    rlc.parikshak()
    rlc.gandal()
    rows = []
    for d, v, key in kept:
        grid, w = npmle(d, v)
        ident = (f"{key['cohort'].split()[0]}_{key['contrast']}_"
                 f"{key['units']}_{key['tissue']}").replace(" ", "")
        ident = "".join(ch for ch in ident if ch.isalnum() or ch in "_-")
        row = dict(gse=ident, analysis="cohort", **{k: key[k] for k in
                                                    ("cohort", "contrast",
                                                     "units", "tissue")})
        for auc in AUCS:
            for n, r in _res(grid, w, auc).items():
                row[f"res{n}_auc{int(auc * 100)}"] = r
        pd.DataFrame(dict(x=d, se=np.sqrt(v), df=1e6)).to_csv(
            WORK / f"{ident}_cohort.csv", index=False)
        rows.append(row)
    return rows


def ash_res(ident):
    from theory import resolvable_effect
    g = pd.read_csv(WORK / f"{ident}_g.csv")
    out = {}
    for n in NS:
        e = resolvable_effect(n)
        sd = g["sd"].to_numpy()
        tail = np.where(sd > 0, 2 * stats.norm.sf(e / np.where(sd > 0, sd, 1)),
                        0.0)
        out[f"res{n}_ash"] = float((g["pi"].to_numpy() * tail).sum())
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    summ = pd.read_csv(TABDIR / "v10_unit_summary.csv")
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(one, list(summ["gse"])):
            rows.extend(r)
            print(f"  {r[0]['gse']}", flush=True)
    rows += cohorts()
    subprocess.run([RSCRIPT, str(Path(__file__).with_name("ash_fit.R")),
                    str(WORK)], check=True)
    d = pd.DataFrame(rows)
    for i, r in d.iterrows():
        for k, v in ash_res(f"{r['gse']}_{r['analysis']}").items():
            d.loc[i, k] = v
    cat = pd.read_csv(TABDIR / "v3_ndd_categories.csv").set_index("gse")
    d["category"] = d["gse"].map(cat["category"])
    d.to_csv(TABDIR / "v10_resolvable_robustness.csv", index=False)
    # the H3 contrast under each variant (unit analysis, sufficient datasets)
    u = d[d["analysis"] == "unit"]
    out = []
    for col in ["res6_auc80", "res6_auc75", "res6_auc85", "res6_ash"]:
        gen = u.loc[u["category"] == "genetic condition", col]
        idi = u.loc[u["category"] == "idiopathic autism", col]
        out.append(dict(variant=col, genetic_median=float(gen.median()),
                        n_genetic=len(gen),
                        idiopathic_median=float(idi.median()),
                        n_idiopathic=len(idi),
                        p=float(stats.mannwhitneyu(gen, idi).pvalue)))
    H = pd.DataFrame(out)
    H.to_csv(TABDIR / "v10_resolvable_robustness_h3.csv", index=False)
    pd.set_option("display.width", 220)
    print(d[["gse", "analysis", "res6_auc80", "res6_boot_lo", "res6_boot_hi",
             "res6_pboot_lo", "res6_pboot_hi", "res6_ash", "res6_auc75",
             "res6_auc85"]].round(3).to_string(index=False))
    print(H.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
