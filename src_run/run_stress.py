"""Two stress tests the main analysis does not cover.

1. Count models. Every test in the paper is a moderated t test on
   log-transformed normalised values, while differential expression is
   usually done with a negative-binomial model (edgeR, DESeq2). Those
   packages are in R, which this analysis does not use; instead a
   negative-binomial generalised linear model is fitted per gene with a
   dispersion estimated by moments and shrunk toward the trend, which is the
   model those packages fit. The constructed experiments are then rescored
   with it: if the floors come out the same, the criterion's behaviour is a
   property of the design rather than of the test.

2. Donor clustering. Where replicates are cultures of the same cell line or
   animals of the same litter, they are not independent, and an analysis
   that treats them as independent understates the noise. The deposited
   series that allow it are rescored at the donor level, and the general
   effect is measured by simulation across a range of intraclass
   correlations.

    python run_stress.py [counts|donor|both]
        -> results/tables/stress_counts.csv, stress_donor.csv,
           stress_donor_real.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats

from calls import RULES
from config import DATA_PROC, RANDOM_SEED, TABDIR
from ebayes import bh_fdr, fit_prior
from run_corpus import prepare, seed_of
from sham2 import auc, split_units

N_DATASETS = 26


# ------------------------------------------------------------ count models
def nb_dispersion(counts, sf, design_groups):
    """Per-gene negative-binomial dispersion by moments, shrunk toward the
    trend against mean expression, in the manner of edgeR."""
    mu = np.array([counts[:, design_groups == g].mean(1)
                   for g in np.unique(design_groups)]).T
    grand = (counts / sf).mean(1)
    var = np.array([counts[:, design_groups == g].var(1, ddof=1)
                    for g in np.unique(design_groups)]).T
    m = np.nanmean(mu, axis=1)
    v = np.nanmean(var, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (v - m) / np.maximum(m ** 2, 1e-8)
    phi = np.clip(phi, 1e-4, 10.0)
    # shrink toward a smooth trend in mean expression (20 bins)
    order = np.argsort(grand)
    trend = np.empty_like(phi)
    bins = np.array_split(order, 20)
    for b in bins:
        trend[b] = np.median(phi[b])
    return 0.4 * phi + 0.6 * trend


def nb_tests(counts, sf, arm, pairs):
    """Wald tests for each requested contrast from a per-gene NB GLM with a
    log link and an offset for library size. Returns p values and the
    fitted group means on the log scale."""
    import statsmodels.api as sm
    groups = np.unique(arm)
    idx = {g: np.where(arm == g)[0] for g in groups}
    phi = nb_dispersion(counts, sf, arm)
    X = np.zeros((counts.shape[1], len(groups)))
    for j, g in enumerate(groups):
        X[idx[g], j] = 1.0
    off = np.log(sf)
    coef = np.full((counts.shape[0], len(groups)), np.nan)
    se = np.full((counts.shape[0], len(groups)), np.nan)
    for i in range(counts.shape[0]):
        y = counts[i]
        try:
            fam = sm.families.NegativeBinomial(alpha=float(phi[i]))
            res = sm.GLM(y, X, family=fam, offset=off).fit()
            coef[i] = res.params
            se[i] = res.bse
        except Exception:                               # noqa: BLE001
            continue
    out = {}
    gi = {g: j for j, g in enumerate(groups)}
    for a, b in pairs:
        d = coef[:, gi[a]] - coef[:, gi[b]]
        s = np.sqrt(se[:, gi[a]] ** 2 + se[:, gi[b]] ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = d / s
        out[(a, b)] = (d, 2 * stats.norm.sf(np.abs(z)))
    return out, coef, gi


def counts_stress(n_datasets=N_DATASETS, max_genes=6000, seed=RANDOM_SEED):
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = list(cur.loc[cur["decision"] == "include", "gse"])
    rows = []
    for gse in keep[:n_datasets]:
        p = DATA_PROC / "ndd_corpus" / f"{gse}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        counts = z["counts"].astype(float)
        arm_all = z["arm"].astype(str)
        lib = counts.sum(0)
        cpm = counts / lib * 1e6
        nH = int((arm_all == "H").sum())
        nD = int((arm_all == "D").sum())
        keep_g = (cpm >= 1).sum(1) >= min(nH, nD)
        counts = counts[keep_g]
        if counts.shape[0] > max_genes:
            sub = np.random.default_rng(seed).choice(
                counts.shape[0], max_genes, replace=False)
            counts = counts[sub]
        sf = lib / lib.mean()
        lx = pd.DataFrame(np.log2(counts / sf + 1),
                          columns=[f"s{i}" for i in range(counts.shape[1])])
        st = pd.DataFrame({"arm": arm_all}, index=lx.columns)
        st["donor"] = st.index
        rng = np.random.default_rng(seed_of(gse) + 77)
        sp = split_units(st, rng)
        if sp is None:
            continue
        H1, H2, D1, D2 = sp
        m = len(H1)
        cols = {c: i for i, c in enumerate(lx.columns)}
        take = lambda v: np.array([cols[c] for c in v])          # noqa: E731
        # one constructed experiment per truth, scored with the NB model
        res = {}
        for truth, T in (("c", H2), ("n", D2)):
            use = np.concatenate([take(H1), take(D1), take(T)])
            labels = np.array(["H"] * m + ["D"] * m + ["T"] * m)
            out, coef, gi = nb_tests(counts[:, use], sf[use], labels,
                                     [("D", "H"), ("T", "H"), ("T", "D")])
            d_h, p_dh = out[("D", "H")]
            t_h, p_th = out[("T", "H")]
            t_d, p_td = out[("T", "D")]
            with np.errstate(divide="ignore", invalid="ignore"):
                rho = -t_d / d_h
            sgn = np.where(d_h >= 0, 1.0, -1.0)
            res[truth] = dict(rho=rho, p_dh=p_dh, p_th=p_th, p_td=p_td,
                              dir_ok=rho > 0, half=rho >= 0.5,
                              venn=p_th >= 0.05,
                              rev=(p_td < 0.05) & (-t_d * sgn > 0))
        sel = res["c"]["p_dh"] < 0.05
        if sel.sum() < 50:
            continue
        row = dict(gse=gse, m=m, n_genes=int(counts.shape[0]),
                   n_p05=int(sel.sum()),
                   auc_nb=auc(res["c"]["rho"][sel], res["n"]["rho"][sel]))
        for rule, key in (("direction", "dir_ok"), ("ratio", "half"),
                          ("venn", "venn"), ("reversal", "rev")):
            row[f"floor_{rule}_nb"] = float(res["n"][key][sel].mean())
            row[f"ceil_{rule}_nb"] = float(res["c"][key][sel].mean())
        rows.append(row)
        print(f"  {gse}: NB AUC {row['auc_nb']:.3f}, "
              f"venn floor {row['floor_venn_nb']:.3f}", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------- donor clustering
def donor_simulation(rho_list=(0.0, 0.2, 0.4, 0.6, 0.8), n_donor=3,
                     per_donor=2, n_genes=20000, seed=RANDOM_SEED):
    """Replicates are cultures of a donor. The analysis treats them as
    independent units; the truth has a donor random effect of intraclass
    correlation rho. What does that do to the floors?"""
    from calls import calls, rates
    rng = np.random.default_rng(seed)
    out = []
    for rho in rho_list:
        n = n_donor * per_donor
        mu = rng.normal(0, 1.0, n_genes) * (rng.random(n_genes) < 0.25)

        def arm(center):
            donor = rng.normal(0, np.sqrt(rho), (n_genes, n_donor))
            resid = rng.normal(0, np.sqrt(1 - rho), (n_genes, n))
            return center[:, None] + np.repeat(donor, per_donor, axis=1) \
                + resid
        H = arm(np.zeros(n_genes))
        D = arm(mu)
        Tc = arm(np.zeros(n_genes))
        Tn = arm(mu)
        df = 2 * (n - 1)
        s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1)
              + ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
        d0, s02 = fit_prior(s2, df)
        s2m, dft = ((d0 * s02 + df * s2) / (d0 + df), df + d0) \
            if np.isfinite(d0) else (np.full_like(s2, s02), 1e6)
        row = dict(icc=rho, n_units=n, n_donors=n_donor)
        for truth, T in (("c", Tc), ("n", Tn)):
            g, r = calls(H.mean(1), D.mean(1), T.mean(1), s2m, dft, n, n, n)
            rr = rates(g, r)
            for rule in RULES:
                row[f"{rule}_{truth}"] = rr[f"p05_{rule}"]
            row[f"n_p05_{truth}"] = rr["n_p05"]
            row[f"n_fdr_{truth}"] = rr["n_fdr05"]
        with np.errstate(divide="ignore", invalid="ignore"):
            rc = (D.mean(1) - Tc.mean(1)) / (D.mean(1) - H.mean(1))
            rn = (D.mean(1) - Tn.mean(1)) / (D.mean(1) - H.mean(1))
        g, _ = calls(H.mean(1), D.mean(1), Tc.mean(1), s2m, dft, n, n, n)
        sel = g["p05"]
        row["auc_p05"] = auc(rc[sel], rn[sel])
        out.append(row)
        print(f"  icc={rho}: venn floor {row['venn_n']:.3f}, "
              f"AUC {row['auc_p05']:.3f}, FDR genes {row['n_fdr_n']:.0f}",
              flush=True)
    return pd.DataFrame(out)


def donor_real():
    """The one deposited treatment series with several cultures per line:
    MECP2 duplication neurons, four patient and four control lines. Compare
    treating cultures as units with averaging to the line."""
    from ndd_datasets import build_frame
    from run_real_controls import load_mds_ineurons
    df, info = load_mds_ineurons()
    # the two untreated cultures of each line: a scramble oligonucleotide and
    # none at all. Treating them as independent units doubles the apparent
    # sample size without adding a donor.
    und = info[info["Treatment"].isin(["Ctrl_ASO", "No_ASO"])]
    arm = {s: ("H" if r.Genotype == "Control" else "D")
           for s, r in und.iterrows() if s in df.columns}
    lx, st = build_frame(df, arm, False, name="mds")
    rows = []

    def de(H, D, label):
        nH, nD = H.shape[1], D.shape[1]
        dfree = nH + nD - 2
        s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1)
              + ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / dfree
        d0, s02 = fit_prior(s2, dfree)
        s2m, dft = ((d0 * s02 + dfree * s2) / (d0 + dfree), dfree + d0) \
            if np.isfinite(d0) else (np.full_like(s2, s02), 1e6)
        p = 2 * stats.t.sf(np.abs(D.mean(1) - H.mean(1))
                           / np.sqrt(s2m * (1 / nH + 1 / nD)), dft)
        return dict(level=label, n_H=nH, n_D=nD,
                    n_p05=int((p < 0.05).sum()),
                    n_fdr05=int((bh_fdr(p) < 0.05).sum()))

    X = lx.to_numpy(float)
    a = (st["arm"] == "H").to_numpy()
    b = (st["arm"] == "D").to_numpy()
    rows.append(de(X[:, a], X[:, b], "cultures as units"))
    lines = und.loc[[c for c in lx.columns], "Cell_line"]
    gen = und.loc[[c for c in lx.columns], "Genotype"]
    cols = {}
    for ln in lines.unique():
        ids = [c for c in lx.columns if lines[c] == ln]
        cols[ln] = lx[ids].mean(axis=1)
    L = pd.DataFrame(cols)
    gl = {ln: gen[[c for c in lx.columns if lines[c] == ln][0]]
          for ln in lines.unique()}
    rows.append(de(L[[c for c in L if gl[c] == "Control"]].to_numpy(),
                   L[[c for c in L if gl[c] == "MDS"]].to_numpy(),
                   "lines as units"))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    if what in ("both", "counts"):
        print("negative-binomial rescoring of the constructed experiments")
        c = counts_stress()
        c.to_csv(TABDIR / "stress_counts.csv", index=False)
        ref = pd.read_csv(TABDIR / "ndd_corpus_results.csv").set_index("gse")
        j = c.set_index("gse").join(
            ref[[f"emp_cr_p05_{r}_n" for r in RULES] + ["emp_ratio"]])
        print("\nfloors: negative binomial against the moderated t test")
        for rule in RULES:
            d = j[f"floor_{rule}_nb"] - j[f"emp_cr_p05_{rule}_n"]
            print(f"  {rule:<10} NB {j[f'floor_{rule}_nb'].median():.3f} "
                  f"vs t {j[f'emp_cr_p05_{rule}_n'].median():.3f} "
                  f"(median difference {d.median():+.3f})")
    if what in ("both", "donor"):
        print("\ndonor clustering, simulated")
        d = donor_simulation()
        d.to_csv(TABDIR / "stress_donor.csv", index=False)
        print("\ndonor clustering, real series")
        r = donor_real()
        r.to_csv(TABDIR / "stress_donor_real.csv", index=False)
        print(r.to_string(index=False))
