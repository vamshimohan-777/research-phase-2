"""Graded partial rescue in real data: the SEQC/MAQC-III titration mixtures.

The SEQC consortium sequenced two reference RNAs, A (Universal Human
Reference RNA, pooled cell lines) and B (Human Brain Reference RNA), and two
mixtures of them, C (three parts A to one part B by total RNA) and D (one to
three), in four or five library replicates per sample at each of several
sites (GEO GSE47774; fetch_seqc.py). Taking A as healthy tissue, B as disease
tissue and a mixture as the treated group gives experiments in which EVERY
gene is partly rescued, by an amount set by the design rather than by a
construction of ours:

  * in linear expression space the mixture is phi A + (1 - phi) B, where phi
    is the share of the mixture's reads that come from A. phi differs from
    3/4 and 1/4 because the two RNAs carry different amounts of mRNA per unit
    of total RNA. It is estimated at each site by regressing the mixture's
    mean profile on those of A and B (robustly, on the log scale), and the
    two mixtures must imply the same mRNA ratio, which tests the model;
  * each gene's expected rescue fraction (D - T) / (D - H), on the analysis
    scale of the paper (log2 of normalised counts plus one), follows from the
    expected profiles of the three groups, normalised as the data are. It is
    near phi for genes with small effects and depends on direction for large
    ones: a gene a hundredfold higher in B than in A stays high in a mixture
    that holds a quarter of B.

Each experiment draws n libraries per group: three to five from one site, or
six from two sites of one platform, three from each. It is read as the
validation experiments of run_eb_validation.py are: the calibrated position
from floors and ceilings predicted from the healthy and disease groups, and
the empirical-Bayes share (t noise) without and with extra treated-group
variance profiled out. The truth recorded is the mean rescue fraction over
genes with a true disease effect of at least one residual SD, and the share
of those genes that recovered at least half of their effect. Refractory
lists are scored against the genes that recovered less than half. As
controls, at each site the treated group is also taken as two further
libraries of A (complete rescue) or of B (none), at two libraries per group,
so that what the readings do with graded rescue can be told apart from what
they do with libraries of one RNA.

The replicates are technical (libraries of one RNA), and brain differs from
cell lines far more than any neurodevelopmental model from its control, so
the benchmark tests how the readings respond to graded rescue when the
information is high, not their precision.

    python run_seqc_mixtures.py [workers]
        -> results/tables/seqc_mixtures.csv   one row per experiment
           results/tables/seqc_mixing.csv     mixing shares by site
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import re                                                    # noqa: E402
import sys                                                   # noqa: E402
from concurrent.futures import ProcessPoolExecutor           # noqa: E402
from functools import lru_cache                              # noqa: E402
from itertools import combinations                           # noqa: E402
from math import comb                                        # noqa: E402

import numpy as np                                           # noqa: E402
import pandas as pd                                          # noqa: E402

from config import TABDIR                                    # noqa: E402
from fetch_seqc import REFGENE, SITES, path                  # noqa: E402

C_EFF = 0.5
RULES = ("direction", "ratio", "venn", "reversal")
N_DRAWS = 10          # experiments per site, mixture and group size
N_PAIR_DRAWS = 3      # per pair of sites and mixture, at six per group
N_CONTROL_DRAWS = 3   # controls per site and truth, at two per group
PARTS_A = {"C": 3.0, "D": 1.0 / 3.0}   # parts of A per part of B
COL = re.compile(r"SEQC_[A-Z]+_[A-Z]+_([A-F])_(\d+)_")


@lru_cache(maxsize=None)
def site_counts(site):
    """Library counts (lanes summed) of samples A to D at one site: RefSeq
    transcripts by libraries, spike-ins dropped."""
    df = pd.read_csv(path(site), sep="\t", index_col=0)
    keys = []
    for c in df.columns:
        m = COL.match(c)
        keys.append(f"{m.group(1)}_{m.group(2)}")
    g = df.T.groupby(keys).sum().T
    g = g[[c for c in g.columns if c[0] in "ABCD"]]
    return g[~g.index.str.startswith("ERCC")]


def features():
    """One transcript per gene. The tables count a read against every
    isoform it is compatible with, so the isoforms of a gene are near
    copies. Curated RefSeq accessions that UCSC's hg19 refGene table maps to
    a gene are kept, and for each gene the one with the most reads (counts
    per million, summed) over the A and B libraries of all sites; the
    mixtures play no part in the choice."""
    ref = pd.read_csv(REFGENE, sep="\t", header=None, usecols=[1, 12],
                      names=["acc", "gene"]).drop_duplicates("acc")
    acc2gene = ref.set_index("acc")["gene"]
    tot = None
    for s in SITES:
        g = site_counts(s)
        ab = g[[c for c in g.columns if c[0] in "AB"]]
        v = (ab / ab.sum(axis=0) * 1e6).sum(axis=1)
        tot = v if tot is None else tot.add(v, fill_value=0.0)
    tot = tot[tot.index.isin(acc2gene.index)]
    best = (pd.DataFrame({"cpm": tot, "gene": acc2gene.reindex(tot.index)})
            .sort_values("cpm", ascending=False, kind="stable")
            .drop_duplicates("gene"))
    return best


def size_factors(mat):
    """Median-of-ratios size factors, exactly as ndd_datasets.build_frame."""
    ok = (mat > 0).all(axis=1)
    if ok.sum() > 100:
        sub = np.log(mat[ok])
        sf = np.exp(np.median(sub - sub.mean(axis=1, keepdims=True), axis=0))
        return sf / np.exp(np.mean(np.log(sf)))
    sf = mat.sum(axis=0)
    return sf / sf.mean()


def mixing(a, b, c):
    """c = alpha a + beta b fitted on the log scale (soft-L1 loss)."""
    from scipy.optimize import least_squares
    ok = (np.minimum(a, b) >= 1.0) & (c > 0)
    r = least_squares(lambda p: np.log(c[ok]) - np.log(p[0] * a[ok] +
                                                        p[1] * b[ok]),
                      x0=[0.5, 0.5], loss="soft_l1", f_scale=0.1,
                      bounds=([1e-6, 1e-6], [10.0, 10.0]))
    return float(r.x[0]), float(r.x[1])


@lru_cache(maxsize=None)
def site_model(site, acc):
    """Counts on the gene features, library sizes, and the site's expected
    profiles in counts per million: A, B and each mixture as
    alpha A + beta B."""
    g = site_counts(site).reindex(list(acc), fill_value=0)
    cnt = g.to_numpy(float)
    cols = np.array(g.columns)
    grp = np.array([c[0] for c in cols])
    cpm = cnt / cnt.sum(axis=0) * 1e6
    prof = {k: cpm[:, grp == k].mean(axis=1) for k in "ABCD"}
    mix = {k: mixing(prof["A"], prof["B"], prof[k]) for k in "CD"}
    return dict(cnt=cnt, cols=cols, grp=grp, prof=prof, mix=mix)


def true_profile(model, group, mixture):
    p = model["prof"]
    if group == "H":
        return p["A"]
    if group == "D":
        return p["B"]
    if mixture in ("A", "B"):        # a control: more libraries of A or B
        return p[mixture]
    al, be = model["mix"][mixture]
    return al * p["A"] + be * p["B"]


def read_experiment(cnt, lib_site, arm, models, mixture, n, seed):
    """Read one experiment and score it against the truth.

    cnt: counts (genes x libraries); lib_site: the site of each library;
    arm: H, D or T for each library."""
    from calls import calls, rates, simulate_rates
    from deconv import npmle
    from ebayes import fit_prior
    from ebrescue import (components, fdp_list, fit_graded, fit_pi,
                          fit_pi_tau, information, posterior,
                          posterior_graded)
    from scipy.stats import spearmanr
    from sham2 import auc

    # the data, filtered and normalised as every experiment in the paper
    cpm = cnt / cnt.sum(axis=0) * 1e6
    keep = (cpm >= 1.0).sum(axis=1) >= n
    x_ = cnt[keep]
    lx = np.log2(x_ / size_factors(x_) + 1.0)
    # the truth: each library's expected profile at its own depth,
    # normalised the same way
    tr = np.stack([true_profile(models[s], a, mixture) for s, a in
                   zip(lib_site, arm)], axis=1) * cnt.sum(axis=0) / 1e6
    tr = tr[keep]
    ltr = np.log2(tr / size_factors(tr) + 1.0)
    A = {a: lx[:, arm == a] for a in "HDT"}
    th, td, tt = (ltr[:, arm == a].mean(axis=1) for a in "HDT")

    df = 2 * (n - 1)
    s2 = (((A["H"] - A["H"].mean(1, keepdims=True)) ** 2).sum(1) +
          ((A["D"] - A["D"].mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2m, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    else:
        s2m, dft = np.full_like(s2, s02), 1e6
    h, d, t = (A[a].mean(axis=1) for a in "HDT")
    sig = np.sqrt(s2m)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_true = (td - tt) / (td - th)
        rho = (d - t) / (d - h)
    dis = (np.abs(td - th) / sig >= 1.0) & np.isfinite(rho_true)
    rec = rho_true >= 0.5                          # recovered at least half

    # calibrated position, as run_eb_validation.py
    grid, w = npmle((d - h) / sig, 2 / n)
    dfe = dft if dft < 1e5 else None
    grid_t, w_t = npmle((d - h) / sig, 2 / n, n_grid=121, df=dfe)
    band = simulate_rates(grid, w, n, n, n, d0, n_genes=30000, seed=seed)
    g, r = calls(h, d, t, s2m, dft, n, n, n)
    obs = rates(g, r)
    sel = g["p05"]
    row = dict(n_genes=int(keep.sum()), n_p05=obs["n_p05"],
               n_fdr05=obs["n_fdr05"], d0=float(d0),
               truth_n=int(dis.sum()),
               truth_mean=float(rho_true[dis].mean()),
               truth_median=float(np.median(rho_true[dis])),
               truth_half=float(rec[dis].mean()),
               truth_mean_p05=float(np.nanmean(rho_true[sel])),
               truth_mean_all=float(np.nanmean(rho_true)),
               ratio_median_p05=float(np.nanmedian(rho[sel])))
    pos = []
    for rule in RULES:
        fl, ce, ob = (band[f"p05_{rule}_n"], band[f"p05_{rule}_c"],
                      obs[f"p05_{rule}"])
        row.update({f"floor_{rule}": fl, f"ceil_{rule}": ce,
                    f"obs_{rule}": ob})
        p_ = ((ob - fl) / (ce - fl) if np.isfinite(ob) and ce - fl > 0.05
              else np.nan)
        row[f"pos_{rule}"] = p_
        pos.append(p_)
    row["position"] = (float(np.nanmean(pos)) if np.isfinite(pos).any()
                       else np.nan)
    row["band"] = float(np.mean([band[f"p05_{u}_c"] - band[f"p05_{u}_n"]
                                 for u in RULES]))

    # empirical-Bayes share, t noise, as run_eb_validation.py
    xs, ys = (d - h) / sig, (t - h) / sig
    comp = components(xs, ys, grid_t, w_t, n, n, n, C_EFF, df=dfe)
    p_hat = fit_pi(comp["L_c"], comp["L_n"])
    post = posterior(comp, p_hat)
    row["pi_eb"] = p_hat
    row["info_eb"] = information(comp["L_c"], comp["L_n"], p_hat)
    p_k, tau2, comp_k = fit_pi_tau(xs, ys, grid_t, w_t, n, n, n, C_EFF,
                                   df=dfe)
    post_k = posterior(comp_k, p_k)
    row["pi_ebk"], row["tau_ebk"] = p_k, tau2 * n

    # refractory lists: share of each list that recovered at least half
    for tag, mask in (("eb", fdp_list(post["p_refractory"], 0.10)),
                      ("ebk", fdp_list(post_k["p_refractory"], 0.10)),
                      ("naive", sel & (rho < 0.5))):
        row[f"{tag}_list_n"] = int(mask.sum())
        row[f"{tag}_list_fdp"] = (float(rec[mask].mean()) if mask.any()
                                  else np.nan)
    row["refractory_share_p05"] = float((~rec[sel]).mean())
    # per gene, among disease genes at p < 0.05: does a statistic rank the
    # genes that recovered more above those that recovered less?
    a_, b_ = sel & rec, sel & ~rec
    row["auc_ratio_p05"] = auc(rho[a_], rho[b_])
    row["auc_llr_p05"] = auc(post_k["llr"][a_], post_k["llr"][b_])
    ok = sel & np.isfinite(rho) & np.isfinite(rho_true)
    row["spearman_ratio_p05"] = float(spearmanr(rho[ok], rho_true[ok])[0])

    # graded reading (ebrescue.fit_graded): a distribution of rescue
    # fractions for the experiment and a posterior one for each gene, scored
    # gene by gene against the fraction each gene truly recovered
    fg = fit_graded(xs, ys, grid_t, w_t, n, n, n, df=dfe, c_eff=C_EFF,
                    seed=seed)
    pg = posterior_graded(fg)
    okg = fg["ok"]
    row.update(rho_bar=fg["rho_bar"], share_half=fg["share_half"],
               share_full=fg["share_full"], tau_g=fg["tau"])
    lst = np.zeros(len(xs), bool)
    lst[okg] = fdp_list(pg["p_refractory"], 0.10)
    row["g_list_n"] = int(lst.sum())
    row["g_list_fdp"] = float(rec[lst].mean()) if lst.any() else np.nan
    dd = dis[okg] & sel[okg]
    rt = np.clip(rho_true[okg][dd], 0.0, 1.0)
    raw = np.clip(rho[okg][dd], 0.0, 1.0)
    pm = pg["rho_mean"][dd]
    if dd.sum() >= 30:
        row["gene_n"] = int(dd.sum())
        row["gene_r_post"] = float(np.corrcoef(pm, rt)[0, 1])
        row["gene_r_raw"] = float(np.corrcoef(raw, rt)[0, 1])
        row["gene_mae_post"] = float(np.abs(pm - rt).mean())
        row["gene_mae_raw"] = float(np.abs(raw - rt).mean())
        row["gene_cov90"] = float(((pg["rho_lo"][dd] <= rt + 1e-9) &
                                   (rt <= pg["rho_hi"][dd] + 1e-9)).mean())
        row["gene_width90"] = float(np.median(pg["rho_hi"][dd] -
                                              pg["rho_lo"][dd]))
    return row


def draws(rng, pools, n, k):
    """Up to k distinct draws of n libraries from each pool (all of them
    when there are fewer than k)."""
    total = 1
    for p in pools:
        total *= comb(len(p), n)
    out, seen = [], set()
    while len(out) < min(k, total):
        pick = tuple(tuple(sorted(rng.choice(p, n, replace=False)))
                     for p in pools)
        if pick not in seen:
            seen.add(pick)
            out.append(pick)
    return out


def assemble(models, pick):
    """Counts of one experiment. pick: (group, site, libraries) blocks."""
    blocks, lib_site, arm = [], [], []
    for a, s, libs in pick:
        m = models[s]
        cols = list(m["cols"])
        blocks.append(m["cnt"][:, [cols.index(c) for c in libs]])
        lib_site += [s] * len(libs)
        arm += [a] * len(libs)
    return np.hstack(blocks), lib_site, np.array(arm)


def run_job(job):
    """All experiments of one site (three to five libraries per group, and
    the controls at two) or of one pair of sites (six per group, three from
    each)."""
    sites, acc = job
    models = {s: site_model(s, acc) for s in sites}
    rows, mix_rows = [], []
    seed0 = 1000 + 37 * SITES.index(sites[0]) + (
        0 if len(sites) == 1 else 7 * SITES.index(sites[1]))
    rng = np.random.default_rng(seed0)
    pool = {(s, k): models[s]["cols"][models[s]["grp"] == k]
            for s in sites for k in "ABCD"}
    plan = []                                  # (mixture, n, pick)
    for mixture in "CD":
        if len(sites) == 1:
            s = sites[0]
            pools = [pool[(s, k)] for k in ("A", "B", mixture)]
            for n in range(3, min(len(p) for p in pools) + 1):
                plan += [(mixture, n, list(zip("HDT", [s] * 3, dr)))
                         for dr in draws(rng, pools, n, N_DRAWS)]
        else:
            for _ in range(N_PAIR_DRAWS):
                plan.append((mixture, 6, [
                    (a, s, tuple(rng.choice(pool[(s, k)], 3, replace=False)))
                    for a, k in zip("HDT", ("A", "B", mixture))
                    for s in sites]))
    if len(sites) == 1:
        s = sites[0]
        m = models[s]
        row = dict(site=s, n_genes=len(acc))
        for k in "CD":
            al, be = m["mix"][k]
            phi = al / (al + be)
            row.update({f"alpha_{k}": al, f"beta_{k}": be, f"phi_{k}": phi,
                        f"mrna_ratio_{k}": phi / (1 - phi) / PARTS_A[k]})
        for k in "ABCD":
            row[f"libraries_{k}"] = int((m["grp"] == k).sum())
        mix_rows.append(row)
        # controls at two libraries per group: the treated group is two
        # further libraries of A (complete rescue) or of B (none), so that
        # extra treated-group variance there cannot come from graded rescue
        for truth in "AB":
            for _ in range(N_CONTROL_DRAWS):
                a = rng.choice(pool[(s, "A")], 4 if truth == "A" else 2,
                               replace=False)
                b = rng.choice(pool[(s, "B")], 4 if truth == "B" else 2,
                               replace=False)
                t = a[2:] if truth == "A" else b[2:]
                plan.append((truth, 2, [("H", s, tuple(a[:2])),
                                        ("D", s, tuple(b[:2])),
                                        ("T", s, tuple(t))]))
    for i, (mixture, n, pick) in enumerate(plan):
        cnt, lib_site, arm = assemble(models, pick)
        r = read_experiment(cnt, lib_site, arm, models, mixture, n,
                            seed0 + i)
        phi = (float(np.mean([models[s]["mix"][mixture][0] /
                              sum(models[s]["mix"][mixture])
                              for s in sites]))
               if mixture in "CD" else float(mixture == "A"))
        rows.append(dict(design=("control" if mixture in "AB" else
                                 "one site" if len(sites) == 1
                                 else "two sites"),
                         platform=sites[0][:3], sites="+".join(sites),
                         mixture=mixture, n=n, draw=i,
                         libraries=";".join(f"{a}:{s}:" + "|".join(libs)
                                            for a, s, libs in pick),
                         phi=phi, **r))
    return rows, mix_rows


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    feat = features()
    acc = tuple(feat.index)
    print(f"{len(acc)} genes, one transcript each", flush=True)
    jobs = [((s,), acc) for s in SITES]
    for plat in ("ILM", "LIF"):
        ps = [s for s in SITES if s.startswith(plat)]
        jobs += [((a, b), acc) for a, b in combinations(ps, 2)]
    rows, mix_rows = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, mr in ex.map(run_job, jobs):
            rows.extend(r)
            mix_rows.extend(mr)
            if r:
                print(f"  {r[0]['sites']:<16} {len(r)} experiments",
                      flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(TABDIR / "seqc_mixtures.csv", index=False)
    mx = pd.DataFrame(mix_rows)
    mx.to_csv(TABDIR / "seqc_mixing.csv", index=False)
    pd.set_option("display.width", 220)
    print(mx.round(3).to_string(index=False))
    d["err_pos"] = d["position"] - d["truth_mean"]
    d["err_eb"] = d["pi_eb"] - d["truth_mean"]
    d["err_ebk"] = d["pi_ebk"] - d["truth_mean"]
    print(d.groupby(["mixture", "platform", "n"])[
        ["truth_mean", "truth_half", "position", "pi_eb", "pi_ebk",
         "tau_ebk", "ratio_median_p05"]].median().round(3))
    print(d.groupby("mixture")[["err_pos", "err_eb", "err_ebk"]]
          .agg(["median", lambda e: e.abs().mean()]).round(3))
    print(d.groupby("mixture")[["eb_list_fdp", "ebk_list_fdp",
                                "naive_list_fdp", "ebk_list_n",
                                "naive_list_n"]].median().round(3))
    print(f"written -> {TABDIR / 'seqc_mixtures.csv'}")
