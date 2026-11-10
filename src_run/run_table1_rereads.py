"""The Table 1 studies read against their own floors, where data allow.

Two of the five studies quoted in Table 1 deposited counts in GEO and are
part of the treatment cohort (Syngap1, GSE252400; MECP2 T158M, GSE268177).
Of the other three:

  * MECP2 duplication syndrome iPSC neurons, MECP2 antisense oligonucleotide
    (Bajikar et al. 2024): raw counts on Zenodo (10.5281/zenodo.11637510).
    Every line received every treatment, including no ASO and a scramble
    ASO, so the study carries its own empirical floor (MDS lines without
    ASO, against the scramble-treated MDS lines) and ceiling (control lines
    without ASO). Its published criterion, a gene "partially rescued" if the
    ASO flips the sign of its disease fold change, is the moved-toward-
    healthy rule.
  * Nexmif knockout mice, NEXMIF restoration (Odamah and Man 2025): the
    deposited table (figshare 10.6084/m9.figshare.29242037) gives one mouse
    per group and the 125 genes changed at least 16-fold between the two
    untreated mice. No floor can be estimated from one animal per group, so
    we ask how often two healthy hippocampi differ that much for the same
    genes, using 21 wild-type hippocampi of GSE300534 and 12 of GSE307181,
    and what share of genes selected that way an untreated third animal
    would bring "within 30% of the wild-type level", the study's criterion.
  * Rett syndrome mice, M1 potentiator (Smith et al. 2022): no expression
    data deposited.

    python run_table1_rereads.py  ->  results/tables/table1_rereads.csv
                                      results/tables/table1_nexmif.csv
"""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from calls import RULES, simulate_rates
from config import DATA_RAW, RANDOM_SEED, TABDIR
from ndd_datasets import build_frame
from run_cohort_calls import observed
from run_cohort_predict import deconvolve
from run_real_controls import load_mds_ineurons, mds


# ------------------------------------------------------------ MDS neurons
def mds_rereads():
    rows = []
    arms = {"floor (MDS, no ASO)": mds("MDS", "No_ASO"),
            "ceiling (control, no ASO)": mds("Control", "No_ASO")}
    _, info = load_mds_ineurons()
    for aso in ("MECP2_ASO_1", "MECP2_ASO_2"):
        for dose in ("6", "20"):
            arms[f"{aso} {dose} uM"] = mds("MDS", aso, dose)
    for name, loader in arms.items():
        df, arm = loader()
        lx, st = build_frame(df, arm, False, name=name)
        (grid, w), nH, nD, d0, _ = deconvolve(lx, st)
        nT = int((st["arm"] == "T").sum())
        pred = simulate_rates(grid, w, nH, nD, nT, d0, n_genes=60000, seed=7)
        obs = observed(lx, st)
        row = dict(study="mds_ineurons", arm=name, n_H=nH, n_D=nD, n_T=nT,
                   n_p05=obs["n_p05"], n_fdr05=obs["n_fdr05"])
        for gate in ("p05", "fdr05"):
            for rule in RULES:
                row[f"obs_{gate}_{rule}"] = obs[f"{gate}_{rule}"]
                row[f"model_floor_{gate}_{rule}"] = pred[f"{gate}_{rule}_n"]
                row[f"model_ceil_{gate}_{rule}"] = pred[f"{gate}_{rule}_c"]
        rows.append(row)
    t = pd.DataFrame(rows).set_index("arm")
    fl = t.loc["floor (MDS, no ASO)"]
    ce = t.loc["ceiling (control, no ASO)"]
    for gate in ("p05", "fdr05"):
        pos = []
        for rule in RULES:
            k = f"obs_{gate}_{rule}"
            t[f"emp_floor_{gate}_{rule}"] = fl[k]
            t[f"emp_ceil_{gate}_{rule}"] = ce[k]
            band = ce[k] - fl[k]
            t[f"emp_pos_{gate}_{rule}"] = ((t[k] - fl[k]) / band
                                           if band > 0.05 else np.nan)
            pos.append(t[f"emp_pos_{gate}_{rule}"])
        t[f"emp_pos_{gate}_mean"] = pd.concat(pos, axis=1).mean(axis=1)
    return t.reset_index()


def mds_line_bootstrap(n_boot=200, seed=RANDOM_SEED):
    """Uncertainty of the empirical position: resample lines (with
    replacement, within genotype), keeping each line's cultures together,
    and recompute floor, ceiling and observed share for the moved-toward-
    healthy rule at FDR < 0.05, the study's own selection."""
    from run_real_controls import gene_table
    df, info = load_mds_ineurons()
    lines = {g: sorted(info.loc[info.Genotype == g, "Cell_line"].unique())
             for g in ("Control", "MDS")}
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_boot):
        pick = {g: rng.choice(v, len(v), replace=True)
                for g, v in lines.items()}
        res = {}
        for name, (tg, tt, dose) in {"floor": ("MDS", "No_ASO", None),
                                     "ceil": ("Control", "No_ASO", None),
                                     "aso1_20": ("MDS", "MECP2_ASO_1", "20"),
                                     "aso2_20": ("MDS", "MECP2_ASO_2", "20")
                                     }.items():
            cols, arm = [], {}
            for g, chosen in pick.items():
                for j, line in enumerate(chosen):
                    sub = info[(info.Cell_line == line)]
                    for sid, r in sub.iterrows():
                        role = None
                        if r.Treatment == "Ctrl_ASO":
                            role = "H" if g == "Control" else "D"
                        elif (r.Genotype == tg and r.Treatment == tt
                              and (dose is None or r.ASO_dose_uM == dose)):
                            role = "T"
                        if role:
                            new = f"{sid}_{j}"
                            cols.append(df[sid].rename(new))
                            arm[new] = role
            lx, st = build_frame(pd.concat(cols, axis=1), arm, False)
            gt = gene_table(lx, st)
            from ebayes import bh_fdr
            sel = bh_fdr(gt["p"].to_numpy()) < 0.05
            if sel.sum() < 10:
                sel = gt["p"].to_numpy() < 0.05
            res[name] = float((gt["rho"].to_numpy()[sel] > 0).mean())
        band = res["ceil"] - res["floor"]
        out.append(dict(boot=b, **res,
                        pos1=(res["aso1_20"] - res["floor"]) / band,
                        pos2=(res["aso2_20"] - res["floor"]) / band))
    return pd.DataFrame(out)


# ------------------------------------------------------------ Nexmif
def nexmif_table():
    x = pd.read_excel(DATA_RAW / "figshare_29242037" / "supp1.xlsx",
                      header=None)
    t = x.iloc[2:, [0, 1, 2, 3]].dropna()
    t.columns = ["gene", "WT", "KO", "NEX"]
    t = t[t["WT"].apply(lambda v: isinstance(v, (int, float)))]
    t[["WT", "KO", "NEX"]] = t[["WT", "KO", "NEX"]].astype(float)
    return t.set_index("gene")


def healthy_hippocampi():
    """Normalised expression (per million) of healthy adult mouse
    hippocampi, by gene symbol: 21 PBS-injected wild-type males (GSE300534)
    and 12 saline-control offspring of both sexes (GSE307181)."""
    with gzip.open(DATA_RAW / "GSE300534_Raw_counts.txt.gz", "rt",
                   errors="replace") as fh:
        lines = fh.read().splitlines()
    meta = {}
    for ln in lines[:6]:
        f = ln.split("\t")
        meta[f[1].strip()] = [v.strip() for v in f[2:]]
    body = [ln.split("\t") for ln in lines[7:] if ln.strip()]
    ids = meta["Admera ID"]
    a = pd.DataFrame([r[2:2 + len(ids)] for r in body],
                     index=[r[1] for r in body], columns=ids)
    keep = [c for j, c in enumerate(ids)
            if meta["Brain Area"][j] == "Hippocampus"
            and meta["Genotype"][j] == "MeCP2: +/Y"
            and meta["Injection Status"][j] == "injected pbs controls"]
    a = a[keep].apply(pd.to_numeric, errors="coerce").fillna(0)
    a = a.groupby(level=0).sum()
    b = pd.read_csv(DATA_RAW / "GSE307181_normalized_counts_all_samples"
                    ".txt.gz", sep="\t", index_col=0)
    b = b[[c for c in b.columns if c.startswith("HPC_Sal_CTRL_")]]
    b = b.groupby(level=0).sum()
    return {"GSE300534": a / a.sum() * 1e6, "GSE307181": b / b.sum() * 1e6}


def nexmif():
    t = nexmif_table()
    lfc_wk = np.log2((t["KO"] + 1) / (t["WT"] + 1))
    rows, sims = [], []
    rng = np.random.default_rng(RANDOM_SEED)
    for name, cpm in healthy_hippocampi().items():
        genes = [g for g in t.index if g in cpm.index]
        lx = np.log2(cpm + 1)
        n = lx.shape[1]
        # how often two healthy hippocampi differ 16-fold for these genes
        sub = lx.loc[genes].to_numpy()
        pair = np.abs(sub[:, :, None] - sub[:, None, :])
        iu = np.triu_indices(n, 1)
        frac16 = (pair[:, iu[0], iu[1]] >= 4).mean(axis=1)
        sd = lx.loc[genes].std(axis=1)
        allsd = lx[(cpm.mean(axis=1) >= 1)].std(axis=1)
        for g, f, s in zip(genes, frac16, sd):
            rows.append(dict(source=name, gene=g, lfc_ko_wt=lfc_wk[g],
                             pairs_16fold=f, healthy_sd_log2=s,
                             healthy_sd_pctile=float((allsd < s).mean())))
        # the study's design with no condition and no treatment: three
        # healthy hippocampi as WT, KO and KO + treatment; genes selected at
        # 16-fold between the first two (expressed >= 1 per million in
        # either); share brought within 30% of WT by the third
        expr = cpm.to_numpy()
        lxx = lx.to_numpy()
        for _ in range(2000):
            i, j, k = rng.choice(n, 3, replace=False)
            ok = (expr[:, i] >= 1) | (expr[:, j] >= 1)
            sel = ok & (np.abs(lxx[:, j] - lxx[:, i]) >= 4)
            within = np.abs(expr[sel, k] - expr[sel, i]) <= 0.3 * expr[sel, i]
            moved = ((lxx[sel, j] - lxx[sel, k]) *
                     np.sign(lxx[sel, j] - lxx[sel, i]) > 0)
            sims.append(dict(source=name, n_selected=int(sel.sum()),
                             within30=float(within.mean())
                             if sel.sum() else np.nan,
                             moved=float(moved.mean())
                             if sel.sum() else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(sims), t


def nexmif_design_floor(n_rep=400, fold=4.0, within=0.3, seed=RANDOM_SEED):
    """Floor and ceiling of the Nexmif design, measured on real data.

    The study sequenced one hippocampus per group, selected the 125 genes
    changed at least 16-fold ($\\log_2 \\ge 4$) between the untreated pair,
    and called a gene rescued if the treated animal lay within 30% of the
    wild-type level. We reproduce that design in the treatment series with
    the largest signatures: draw one unit from each of the healthy and
    disease groups, select genes by the same rule, and take the third unit
    from the disease group (no rescue, the floor) or from the healthy group
    (complete rescue, the ceiling).
    """
    from ndd_datasets import STUDIES, build
    rng = np.random.default_rng(seed)
    rows = []
    for study in STUDIES:
        try:
            lx, st = build(study)
        except Exception:                      # noqa: BLE001
            continue
        H = lx.loc[:, (st["arm"] == "H").to_numpy()].to_numpy(float)
        D = lx.loc[:, (st["arm"] == "D").to_numpy()].to_numpy(float)
        if H.shape[1] < 2 or D.shape[1] < 2:
            continue
        for _ in range(n_rep):
            h = rng.integers(H.shape[1])
            d1, d2 = rng.choice(D.shape[1], 2, replace=False)
            h2 = rng.choice([j for j in range(H.shape[1]) if j != h])
            sel = np.abs(D[:, d1] - H[:, h]) >= fold
            if sel.sum() < 10:
                continue
            wt = 2.0 ** H[sel, h] - 1
            for name, t in (("floor", D[sel, d2]), ("ceiling", H[sel, h2])):
                tv = 2.0 ** t - 1
                rows.append(dict(
                    study=study.key, kind=name, n_selected=int(sel.sum()),
                    within30=float((np.abs(tv - wt) <= within * wt).mean()),
                    moved=float(((D[sel, d1] - t) *
                                 np.sign(D[sel, d1] - H[sel, h]) > 0).mean())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    m = mds_rereads()
    m.to_csv(TABDIR / "table1_rereads.csv", index=False)
    show = ["arm", "n_H", "n_D", "n_T", "n_p05", "n_fdr05"] + [
        f"obs_{g}_direction" for g in ("p05", "fdr05")] + [
        f"model_floor_{g}_direction" for g in ("p05", "fdr05")] + [
        "emp_pos_p05_mean", "emp_pos_fdr05_mean", "emp_pos_fdr05_direction"]
    print(m[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    bs = mds_line_bootstrap()
    bs.to_csv(TABDIR / "table1_mds_bootstrap.csv", index=False)
    print(bs.describe().T[["mean", "25%", "50%", "75%"]])
    print("pos 95% (line bootstrap):",
          bs[["pos1", "pos2"]].quantile([.025, .5, .975]).round(3).to_dict())
    genes, sims, t = nexmif()
    genes.to_csv(TABDIR / "table1_nexmif.csv", index=False)
    sims.to_csv(TABDIR / "table1_nexmif_sims.csv", index=False)
    rep = (t["NEX"] - t["WT"]).abs() <= 0.3 * t["WT"]
    print(f"Nexmif: {len(t)} genes, {int(rep.sum())} within 30% of WT "
          f"({rep.mean():.3f}) in the treated mouse")
    for s, g in genes.groupby("source"):
        print(s, "genes found", len(g), "| median share of healthy pairs "
              "differing >=16-fold", round(g["pairs_16fold"].median(), 3),
              "| genes with any healthy pair >=16-fold",
              int((g["pairs_16fold"] > 0).sum()),
              "| median SD percentile", round(g["healthy_sd_pctile"].median(),
                                              3))
    print(sims.groupby("source")[["n_selected", "within30", "moved"]]
          .median())
