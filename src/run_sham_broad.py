"""The real-data null, run across many NDD case-control series.

The sham experiment needs only a healthy and a disease arm, so it can run on
ordinary case-control designs. This widens the evidence base for the central
measurement from the two rescue series large enough to split to every
case-control series we can load unambiguously.

Column matching is deliberately strict: a series is used only when the count
matrix columns can be matched to the sample annotation by GEO accession or by
sample title. Series that would need a positional assumption are skipped.
"""
from __future__ import annotations

import gzip
import json
import re
import urllib.request

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_RAW, LOGS, RANDOM_SEED, TABDIR
from ebayes import bh_fdr
from estimators import summarise
from run_separation import auc
from run_sham import sham_split
from screen_two_arm import field, series_matrix

FTP = "https://ftp.ncbi.nlm.nih.gov/geo/series"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def fetch_counts(gse, fname):
    local = DATA_RAW / fname
    if not local.exists():
        n = gse[:-3] + "nnn"
        url = f"{FTP}/{n}/{gse}/suppl/{fname}"
        req = urllib.request.Request(url, headers={"User-Agent": "audit/1.0"})
        with urllib.request.urlopen(req, timeout=300) as fh:
            local.write_bytes(fh.read())
    if fname.endswith((".xlsx", ".xls")):
        return pd.read_excel(local, index_col=0)
    op = gzip.open if fname.endswith(".gz") else open
    with op(local, "rt", errors="replace") as fh:
        head = fh.readline()
    sep = "," if head.count(",") > head.count("\t") else "\t"
    with op(local, "rt", errors="replace") as fh:
        return pd.read_csv(fh, sep=sep, index_col=0, low_memory=False)


def match_columns(df, gsms, titles, labels):
    """Map count-matrix columns onto arm labels, explicitly."""
    cols = [str(c) for c in df.columns]
    ncols = [norm(c) for c in cols]

    for keys in (gsms, titles):
        nk = [norm(k) for k in keys]
        hit = {}
        for i, k in enumerate(nk):
            if labels[i] == "?" or not k:
                continue
            for j, nc in enumerate(ncols):
                if k and (k == nc or (len(k) > 5 and k in nc)
                          or (len(nc) > 5 and nc in k)):
                    hit[cols[j]] = labels[i]
                    break
        if sum(v == "H" for v in hit.values()) >= 3 and \
           sum(v == "D" for v in hit.values()) >= 3:
            return hit
    return None


def analyse(gse, rec):
    txt = series_matrix(gse)
    if txt is None:
        return None
    gsms = field(txt, "!Sample_geo_accession")[0]
    titles = field(txt, "!Sample_title")[0]
    labels = rec["labels"]
    if len(labels) != len(gsms):
        return None
    try:
        df = fetch_counts(gse, rec["count_file"])
    except Exception as e:
        return {"gse": gse, "skipped": f"load failed: {type(e).__name__}"}

    hit = match_columns(df, gsms, titles, labels)
    if hit is None:
        return {"gse": gse, "skipped": "columns not matchable"}

    cols = list(hit)
    sub = df[cols].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if sub.index.duplicated().any():
        sub = sub.groupby(level=0).sum()
    if sub.shape[0] < 2000:
        return {"gse": gse, "skipped": f"only {sub.shape[0]} usable genes"}

    st = pd.DataFrame({"arm": [hit[c] for c in cols]}, index=cols)
    st["donor"] = st.index
    x = sub.clip(lower=0)
    if x.to_numpy().max() > 100:                 # looks like counts
        cpm = x / x.sum(axis=0) * 1e6
        keep = (cpm >= 1).sum(axis=1) >= int(st["arm"].value_counts().min())
        logx = np.log2(cpm.loc[keep] + 1.0)
    else:
        keep = (x > 0).sum(axis=1) >= int(st["arm"].value_counts().min())
        logx = np.log2(x.loc[keep] + 1.0)
    if logx.shape[0] < 2000:
        return {"gse": gse, "skipped": "too few genes after filtering"}

    # disease-signature strength at the full design
    s_full = summarise(logx, st, shrink=True, unit="donor")
    d_est, d_se = s_full.delta()
    q = bh_fdr(2 * stats.t.sf(np.abs(d_est / d_se), s_full.df_b))
    n_de = int((q < 0.05).sum())
    med_dz = float(np.median(np.abs(d_est) / s_full.sigma_b))

    rng = np.random.default_rng(RANDOM_SEED)
    all_, gated = [], []
    for _ in range(25):
        res = {}
        for src in ("H", "D"):
            out = sham_split(logx, st, src, rng)
            if out is None:
                return {"gse": gse, "skipped": "split too small"}
            lx, s_tab = out
            s = summarise(lx, s_tab, shrink=True, unit="donor")
            de, dse = s.delta()
            re_, _ = s.residual()
            with np.errstate(divide="ignore", invalid="ignore"):
                res[src] = (1.0 - re_ / de,
                            bh_fdr(2 * stats.t.sf(np.abs(de / dse), s.df_b)))
        rp, qp = res["H"]
        rn, qn = res["D"]
        all_.append(auc(rp, rn))
        gp, gn = qp < 0.05, qn < 0.05
        if gp.sum() >= 30 and gn.sum() >= 30:
            gated.append(auc(rp[gp], rn[gn]))

    return dict(gse=gse, disorder=rec["tag"], n_H=rec["n_H"], n_D=rec["n_D"],
                n_genes=int(logx.shape[0]), n_DE_fdr05=n_de,
                median_delta_over_sigma=med_dz,
                auc_all=float(np.nanmean(all_)),
                auc_gated=float(np.nanmean(gated)) if gated else np.nan,
                n_splits_gated=len(gated))


if __name__ == "__main__":
    pd.set_option("display.width", 210)
    cands = json.loads((LOGS / "two_arm_candidates.json").read_text())
    rows, skipped = [], []
    for rec in cands:
        try:
            r = analyse(rec["gse"], rec)
        except Exception as e:
            skipped.append((rec["gse"], f"{type(e).__name__}: {e}"))
            continue
        if r is None:
            skipped.append((rec["gse"], "no series matrix"))
        elif "skipped" in r:
            skipped.append((r["gse"], r["skipped"]))
        else:
            rows.append(r)
            print(f"  ok  {r['gse']:<12} {r['disorder']:<18} "
                  f"DE={r['n_DE_fdr05']:<6} AUC {r['auc_all']:.3f} / "
                  f"{r['auc_gated']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv(TABDIR / "sham_broad.csv", index=False)

    print("\nskipped:")
    for g, why in skipped:
        print(f"  {g:<12} {why}")

    if len(df):
        print("\n" + "=" * 92)
        print("REAL-DATA NULL ACROSS INDEPENDENT NDD CASE-CONTROL SERIES")
        print("=" * 92)
        c = ["gse", "disorder", "n_H", "n_D", "n_genes", "n_DE_fdr05",
             "median_delta_over_sigma", "auc_all", "auc_gated"]
        print(df[c].sort_values("n_DE_fdr05").to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
        g = df.dropna(subset=["auc_gated"])
        print(f"\n  series analysed            : {len(df)}")
        print(f"  with a usable gated AUC    : {len(g)}")
        if len(g) > 2:
            r = np.corrcoef(np.log10(g["n_DE_fdr05"] + 1),
                            g["auc_gated"])[0, 1]
            print(f"  corr(log10 DE genes, gated AUC) : {r:+.3f}")
        print(f"  gated AUC range            : "
              f"{g['auc_gated'].min():.3f}-{g['auc_gated'].max():.3f}")
    print(f"\nwritten -> {TABDIR / 'sham_broad.csv'}")
