"""Every number quoted in the manuscript, computed from the result tables.

Reads the outputs of run_corpus.py (general and NDD sets), ndd_curation.py,
run_design_curve.py, run_cohort_predict.py, run_cohort_calls.py,
run_replication.py, run_pooled_validation.py, run_transfer.py and the survey,
and writes

    results/tables/v3_numbers.json      key -> {value, source}
    results/tables/v3_*.csv             the summary tables behind the figures

Nothing here is typed in by hand except the manual survey check, which is
read from its own file (survey_precision_check.csv).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_RAW, LOGS, TABDIR

RULES = ("direction", "ratio", "venn", "reversal")
RULE_LABEL = {"direction": "moved toward healthy (any amount)",
              "ratio": "at least half the disease effect recovered",
              "venn": "no longer significantly different from healthy",
              "reversal": "significantly moved toward healthy"}
NUM: dict = {}


def put(key, value, source):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    NUM[key] = dict(value=value, source=source)
    return value


def boot_ci(x, f, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    vals = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return [float(v) for v in np.nanquantile(vals, [0.025, 0.975])]


def spearman_ci(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    r = stats.spearmanr(a, b).statistic
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        bs.append(stats.spearmanr(a[i], b[i]).statistic)
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return float(r), float(lo), float(hi)


# ------------------------------------------------------------------ data
def load_sets():
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    keep = cur[cur["decision"] == "include"]
    n = pd.read_csv(TABDIR / "ndd_corpus_results.csv")
    n = n[(n["status"] == "ok") & n["gse"].isin(keep["gse"])].copy()
    n = n.merge(keep[["gse", "disorder", "model", "category"]], on="gse",
                how="left")
    n["set"] = "NDD"
    g = pd.read_csv(TABDIR / "corpus_results.csv")
    g = g[g["status"] == "ok"].copy()
    g["set"] = "general"
    # a series (or its samples) in both sets is counted once, as NDD
    shared = set()
    for s in keep["shares_samples_with_general_corpus"].dropna():
        shared |= {x for x in str(s).split(",") if x}
    g = g[~g["gse"].isin(set(n["gse"]) | shared)]
    ex = pd.read_csv(TABDIR / "exchangeability.csv").drop_duplicates("gse")
    ex["p05_max"] = ex[["p05_H", "p05_D"]].max(axis=1)
    n = n.merge(ex[["gse", "p05_max"]], on="gse", how="left")
    g = g.merge(ex[["gse", "p05_max"]], on="gse", how="left")
    ap = pd.read_csv(TABDIR / "auc_p05.csv").drop_duplicates("gse")
    n = n.merge(ap[["gse", "auc_p05"]], on="gse", how="left")
    g = g.merge(ap[["gse", "auc_p05"]], on="gse", how="left")
    both = pd.concat([n, g], ignore_index=True)
    for d in (n, g, both):
        d["min_arm"] = d[["n_H", "n_D"]].min(axis=1)
        # hidden structure inside an arm: random halves of the same arm
        # differ at p < 0.05 for more than twice the nominal 5% of genes
        d["structured"] = d["p05_max"] > 0.10
    return cur, n, g, both


# -------------------------------------------------------------- sections
def corpus_description(cur, n, g, both):
    src = "ndd_corpus_curation.csv; ndd_corpus_results.csv; corpus_results.csv"
    flow = pd.read_csv(LOGS / "ndd_corpus_flow.csv")
    put("ndd_candidates", int(len(flow)), "logs/ndd_corpus_flow.csv")
    put("ndd_passed_rule", int((flow["status"] == "included").sum()),
        "logs/ndd_corpus_flow.csv")
    put("ndd_kept", int(len(n)), src)
    put("ndd_disorders", int(n["disorder"].nunique()), src)
    put("general_series", int(len(g)), src)
    put("all_series", int(len(both)), src)
    for name, d in (("ndd", n), ("general", g), ("all", both)):
        put(f"{name}_min_arm_median", float(d["min_arm"].median()), src)
        put(f"{name}_min_arm_range", [int(d["min_arm"].min()),
                                      int(d["min_arm"].max())], src)
        put(f"{name}_m_median", float(d["m"].median()), src)
        put(f"{name}_nDE_median", float(d["n_DE"].median()), src)
        put(f"{name}_G_median_abs_mu_median",
            float(d["G_median_abs_mu"].median()), src)
    # supplementary table: the NDD corpus
    t = n[["gse", "disorder", "model", "n_H", "n_D", "m", "n_genes", "n_DE",
           "G_median_abs_mu", "emp_ratio", "pred_ratio", "oracle"]]
    t.sort_values("disorder").to_csv(TABDIR / "v3_ndd_corpus.csv", index=False)
    mw = stats.mannwhitneyu(n["G_median_abs_mu"], g["G_median_abs_mu"])
    put("ndd_vs_general_effect_mw_p", float(mw.pvalue), src)


def resolution(n, g, both):
    src = "corpus_results.csv; ndd_corpus_results.csv"
    stat_cols = ("ratio", "eb_ratio", "signed_tau", "z_tau", "nearest_arm")
    rows = []
    for name, d in (("ndd", n), ("general", g), ("all", both)):
        for s in stat_cols:
            v = d[f"emp_{s}"]
            put(f"{name}_auc_{s}_median", float(v.median()), src)
            put(f"{name}_auc_{s}_iqr", [float(v.quantile(.25)),
                                         float(v.quantile(.75))], src)
            rows.append(dict(set=name, statistic=s, median=v.median(),
                             q25=v.quantile(.25), q75=v.quantile(.75)))
        o = d["oracle"]
        put(f"{name}_oracle_median", float(o.median()), src)
        put(f"{name}_oracle_iqr", [float(o.quantile(.25)),
                                    float(o.quantile(.75))], src)
        rows.append(dict(set=name, statistic="oracle", median=o.median(),
                         q25=o.quantile(.25), q75=o.quantile(.75)))
        ap = d["auc_p05"].dropna()
        put(f"{name}_auc_p05_median", float(ap.median()), "auc_p05.csv")
        put(f"{name}_auc_p05_iqr", [float(ap.quantile(.25)),
                                      float(ap.quantile(.75))], "auc_p05.csv")
        put(f"{name}_auc_p05_n", int(len(ap)), "auc_p05.csv")
        gat = d["emp_ratio_gated"].dropna()
        put(f"{name}_gated_available", int(len(gat)), src)
        put(f"{name}_gated_available_frac", float(len(gat) / len(d)), src)
        if len(gat):
            put(f"{name}_gated_auc_median", float(gat.median()), src)
            put(f"{name}_gated_auc_range", [float(gat.min()),
                                             float(gat.max())], src)
        put(f"{name}_frac_series_auc_below_0.6",
            float((d["emp_ratio"] < 0.6).mean()), src)
        put(f"{name}_frac_series_auc_below_0.7",
            float((d["emp_ratio"] < 0.7).mean()), src)
    pd.DataFrame(rows).to_csv(TABDIR / "v3_resolution.csv", index=False)

    # is the statistic the problem? paired across all series
    paired = []
    for s in ("eb_ratio", "signed_tau", "z_tau", "nearest_arm"):
        dl = (both["emp_ratio"] - both[f"emp_{s}"]).dropna()
        lo, hi = boot_ci(dl, np.median)
        p = stats.wilcoxon(dl).pvalue
        paired.append(dict(versus=s, median_diff=dl.median(), ci_lo=lo,
                           ci_hi=hi, ratio_worse_in=(dl < 0).mean(),
                           wilcoxon_p=p, n=len(dl)))
        put(f"all_ratio_minus_{s}_median", float(dl.median()), src)
        put(f"all_ratio_minus_{s}_ci", [lo, hi], src)
        put(f"all_ratio_minus_{s}_worse_frac", float((dl < 0).mean()), src)
        put(f"all_ratio_minus_{s}_p", float(p), src)
    pd.DataFrame(paired).to_csv(TABDIR / "v3_paired.csv", index=False)
    gg = both.dropna(subset=["emp_ratio_gated", "emp_nearest_arm_gated"])
    dg = gg["emp_ratio_gated"] - gg["emp_nearest_arm_gated"]
    put("all_gated_ratio_minus_nearest_median", float(dg.median()), src)
    put("all_gated_ratio_minus_nearest_n", int(len(dg)), src)
    put("all_gated_ratio_minus_nearest_p",
        float(stats.wilcoxon(dg).pvalue) if len(dg) > 5 else None, src)
    best = both[["emp_signed_tau", "emp_z_tau", "emp_nearest_arm"]].max(axis=1)
    put("all_best_nonratio_over_oracle_median",
        float((best / both["oracle"]).median()), src)
    put("all_ratio_over_oracle_median",
        float((both["emp_ratio"] / both["oracle"]).median()), src)

    # signature strength
    for name, d in (("ndd", n), ("all", both)):
        r, lo, hi = spearman_ci(d["G_median_abs_mu"], d["emp_ratio"])
        put(f"{name}_spearman_auc_vs_effect", [r, lo, hi], src)
        r, lo, hi = spearman_ci(d["min_arm"], d["emp_ratio"])
        put(f"{name}_spearman_auc_vs_units", [r, lo, hi], src)
        # the same among disease genes at p < 0.05
        dd = d.dropna(subset=["auc_p05"])
        r, lo, hi = spearman_ci(dd["G_median_abs_mu"], dd["auc_p05"])
        put(f"{name}_spearman_p05_vs_effect", [r, lo, hi], src)
        r, lo, hi = spearman_ci(dd["min_arm"], dd["auc_p05"])
        put(f"{name}_spearman_p05_vs_units", [r, lo, hi], src)


def prediction(n, g, both):
    src = "corpus_results.csv; ndd_corpus_results.csv"
    rows = []
    for name, d in (("ndd", n), ("general", g), ("all", both)):
        for s in ("ratio", "signed_tau", "z_tau", "nearest_arm"):
            e, p = d[f"emp_{s}"], d[f"pred_{s}"]
            ok = e.notna() & p.notna()
            e, p = e[ok], p[ok]
            r = np.corrcoef(e, p)[0, 1]
            lo, hi = boot_ci(np.c_[e, p],
                             lambda a: np.corrcoef(a[:, 0], a[:, 1])[0, 1])
            mae = float(np.mean(np.abs(e - p)))
            bias = float(np.mean(p - e))
            rows.append(dict(set=name, statistic=s, n=len(e), pearson_r=r,
                             r_lo=lo, r_hi=hi, mae=mae, bias=bias))
            put(f"{name}_pred_{s}_r", [float(r), lo, hi], src)
            put(f"{name}_pred_{s}_mae", mae, src)
            put(f"{name}_pred_{s}_bias", bias, src)
    pd.DataFrame(rows).to_csv(TABDIR / "v3_prediction.csv", index=False)
    # what predicts the achievable separation, across all series
    preds = {"predicted AUC (effect distribution + design)": "pred_ratio",
             "disease-gene count (FDR < 0.05)": "n_DE",
             "median deconvolved |effect|": "G_median_abs_mu",
             "units per arm": "min_arm"}
    rows = []
    for lab, c in preds.items():
        r, lo, hi = spearman_ci(both[c], both["emp_ratio"])
        rows.append(dict(predictor=lab, spearman=r, lo=lo, hi=hi))
        put(f"all_predictor_{c}", [r, lo, hi], src)
    pd.DataFrame(rows).to_csv(TABDIR / "v3_predictors.csv", index=False)


def call_rates(n, g, both):
    src = "corpus_results.csv; ndd_corpus_results.csv (emp_cr_*, pred_cr_*)"
    rows = []
    for name, d in (("ndd", n), ("general", g), ("all", both)):
        for rule in RULES:
            for gate in ("p05", "fdr05"):
                f = d[f"emp_cr_{gate}_{rule}_n"]
                c = d[f"emp_cr_{gate}_{rule}_c"]
                ok = f.notna() & c.notna()
                if ok.sum() < 3:
                    continue
                f, c = f[ok], c[ok]
                pf = d.loc[ok.values, f"pred_cr_{gate}_{rule}_n"]
                pc = d.loc[ok.values, f"pred_cr_{gate}_{rule}_c"]
                okp = (pf.notna() & pc.notna()).values
                f, c, pf, pc = f[okp], c[okp], pf[okp], pc[okp]
                # n is the number of datasets the medians are taken over
                row = dict(set=name, gate=gate, rule=rule, n=int(okp.sum()),
                           floor_med=f.median(), floor_q25=f.quantile(.25),
                           floor_q75=f.quantile(.75), ceil_med=c.median(),
                           ceil_q25=c.quantile(.25), ceil_q75=c.quantile(.75),
                           band_med=(c - f).median(),
                           floor_pred_r=np.corrcoef(f, pf)[0, 1],
                           floor_pred_mae=np.mean(np.abs(f - pf)),
                           ceil_pred_r=np.corrcoef(c, pc)[0, 1],
                           ceil_pred_mae=np.mean(np.abs(c - pc)))
                rows.append(row)
                for k in ("floor_med", "ceil_med", "band_med", "floor_pred_r",
                          "floor_pred_mae", "ceil_pred_r", "ceil_pred_mae",
                          "n"):
                    put(f"{name}_cr_{gate}_{rule}_{k}", float(row[k]), src)
                put(f"{name}_cr_{gate}_{rule}_floor_iqr",
                    [float(row["floor_q25"]), float(row["floor_q75"])], src)
        tg = d["pred_cr_p05_true_effect_ge1"].dropna()
        put(f"{name}_p05_true_effect_ge1_median", float(tg.median()), src)
        put(f"{name}_p05_true_effect_ge1_iqr",
            [float(tg.quantile(.25)), float(tg.quantile(.75))], src)
        nf = d["emp_cr_n_fdr05"]
        put(f"{name}_null_fdr_genes_median", float(nf.median()), src)
        put(f"{name}_null_frac_series_fdr_ge10",
            float((nf >= 10).mean()), src)
        nfp = d["emp_cr_n_p05"]
        put(f"{name}_null_p05_genes_median", float(nfp.median()), src)
        # FDR floors only where the null experiments had >= 30 FDR genes,
        # the rule used for every AUC
        big = d[d["emp_cr_n_fdr05"] >= 30]
        put(f"{name}_fdr30_n", int(len(big)), src)
        for rule in RULES:
            for side, lab in (("n", "floor"), ("c", "ceil")):
                v = big[f"emp_cr_fdr05_{rule}_{side}"].dropna()
                put(f"{name}_fdr30_{rule}_{lab}_med", float(v.median()), src)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "v3_call_rates.csv", index=False)
    # floor rises as the signature weakens
    for rule in RULES:
        r, lo, hi = spearman_ci(both["G_median_abs_mu"],
                                both[f"emp_cr_p05_{rule}_n"])
        put(f"all_spearman_floor_{rule}_vs_effect", [r, lo, hi], src)


def design(n_tag="_ndd"):
    out = {}
    for tag, name in (("_ndd", "ndd"), ("", "general")):
        raw = pd.read_csv(TABDIR / f"design_curve{tag}_raw.csv")
        src = f"design_curve{tag}_raw.csv"
        rows = []
        for nn, sub in raw.groupby("n"):
            row = dict(set=name, n=nn,
                       auc_med=sub["auc_ratio"].median(),
                       auc_q25=sub["auc_ratio"].quantile(.25),
                       auc_q75=sub["auc_ratio"].quantile(.75),
                       oracle_med=sub["auc_oracle"].median(),
                       gate_available=sub["auc_ratio_gated"].notna().mean(),
                       gated_auc_med=sub["auc_ratio_gated"].median(),
                       frac_fdr_med=sub["frac_gated"].median(),
                       missed_med=sub["missed_rescue"].median(),
                       false_med=sub["false_rescue"].median(),
                       true_effect_p05=sub["cr_p05_true_effect_ge1"].median(),
                       # among disease genes at p < 0.05, as studies select
                       p05_med=(sub["auc_ratio_p05"].median()
                                if "auc_ratio_p05" in sub else np.nan),
                       p05_q25=(sub["auc_ratio_p05"].quantile(.25)
                                if "auc_ratio_p05" in sub else np.nan),
                       p05_q75=(sub["auc_ratio_p05"].quantile(.75)
                                if "auc_ratio_p05" in sub else np.nan))
            for rule in RULES:
                row[f"floor_{rule}"] = sub[f"cr_p05_{rule}_n"].median()
                row[f"ceil_{rule}"] = sub[f"cr_p05_{rule}_c"].median()
            rows.append(row)
        t = pd.DataFrame(rows)
        t.to_csv(TABDIR / f"v3_design{tag}.csv", index=False)
        out[name] = t
        for _, r in t.iterrows():
            k = int(r["n"])
            for c in ("auc_med", "oracle_med", "gate_available",
                      "gated_auc_med", "missed_med", "false_med",
                      "true_effect_p05", "frac_fdr_med", "p05_med",
                      *[f"floor_{x}" for x in RULES],
                      *[f"ceil_{x}" for x in RULES]):
                put(f"{name}_design_n{k}_{c}", float(r[c]), src)
            put(f"{name}_design_n{k}_auc_iqr",
                [float(r["auc_q25"]), float(r["auc_q75"])], src)
        for target in (0.7, 0.8):
            hit = t.loc[t["auc_med"] >= target, "n"]
            put(f"{name}_design_n_for_auc_{target}",
                int(hit.min()) if len(hit) else None, src)
        for target in (0.8, 0.9):
            hit = t.loc[t["p05_med"] >= target, "n"]
            put(f"{name}_design_n_for_p05_{target}",
                int(hit.min()) if len(hit) else None, src)
        for target in (0.5, 0.8):
            hit = t.loc[t["gate_available"] >= target, "n"]
            put(f"{name}_design_n_for_gate_{target}",
                int(hit.min()) if len(hit) else None, src)
    return out


AUTISM_GROUPS = ("autism-syndromic", "autism-environmental", "related")


def cohort_groups():
    """Treatment experiments by kind: autism-syndromic, autism-environmental,
    related neurodevelopmental, SMA reference or negative control."""
    from ndd_datasets import STUDIES
    g = {s.key: s.group for s in STUDIES}
    g["sma_organoid"] = "reference"
    return g


def cohort():
    p = pd.read_csv(TABDIR / "cohort_predicted.csv")
    c = pd.read_csv(TABDIR / "cohort_calls.csv")
    src = "cohort_predicted.csv; cohort_calls.csv"
    rows = []
    for _, r in p.iterrows():
        k = r["study"]
        for col in ("auc_ratio", "auc_oracle", "frac_gated", "obs_frac_gated",
                    "missed_rescue", "false_rescue", "auc_ratio_gated"):
            put(f"cohort_{k}_{col}", None if pd.isna(r[col]) else float(r[col]),
                src)
    for _, r in c.iterrows():
        k = r["study"]
        for gate in ("p05", "fdr05"):
            for rule in RULES:
                fl = r.get(f"pred_{gate}_{rule}_n")
                ce = r.get(f"pred_{gate}_{rule}_c")
                ob = r.get(f"obs_{gate}_{rule}")
                pos = ((ob - fl) / (ce - fl)
                       if pd.notna(ob) and pd.notna(fl) and pd.notna(ce)
                       and (ce - fl) > 0.05 else np.nan)
                rows.append(dict(study=k, gate=gate, rule=rule, floor=fl,
                                 observed=ob, ceiling=ce, position=pos,
                                 n_gated=r.get(f"obs_n_{gate}")))
                for nm, v in (("floor", fl), ("obs", ob), ("ceil", ce),
                              ("pos", pos)):
                    put(f"cohort_{k}_{gate}_{rule}_{nm}",
                        None if pd.isna(v) else float(v), src)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "v3_cohort_calls.csv", index=False)
    a = p[p["study"] != "sma_organoid"].set_index("study")
    groups = cohort_groups()
    asd_keys = [k for k in a.index if groups.get(k) in AUTISM_GROUPS]
    sma_keys = [k for k in a.index if groups.get(k) == "reference"]
    for name, keys in (("ndd", asd_keys), ("sma", sma_keys)):
        sub = a.loc[keys]
        put(f"cohort_{name}_auc_range", [float(sub["auc_ratio"].min()),
                                         float(sub["auc_ratio"].max())], src)
        put(f"cohort_{name}_n_experiments", int(len(keys)), src)
        put(f"cohort_{name}_n_series", int(sub["series"].nunique()), src)
        for col in ("auc_ratio", "auc_ratio_p05", "auc_oracle",
                    "obs_frac_gated"):
            if col in sub:
                put(f"cohort_{name}_{col}_median", float(sub[col].median()),
                    src)
                put(f"cohort_{name}_{col}_range",
                    [float(sub[col].min()), float(sub[col].max())], src)
        ng = c.set_index("study").loc[keys, "obs_n_fdr05"]
        put(f"cohort_{name}_fdr_ge30", int((ng >= 30).sum()), src)
        put(f"cohort_{name}_fdr_ge100", int((ng >= 100).sum()), src)
    for g in AUTISM_GROUPS:
        keys = [k for k in asd_keys if groups[k] == g]
        put(f"cohort_group_{g}_n", int(len(keys)), src)
        put(f"cohort_group_{g}_series",
            int(a.loc[keys, "series"].nunique()), src)
    from ndd_datasets import STUDIES
    species = {s.key: s.species for s in STUDIES}
    for sp in ("mouse", "human"):
        keys = [k for k in asd_keys if species.get(k) == sp]
        put(f"cohort_ndd_{sp}_n", int(len(keys)), src)
        put(f"cohort_ndd_{sp}_series", int(a.loc[keys, "series"].nunique()),
            src)
        put(f"cohort_ndd_{sp}_fdr_lt1pct",
            int((a.loc[keys, "obs_frac_gated"] < 0.01).sum()), src)
    r = np.corrcoef(p["obs_frac_gated"].dropna(),
                    p.loc[p["obs_frac_gated"].notna(), "frac_gated"])[0, 1]
    put("cohort_gate_pred_vs_obs_r", float(r), src)
    put("cohort_gate_pred_vs_obs_mae",
        float((p["obs_frac_gated"] - p["frac_gated"]).abs().mean()), src)


def replication():
    t = pd.read_csv(TABDIR / "replication.csv")
    src = "replication.csv"
    for i, r in t.iterrows():
        key = ["nus_cdna", "nus_harmine", "cdna_harmine"][i]
        for c in ("disease_signature_spearman", "genes_disease_in_both",
                  "residual_spearman", "excess_residual_spearman",
                  "excess_null_95pct", "refractory_jaccard",
                  "jaccard_null_mean", "jaccard_null_95pct",
                  "jaccard_excess_p", "refractory_A", "refractory_B"):
            put(f"repl_{key}_{c}", float(r[c]), src)


def normalisation_check():
    """Counts against counts per million for the series with raw counts."""
    f = TABDIR / "normalisation_check.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    src = "normalisation_check.csv"
    ok = t.dropna(subset=["position_counts", "position_cpm"])
    d = (ok["position_counts"] - ok["position_cpm"]).abs()
    put("normcheck_n", int(len(t)), src)
    put("normcheck_position_r",
        float(np.corrcoef(ok["position_counts"], ok["position_cpm"])[0, 1]),
        src)
    put("normcheck_position_median_absdiff", float(d.median()), src)
    put("normcheck_position_max_absdiff", float(d.max()), src)
    fl = np.concatenate([t[f"floor_{r}_counts"] for r in RULES])
    fc = np.concatenate([t[f"floor_{r}_cpm"] for r in RULES])
    put("normcheck_floor_r", float(np.corrcoef(fl, fc)[0, 1]), src)
    put("normcheck_floor_median_absdiff", float(np.median(np.abs(fl - fc))),
        src)
    a = (t["auc_p05_counts"] - t["auc_p05_cpm"]).abs()
    put("normcheck_auc_median_absdiff", float(a.median()), src)
    put("normcheck_fdr_r", float(np.corrcoef(t["fdr_counts"],
                                             t["fdr_cpm"])[0, 1]), src)


def replication_asd():
    f = TABDIR / "replication_asd.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    src = "replication_asd.csv"
    for _, r in t.iterrows():
        key = f"{r['a']}__{r['b']}"
        for c in ("disease_signature_spearman", "genes_disease_in_both",
                  "excess_residual_spearman", "excess_null_95pct",
                  "excess_p", "refractory_jaccard", "jaccard_null_mean",
                  "jaccard_excess_p", "refractory_A", "refractory_B",
                  "fdr_genes_a", "fdr_genes_b"):
            put(f"repl_asd_{key}_{c}", float(r[c]), src)
    put("repl_asd_pairs", int(len(t)), src)
    put("repl_asd_min_jaccard_p", float(t["jaccard_excess_p"].min()), src)


def pooled():
    for tag in ("corpus", "ndd"):
        f = TABDIR / f"pooled_validation_{tag}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f)
        raw = pd.read_csv(TABDIR / f"pooled_validation_{tag}_raw.csv")
        src = f"pooled_validation_{tag}.csv"
        put(f"pooled_{tag}_series", int(raw["study"].nunique()), src)
        put(f"pooled_{tag}_splits", int(len(raw) // 2), src)
        for _, r in t.iterrows():
            k = f"pooled_{tag}_{r['truth']}_{r['estimand']}"
            put(f"{k}_mean", float(r["mean_estimate"]), src)
            put(f"{k}_bias", float(r["bias"]), src)
            put(f"{k}_coverage", float(r["coverage_95"]), src)
        base = raw[raw["truth"] == "none"]
        for c in ("pi_naive", "pi_mom", "pi_npmle"):
            put(f"pooled_{tag}_none_{c}_mean", float(base[c].mean()), src)
        t.to_csv(TABDIR / f"v3_pooled_{tag}.csv", index=False)


def transfer():
    f = TABDIR / "transfer.csv"
    t = pd.read_csv(f)
    src = "transfer.csv"
    put("transfer_series", int(t["gse"].nunique()), src)
    err = (t["pred_auc_m3"] - t["target_auc_m3"]).abs()
    by = t.assign(err=err).groupby("n_sub")["err"].median()
    for k, v in by.items():
        put(f"transfer_mae_n{int(k)}", float(v), src)
    fold = t.groupby("gse").apply(
        lambda d: d[d.n_sub == 12]["n_DE"].mean()
        / max(d[d.n_sub == 4]["n_DE"].mean(), 1), include_groups=False)
    put("transfer_nDE_fold_12_vs_4", [float(fold.median()), float(fold.min()),
                                      float(fold.max())], src)
    g = t.groupby(["gse", "n_sub"]).agg(n_DE=("n_DE", "mean"),
                                        pred=("pred_auc_m3", "mean"),
                                        target=("target_auc_m3", "first"))
    g.to_csv(TABDIR / "v3_transfer.csv")
    # spread of the prediction across subsample sizes within a series
    sd = g.groupby(level=0)["pred"].agg(lambda s: s.max() - s.min())
    put("transfer_pred_range_within_series_median", float(sd.median()), src)


def survey():
    d = pd.read_json(LOGS / "survey_mined.json")
    ok = d[d["status"] == "ok"]
    pos = ok[ok["n_claims"].fillna(0) > 0]
    src = "logs/survey_mined.json; logs/survey_enriched.json; " \
          "survey_precision_check.csv"
    put("survey_papers", int(len(d)), src)
    put("survey_fulltext", int(len(ok)), src)
    put("survey_with_claim", int(len(pos)), src)
    chk = pd.read_csv(TABDIR / "survey_precision_check.csv")
    k = int((chk["genuine_claim"] == "yes").sum())
    put("survey_precision", [k, int(len(chk))], src)
    e = pd.read_json(LOGS / "survey_enriched.json")
    geo = e[e["n_source"] == "GEO"]
    put("survey_n_from_geo", int(len(geo)), src)
    if len(geo):
        v = geo["geo_n_per_group"]
        put("survey_geo_n_median", float(v.median()), src)
        put("survey_geo_n_iqr", [float(v.quantile(.25)),
                                  float(v.quantile(.75))], src)
        put("survey_geo_n_le3", float((v <= 3).mean()), src)
        put("survey_geo_n_le4", float((v <= 4).mean()), src)
    best = e["n_best"].dropna()
    put("survey_n_best_count", int(len(best)), src)
    put("survey_n_best_median", float(best.median()), src)
    put("survey_technical_flag", int(e["technical_replicates"].sum()), src)
    (e[["pmcid", "year", "title", "n_best", "n_source", "gses",
        "technical_replicates", "example_claim"]]
     .to_csv(TABDIR / "v3_survey.csv", index=False))


def sensitivity(n, g, both):
    """Main results again without series whose arms contain hidden
    structure, and the null separation where there is no signal at all."""
    src = "exchangeability.csv; corpus results"
    put("structured_flagged", int(both["structured"].sum()), src)
    put("structured_flagged_ndd", int(n["structured"].sum()), src)
    k = both[~both["structured"]]
    kn = n[~n["structured"]]
    put("qc_series", int(len(k)), src)
    put("qc_ndd_series", int(len(kn)), src)
    put("qc_all_auc_ratio_median", float(k["emp_ratio"].median()), src)
    put("qc_ndd_auc_ratio_median", float(kn["emp_ratio"].median()), src)
    put("qc_pred_ratio_r", float(np.corrcoef(k["pred_ratio"],
                                             k["emp_ratio"])[0, 1]), src)
    put("qc_pred_ratio_mae",
        float(np.mean(np.abs(k["pred_ratio"] - k["emp_ratio"]))), src)
    gat = k["emp_ratio_gated"].dropna()
    put("qc_gated_auc_range", [float(gat.min()), float(gat.max())], src)
    put("qc_gated_available", int(len(gat)), src)
    inv = both[both["emp_ratio_gated"] < 0.5]
    put("gated_inverted_series", list(inv["gse"]), src)
    put("gated_inverted_structured", bool(inv["structured"].all()), src)
    for rule in RULES:
        put(f"qc_ndd_cr_p05_{rule}_floor_med",
            float(kn[f"emp_cr_p05_{rule}_n"].median()), src)
    lo = both[both["pred_ratio"] < 0.53]
    put("nosignal_series", int(len(lo)), src)
    put("nosignal_auc_median", float(lo["emp_ratio"].median()), src)
    put("nosignal_auc_iqr", [float(lo["emp_ratio"].quantile(.25)),
                             float(lo["emp_ratio"].quantile(.75))], src)
    put("within_arm_p05_median", float(both["p05_max"].median()), src)


BAND_BINS = (0.0, 0.15, 0.25, 0.35, 0.5, 0.7, 1.0)


def _validation_frame():
    d = pd.read_csv(TABDIR / "position_validation_raw.csv")
    for r in RULES:
        d[f"{r}_band"] = d[f"{r}_ceil"] - d[f"{r}_floor"]
    d["band_mean"] = d[[f"{r}_band" for r in RULES]].mean(axis=1)
    d["err"] = d["mean_pos"] - d["pi"]
    return d


def position_interval(pos, band, level=0.95, v=None):
    """Empirical prediction interval for a calibrated position, from the
    validation errors of splits whose band lies within 0.1 of this one, at
    most four units per group. Returns (lo, hi, number of splits)."""
    if v is None:
        v = _validation_frame()
        v = v[v["m"] <= 4]
    near = v[(v["band_mean"] - band).abs() <= 0.1]["err"].dropna()
    a = (1 - level) / 2
    return (pos - float(near.quantile(1 - a)), pos - float(near.quantile(a)),
            len(near))


def position_validation():
    """Calibrated position against the known fraction rescued."""
    src = "position_validation_raw.csv"
    d = _validation_frame()
    put("posval_series", int(d["gse"].nunique()), src)
    put("posval_series_ndd", int(d.loc[d["set"] == "ndd", "gse"].nunique()),
        src)
    put("posval_splits", int(d.groupby("gse")["split"].nunique().sum()), src)
    for pi, sub in d.groupby("pi"):
        put(f"posval_pi{pi:g}_median_err", float(sub["err"].median()), src)
        put(f"posval_pi{pi:g}_mean_err", float(sub["err"].mean()), src)
        put(f"posval_pi{pi:g}_median_pos", float(sub["mean_pos"].median()),
            src)
    d["bin"] = pd.cut(d["band_mean"], BAND_BINS)
    rows = []
    for b, sub in d.groupby("bin", observed=True):
        e = sub["err"].dropna()
        rows.append(dict(band=str(b), lo=b.left, hi=b.right, n=len(e),
                         median_err=e.median(), sd=e.std(),
                         mae=e.abs().mean(), q025=e.quantile(.025),
                         q975=e.quantile(.975)))
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "v3_position_precision.csv", index=False)
    for _, r in t.iterrows():
        k = f"posval_band_{r['lo']:g}_{r['hi']:g}"
        put(f"{k}_sd", float(r["sd"]), src)
        put(f"{k}_median_err", float(r["median_err"]), src)
        put(f"{k}_mae", float(r["mae"]), src)


def cohort_positions():
    """Each cohort experiment's calibrated position with an interval taken
    from the validation splits of similar band width and design, and the
    corrected pooled slope where it is computable."""
    src = "v3_cohort_calls.csv; position_validation_raw.csv; cohort_pooled.csv"
    c = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    c = c[c["gate"] == "p05"]
    v = _validation_frame()
    v = v[v["m"] <= 4]
    pooled = pd.read_csv(TABDIR / "cohort_pooled.csv").set_index("study")
    rows = []
    for study, sub in c.groupby("study", sort=False):
        s = sub.set_index("rule")
        if s["observed"].isna().all():
            continue
        pos = float(np.nanmean(s["position"]))
        band = float(np.nanmean(s["ceiling"] - s["floor"]))
        lo, hi, n_near = position_interval(pos, band, 0.95, v)
        row = dict(study=study, position=pos, band=band, lo=lo, hi=hi,
                   n_validation=n_near,
                   pos_min=float(np.nanmin(s["position"])),
                   pos_max=float(np.nanmax(s["position"])))
        if study in pooled.index and pd.notna(
                pooled.loc[study, "slope_corrected"]):
            for k in ("slope_corrected", "slope_corrected_lo",
                      "slope_corrected_hi", "n_set"):
                row[k] = float(pooled.loc[study, k])
        rows.append(row)
        for k, val in row.items():
            if k != "study":
                put(f"cohortpos_{study}_{k}", val, src)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "v3_cohort_positions.csv", index=False)
    # what the autism-model experiments show when read against their floors
    groups = cohort_groups()
    asd = t[t["study"].map(groups).isin(AUTISM_GROUPS)]
    put("cohortpos_asd_n", int(len(asd)), src)
    put("cohortpos_asd_excludes_none", int((asd["lo"] > 0).sum()), src)
    put("cohortpos_asd_excludes_complete", int((asd["hi"] < 1).sum()), src)
    put("cohortpos_asd_both_excluded",
        int(((asd["lo"] > 0) & (asd["hi"] < 1)).sum()), src)
    put("cohortpos_asd_neither_excluded",
        int(((asd["lo"] <= 0) & (asd["hi"] >= 1)).sum()), src)
    put("cohortpos_asd_position_median", float(asd["position"].median()),
        src)
    put("cohortpos_asd_band_median", float(asd["band"].median()), src)
    put("cohortpos_asd_halfwidth_median",
        float(((asd["hi"] - asd["lo"]) / 2).median()), src)
    put("cohortpos_asd_excludes_none_keys",
        list(asd.loc[asd["lo"] > 0, "study"]), src)
    put("cohortpos_asd_excludes_complete_keys",
        list(asd.loc[asd["hi"] < 1, "study"]), src)
    put("cohortpos_asd_no_position_keys",
        list(asd.loc[asd["position"].isna(), "study"]), src)
    put("cohortpos_asd_below_floor_keys",
        list(asd.loc[asd["hi"] < 0, "study"]), src)


# experiments whose comparison is confounded by something other than the
# treatment: BTBR (untreated group processed differently) and the human
# experiments, each a single corrected or treated line against a single
# mutant line, so that clonal differences add to every group difference
CONFOUNDED = {"btbr_asiv": "processing",
              "cdkl5_abe1": "single line", "cdkl5_abe2": "single line",
              "kdm5c_wnt16": "single line", "kdm5c_wnt32": "single line",
              "rtt_t158m_e2ko": "single line", "tsc1_rapa": "single line",
              "tsc2_eft508": "single line"}
UNINFORMATIVE_BAND = 0.25


def classify_positions(t, level=0.95, v=None):
    """Category of each experiment at a given interval level: no position
    (band <= 0.05), uninformative (band < 0.25), excludes no rescue,
    excludes complete rescue, or neither."""
    out = []
    for r in t.itertuples():
        if not np.isfinite(r.position):
            cat, lo, hi = "no position", np.nan, np.nan
        else:
            lo, hi, _ = position_interval(r.position, r.band, level, v)
            if r.band < UNINFORMATIVE_BAND:
                cat = "uninformative"
            elif lo > 0 and hi < 1:
                cat = "excludes both"
            elif lo > 0:
                cat = "excludes no rescue"
            elif hi < 1:
                cat = "excludes complete"
            else:
                cat = "neither"
        out.append(dict(study=r.study, level=level, lo=lo, hi=hi,
                        category=cat))
    return pd.DataFrame(out)


def cohort_robustness():
    """The cohort read at 90, 95 and 99% intervals, with and without the
    confounded experiments, counted by experiment and by GEO series; and
    intervals truncated to 0-1 for display."""
    src = ("v3_cohort_positions.csv; cohort_predicted.csv; "
           "position_validation_raw.csv")
    t = pd.read_csv(TABDIR / "v3_cohort_positions.csv")
    groups = cohort_groups()
    t = t[t["study"].map(groups).isin(AUTISM_GROUPS)].copy()
    series = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index(
        "study")["series"]
    t["series"] = t["study"].map(series)
    v = _validation_frame()
    v = v[v["m"] <= 4]
    rows = []
    for level in (0.90, 0.95, 0.99):
        c = classify_positions(t, level, v).merge(t[["study", "series",
                                                     "position", "band"]])
        c["confound"] = c["study"].map(CONFOUNDED).fillna("none")
        rows.append(c)
        lv = int(level * 100)
        for scope, sub in (("all", c), ("unconfounded", c[c.confound == "none"])):
            for cat in ("no position", "uninformative", "excludes no rescue",
                        "excludes complete", "excludes both", "neither"):
                s = sub[sub.category == cat]
                put(f"robust_{scope}_{lv}_{cat.replace(' ', '_')}_exp",
                    int(len(s)), src)
                put(f"robust_{scope}_{lv}_{cat.replace(' ', '_')}_series",
                    int(s["series"].nunique()), src)
                put(f"robust_{scope}_{lv}_{cat.replace(' ', '_')}_keys",
                    list(s["study"]), src)
            put(f"robust_{scope}_{lv}_n_exp", int(len(sub)), src)
            put(f"robust_{scope}_{lv}_n_series", int(sub["series"].nunique()),
                src)
        # the reading without the uninformative category, as first reported
        ex_none = c[(c["lo"] > 0)]
        put(f"robust_all_{lv}_lo_gt0_exp", int(len(ex_none)), src)
        put(f"robust_all_{lv}_lo_gt0_series",
            int(ex_none["series"].nunique()), src)
        ex_c = c[(c["hi"] < 1)]
        put(f"robust_all_{lv}_hi_lt1_exp", int(len(ex_c)), src)
        put(f"robust_all_{lv}_hi_lt1_series", int(ex_c["series"].nunique()),
            src)
    r = pd.concat(rows, ignore_index=True)
    r["lo_trunc"] = r["lo"].clip(0, 1)
    r["hi_trunc"] = r["hi"].clip(0, 1)
    r.to_csv(TABDIR / "v3_cohort_robustness.csv", index=False)
    # experiments within 0.1 of the decision boundary at 95%
    c95 = r[r.level == 0.95]
    near = c95[(c95["lo"].abs() < 0.1) | ((c95["hi"] - 1).abs() < 0.1)]
    put("robust_95_near_boundary_keys", list(near["study"]), src)
    # series contributing several experiments, and shared reference groups
    per = t.groupby("series")["study"].apply(list)
    put("robust_series_with_several_experiments",
        {k: v for k, v in per.items() if len(v) > 1}, src)


def interval_coverage():
    """Leave-one-dataset-out coverage of the empirical position intervals:
    each validation split gets the interval built from the other datasets'
    errors at a similar band, and we count how often it contains the known
    fraction rescued."""
    src = "position_validation_raw.csv (leave one dataset out)"
    v = _validation_frame()
    v = v[(v["m"] <= 4)].dropna(subset=["err", "band_mean", "mean_pos"])
    rows = []
    for g, sub in v.groupby("gse"):
        rest = v[v["gse"] != g]
        for r in sub.itertuples():
            near = rest.loc[(rest["band_mean"] - r.band_mean).abs() <= 0.1,
                            "err"]
            if len(near) < 50:
                continue
            row = dict(gse=g, set=r.set, band=r.band_mean, pi=r.pi,
                       pos=r.mean_pos, n_near=len(near))
            for lev in (0.90, 0.95, 0.99):
                a = (1 - lev) / 2
                lo = r.mean_pos - near.quantile(1 - a)
                hi = r.mean_pos - near.quantile(a)
                row[f"cover{int(lev * 100)}"] = bool(lo <= r.pi <= hi)
                row[f"width{int(lev * 100)}"] = float(hi - lo)
            rows.append(row)
    c = pd.DataFrame(rows)
    c["bin"] = pd.cut(c["band"], BAND_BINS)
    tab = (c.groupby("bin", observed=True)
           .agg(n=("pi", "size"), datasets=("gse", "nunique"),
                cover90=("cover90", "mean"), cover95=("cover95", "mean"),
                cover99=("cover99", "mean"), width95=("width95", "median"))
           .reset_index())
    tab["bin"] = tab["bin"].astype(str)
    tab.to_csv(TABDIR / "v3_interval_coverage.csv", index=False)
    for lev in (90, 95, 99):
        put(f"coverage_lodo_{lev}", float(c[f"cover{lev}"].mean()), src)
        put(f"coverage_lodo_{lev}_ndd",
            float(c.loc[c.set == "ndd", f"cover{lev}"].mean()), src)
        for pi, s in c.groupby("pi"):
            put(f"coverage_lodo_{lev}_pi{pi:g}", float(s[f"cover{lev}"].mean()),
                src)
    put("coverage_lodo_n", int(len(c)), src)
    put("coverage_lodo_datasets", int(c["gse"].nunique()), src)
    for r in tab.itertuples():
        put(f"coverage_lodo_bin_{r.bin}", [float(r.cover90), float(r.cover95),
                                           float(r.cover99), int(r.n)], src)


def mouse_nulls():
    """The construction run in mouse brain, in the treatment series' own
    healthy and untreated groups, and the headline metric validated
    (run_mouse_nulls.py)."""
    f = TABDIR / "mouse_nulls.csv"
    if not f.exists():
        return
    src = "mouse_nulls.csv; p05_validation.csv; p05_validation_disjoint.csv"
    t = pd.read_csv(f)
    groups = cohort_groups()
    a = t[t["study"].map(groups).isin(AUTISM_GROUPS)]
    put("mousenull_n", int(len(t)), src)
    put("mousenull_series", int(t["series"].nunique()), src)
    put("mousenull_asd_n", int(len(a)), src)
    put("mousenull_asd_series", int(a["series"].nunique()), src)
    put("mousenull_m_range", [int(t["m"].min()), int(t["m"].max())], src)
    for lab, d in (("all", t), ("asd", a)):
        for col in ("auc_all", "auc_p05", "pred_auc_p05"):
            v = d[col].dropna()
            if len(v):
                put(f"mousenull_{lab}_{col}_median", float(v.median()), src)
                put(f"mousenull_{lab}_{col}_range",
                    [float(v.min()), float(v.max())], src)
        for rule in RULES:
            v = d[f"p05_{rule}_n"].dropna()
            if len(v):
                put(f"mousenull_{lab}_floor_{rule}_median", float(v.median()),
                    src)
                put(f"mousenull_{lab}_ceil_{rule}_median",
                    float(d[f"p05_{rule}_c"].median()), src)
                put(f"mousenull_{lab}_floor_{rule}_pred",
                    float(d[f"pred_p05_{rule}_n"].median()), src)
    ok = t.dropna(subset=["auc_p05", "pred_auc_p05"])
    if len(ok) > 2:
        put("mousenull_pred_vs_obs",
            [float(np.corrcoef(ok["pred_auc_p05"], ok["auc_p05"])[0, 1]),
             float((ok["pred_auc_p05"] - ok["auc_p05"]).abs().mean()),
             int(len(ok))], src)
        put("mousenull_pred_bias",
            float((ok["pred_auc_p05"] - ok["auc_p05"]).median()), src)
    t.to_csv(TABDIR / "v3_mouse_nulls.csv", index=False)

    v = TABDIR / "p05_validation.csv"
    if v.exists():
        p = pd.read_csv(v).dropna(subset=["obs_auc_p05", "pred_auc_p05"])
        # the curated analysis set, not every series ever built; a series
        # present in both corpus directories is counted once
        p = p[p["gse"].isin(CURATED)].drop_duplicates("gse")
        put("p05val_n", int(len(p)), src)
        put("p05val_r", float(np.corrcoef(p["pred_auc_p05"],
                                          p["obs_auc_p05"])[0, 1]), src)
        put("p05val_mae",
            float((p["pred_auc_p05"] - p["obs_auc_p05"]).abs().mean()), src)
        put("p05val_bias",
            float((p["pred_auc_p05"] - p["obs_auc_p05"]).median()), src)
        for s in ("ndd", "general"):
            d = p[p["set"] == s]
            if len(d) > 2:
                put(f"p05val_{s}_r",
                    float(np.corrcoef(d["pred_auc_p05"],
                                      d["obs_auc_p05"])[0, 1]), src)
                put(f"p05val_{s}_n", int(len(d)), src)
    dj = TABDIR / "p05_validation_disjoint.csv"
    if dj.exists():
        q = pd.read_csv(dj)
        q = q[q["gse"].isin(CURATED)]
        g = q.groupby("gse")[["pred_auc_p05", "obs_auc_p05"]].mean().dropna()
        if len(g) > 2:
            put("p05val_disjoint_r",
                float(np.corrcoef(g["pred_auc_p05"],
                                  g["obs_auc_p05"])[0, 1]), src)
            put("p05val_disjoint_mae",
                float((g["pred_auc_p05"] - g["obs_auc_p05"]).abs().mean()),
                src)
            put("p05val_disjoint_n", int(len(g)), src)


CURATED: set = set()           # filled by main(): the 160 analysed datasets


def dataset_flow(cur, n, g, both):
    """One place that reconciles every denominator in the paper, so that the
    counts of datasets can be followed from the archive to each analysis."""
    src = "ndd_corpus_curation.csv; corpus_results.csv; result tables"
    rows = []

    def add(stage, n_sets, note):
        rows.append(dict(stage=stage, datasets=int(n_sets), note=note))
        put(f"flow_{stage.replace(' ', '_')}", int(n_sets), src)

    add("neurodevelopmental analysed", len(n),
        "human series meeting the design rule and curated as a "
        "neurodevelopmental condition")
    add("replication analysed", len(g),
        "further human series screened by the same rule, any biology")
    add("all analysed", len(both), "the two sets together")
    add("with at least four per group", int((both["min_arm"] >= 4).sum()),
        "datasets large enough to split into halves of two")
    add("with at least eight per group", int((both["min_arm"] >= 8).sum()),
        "datasets large enough for the disjoint-sample test")
    for f, stage, note in (
            ("position_validation_raw.csv", "position validation",
             "datasets with at least three units per constructed group"),
            ("ml_calls_by_dataset.csv", "trained models",
             "datasets contributing labelled genes"),
            ("p05_validation.csv", "headline-metric validation",
             "datasets with at least four per group"),
            ("mouse_nulls.csv", "mouse brain",
             "treatment series with at least four in the smaller group"),
            ("real_controls.csv", "real-data controls",
             "control experiments (not datasets of the corpus)")):
        p = TABDIR / f
        if not p.exists():
            continue
        t = pd.read_csv(p)
        key = "gse" if "gse" in t.columns else t.columns[0]
        if stage not in ("mouse brain", "real-data controls"):
            t = t[t[key].isin(set(both["gse"]))]
        add(stage, t[key].nunique(), note)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "v3_dataset_flow.csv", index=False)


def learned_models():
    """What trained models add, and what they do not (run_ml_calls.py,
    run_ml_intervals.py, run_posterior.py)."""
    src = "ml_calls_by_dataset.csv; ml_calls_permuted.csv; ml_intervals.csv"
    f = TABDIR / "ml_calls_by_dataset.csv"
    if f.exists():
        t = pd.read_csv(f).set_index("gse")
        names = [c for c in t.columns if c != "rho"]
        put("mlcalls_datasets", int(len(t)), src)
        put("mlcalls_rho_median", float(t["rho"].median()), src)
        for name in names:
            key = name.replace(" ", "_")
            gain = t[name] - t["rho"]
            put(f"mlcalls_{key}_median", float(t[name].median()), src)
            put(f"mlcalls_{key}_gain_median", float(gain.median()), src)
            put(f"mlcalls_{key}_gain_range",
                [float(gain.quantile(.025)), float(gain.quantile(.975))], src)
            put(f"mlcalls_{key}_better", int((gain > 0.01).sum()), src)
            put(f"mlcalls_{key}_worse", int((gain < -0.01).sum()), src)
        p = TABDIR / "ml_calls_permuted.csv"
        if p.exists():
            put("mlcalls_permuted_median",
                float(pd.read_csv(p)["auc"].median()), src)
    f = TABDIR / "ml_intervals.csv"
    if f.exists():
        a = pd.read_csv(f)
        b = pd.read_csv(TABDIR / "ml_intervals_baseline.csv")
        put("mlint_n", int(len(a[a["level"] == 0.95])), src)
        put("mlint_datasets", int(a["gse"].nunique()), src)
        for lev in (0.90, 0.95, 0.99):
            lv = int(lev * 100)
            x, y = a[a["level"] == lev], b[b["level"] == lev]
            put(f"mlint_learned_{lv}", [float(x["covered"].mean()),
                                        float(x["width"].median())], src)
            put(f"mlint_binned_{lv}", [float(y["covered"].mean()),
                                       float(y["width"].median())], src)
        c = TABDIR / "ml_intervals_cohort.csv"
        if c.exists():
            ch = pd.read_csv(c)
            groups = cohort_groups()
            ch = ch[ch["study"].map(groups).isin(AUTISM_GROUPS)]
            inf = ch[ch["band"] >= UNINFORMATIVE_BAND]
            put("mlint_cohort_informative", int(len(inf)), src)
            for lv in (90, 95, 99):
                put(f"mlint_cohort_{lv}_excl_none",
                    int((inf[f"lo{lv}"] > 0).sum()), src)
                put(f"mlint_cohort_{lv}_excl_complete",
                    int((inf[f"hi{lv}"] < 1).sum()), src)
    f = TABDIR / "posterior_validation.csv"
    if f.exists():
        v = pd.read_csv(f)
        if "variant" not in v:
            v = v.assign(variant="corrected")
        put("posterior_datasets", int(v["gse"].nunique()), src)
        for tag, sub in v.groupby("variant"):
            put(f"posterior_{tag}_n", int(len(sub)), src)
            for lev in (90, 95, 99):
                put(f"posterior_{tag}_cov{lev}",
                    [float(sub[f"cov{lev}"].mean()),
                     float(sub[f"width{lev}"].median())], src)
            for pi, s in sub.groupby("pi"):
                put(f"posterior_{tag}_median_at_pi{pi:g}",
                    float(s["median"].median()), src)


def stress_tests():
    """Count models and donor clustering (run_stress.py)."""
    src = "stress_counts.csv; stress_donor.csv; stress_donor_real.csv"
    f = TABDIR / "stress_counts.csv"
    if f.exists():
        c = pd.read_csv(f).set_index("gse")
        ref = pd.read_csv(TABDIR / "ndd_corpus_results.csv").set_index("gse")
        j = c.join(ref[[f"emp_cr_p05_{r}_n" for r in RULES]])
        put("stress_nb_datasets", int(len(j)), src)
        for rule in RULES:
            d = j[f"floor_{rule}_nb"] - j[f"emp_cr_p05_{rule}_n"]
            put(f"stress_nb_{rule}", [float(j[f"floor_{rule}_nb"].median()),
                                      float(j[f"emp_cr_p05_{rule}_n"]
                                            .median()),
                                      float(d.median())], src)
    f = TABDIR / "stress_donor.csv"
    if f.exists():
        d = pd.read_csv(f).set_index("icc")
        put("stress_donor_icc", [float(i) for i in d.index], src)
        for i, r in d.iterrows():
            put(f"stress_donor_icc{i:g}",
                dict(venn_floor=float(r["venn_n"]),
                     auc=float(r["auc_p05"]),
                     fdr_genes=float(r["n_fdr_n"])), src)
    f = TABDIR / "stress_donor_real.csv"
    if f.exists():
        r = pd.read_csv(f).set_index("level")
        for lvl, row in r.iterrows():
            tag = lvl.split()[0]
            put(f"stress_donor_real_{tag}",
                dict(n_H=int(row["n_H"]), n_D=int(row["n_D"]),
                     n_p05=int(row["n_p05"]),
                     n_fdr05=int(row["n_fdr05"])), src)


def external_benchmark():
    """How many genes a large autism cohort reports, against these datasets."""
    f = DATA_RAW / "psychencode" / "DER-13_Disorder_DEX_Genes.csv"
    if not f.exists():
        return
    src = "PsychENCODE DER-13_Disorder_DEX_Genes.csv; ndd_corpus_results.csv"
    d = pd.read_csv(f)
    v = d["Disorder.DGE_RegulationDirection"].value_counts()
    put("extbench_asd_genes", int(v.get("ASD.DGE_up", 0)
                                  + v.get("ASD.DGE_down", 0)), src)
    put("extbench_asd_up_down", [int(v.get("ASD.DGE_up", 0)),
                                 int(v.get("ASD.DGE_down", 0))], src)


def thesis_variance():
    """How much of the variation in reported rescue shares is accounted for
    by the criterion and the design, before anything about the treatment is
    known. Over the 33 autism-model experiments x four criteria, a linear
    model of the reported share on the criterion, then on the criterion with
    the design-predicted floor and ceiling (slopes free per criterion), then
    adding the experiment itself (which absorbs the treatment's effect and
    everything else about the study)."""
    src = "v3_cohort_calls.csv (linear models)"
    c = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    groups = cohort_groups()
    c = c[(c["gate"] == "p05")
          & c["study"].map(groups).isin(AUTISM_GROUPS)]
    c = c.dropna(subset=["observed", "floor", "ceiling"])
    y = c["observed"].to_numpy()

    def r2(X):
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return float(1 - ((y - X @ beta) ** 2).sum()
                     / ((y - y.mean()) ** 2).sum())
    crit = pd.get_dummies(c["rule"]).to_numpy(float)
    f = c["floor"].to_numpy()[:, None]
    ce = c["ceiling"].to_numpy()[:, None]
    study = pd.get_dummies(c["study"]).to_numpy(float)
    put("thesis_n_rows", int(len(c)), src)
    put("thesis_n_experiments", int(c["study"].nunique()), src)
    put("thesis_r2_criterion", r2(crit), src)
    put("thesis_r2_criterion_design", r2(np.c_[crit, crit * f, crit * ce]),
        src)
    put("thesis_r2_criterion_study", r2(np.c_[crit, study]), src)
    put("thesis_r2_full", r2(np.c_[crit, crit * f, crit * ce, study]), src)
    # what the design adds once the criterion is known, which is the part
    # that is not simply a difference between criteria
    put("thesis_r2_design_increment",
        r2(np.c_[crit, crit * f, crit * ce]) - r2(crit), src)
    # resample GEO series, not experiments: several experiments can come from
    # one series and are not independent of each other
    series = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index(
        "study")["series"]
    c = c.assign(series=c["study"].map(series))
    put("thesis_n_series", int(c["series"].nunique()), src)
    rng = np.random.default_rng(0)
    keys = c["series"].unique()
    bs = []
    for _ in range(2000):
        pick = rng.choice(keys, len(keys), replace=True)
        sub = pd.concat([c[c["series"] == k] for k in pick])
        yy = sub["observed"].to_numpy()
        X = np.c_[pd.get_dummies(sub["rule"]).to_numpy(float),
                  pd.get_dummies(sub["rule"]).to_numpy(float)
                  * sub["floor"].to_numpy()[:, None],
                  pd.get_dummies(sub["rule"]).to_numpy(float)
                  * sub["ceiling"].to_numpy()[:, None]]
        beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
        bs.append(1 - ((yy - X @ beta) ** 2).sum()
                  / ((yy - yy.mean()) ** 2).sum())
    put("thesis_r2_criterion_design_ci",
        [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))], src)


def nexmif_design():
    """Floor and ceiling of a one-unit-per-group design read with the
    Nexmif study's criterion, measured on the treatment series."""
    f = TABDIR / "table1_nexmif_design.csv"
    if not f.exists():
        return
    from scipy.stats import mannwhitneyu
    src = "table1_nexmif_design.csv"
    t = pd.read_csv(f)
    fl = t.loc[t["kind"] == "floor", "within30"].to_numpy()
    ce = t.loc[t["kind"] == "ceiling", "within30"].to_numpy()
    put("nexmif_design_floor_median_iqr",
        [float(np.quantile(fl, q)) for q in (.5, .25, .75)], src)
    put("nexmif_design_ceil_median_iqr",
        [float(np.quantile(ce, q)) for q in (.5, .25, .75)], src)
    put("nexmif_design_auc",
        float(mannwhitneyu(ce, fl).statistic / (len(ce) * len(fl))), src)
    per = []
    for k, s in t.groupby("study"):
        a = s.loc[s["kind"] == "ceiling", "within30"].to_numpy()
        b = s.loc[s["kind"] == "floor", "within30"].to_numpy()
        per.append(mannwhitneyu(a, b).statistic / (len(a) * len(b)))
    put("nexmif_design_auc_per_design",
        [float(np.median(per)), float(np.min(per)), float(np.max(per))], src)
    put("nexmif_design_n_designs", int(t["study"].nunique()), src)
    rep = 58 / 125
    put("nexmif_design_floor_ge_reported", float((fl >= rep).mean()), src)
    put("nexmif_design_ceil_ge_reported", float((ce >= rep).mean()), src)
    md = t.loc[t["kind"] == "floor"].groupby("study")["moved"].median()
    put("nexmif_design_moved_floor",
        [float(md.median()), float(md.min()), float(md.max())], src)


def real_controls():
    """Real-data positive and negative controls (run_real_controls.py):
    how often the reading excludes no rescue when the truth is complete
    (sensitivity) or absent (false positives), how often intervals cover
    the truth, and gene-level separation between real positive and
    negative controls against the separation predicted for the design."""
    f = TABDIR / "real_controls.csv"
    if not f.exists():
        return
    src = "real_controls.csv; real_controls_auc.csv"
    t = pd.read_csv(f)
    t["truth"] = (t["kind"] == "positive").astype(float)
    t["informative"] = t["band"] >= UNINFORMATIVE_BAND
    t["paired"] = t["key"].str.contains("mds")
    t["clone"] = t["key"].str.contains("g118e|cdkl5")
    for kind in ("positive", "negative"):
        k = t[t["kind"] == kind]
        put(f"rc_{kind}_n", int(len(k)), src)
        put(f"rc_{kind}_series", int(k["series"].nunique()), src)
        put(f"rc_{kind}_with_position", int(k["position"].notna().sum()), src)
        put(f"rc_{kind}_informative", int(k["informative"].sum()), src)
        for src_kind, s in k.groupby("source"):
            tag = {"treated healthy": "th", "inactive treatment": "inact"} \
                .get(src_kind, "ob")
            put(f"rc_{kind}_{tag}_n", int(len(s)), src)
            put(f"rc_{kind}_{tag}_position_median",
                float(s["position"].median()), src)
            put(f"rc_{kind}_{tag}_position_range",
                [float(s["position"].min()), float(s["position"].max())], src)
        for lev in (90, 95, 99):
            for scope, s in (("all", k), ("informative", k[k.informative]),
                             ("informative_unpaired",
                              k[k.informative & ~k.paired]),
                             ("informative_no_clone",
                              k[k.informative & ~k.paired & ~k.clone])):
                s = s.dropna(subset=[f"lo{lev}"])
                exn = s[f"lo{lev}"] > 0
                exc = s[f"hi{lev}"] < 1
                cover = (s[f"lo{lev}"] <= s["truth"]) & \
                    (s["truth"] <= s[f"hi{lev}"])
                put(f"rc_{kind}_{scope}_{lev}_excl_none", [int(exn.sum()),
                                                           int(len(s))], src)
                put(f"rc_{kind}_{scope}_{lev}_excl_complete",
                    [int(exc.sum()), int(len(s))], src)
                put(f"rc_{kind}_{scope}_{lev}_cover", [int(cover.sum()),
                                                       int(len(s))], src)
                put(f"rc_{kind}_{scope}_{lev}_excl_none_keys",
                    list(s.loc[exn, "key"]), src)
                put(f"rc_{kind}_{scope}_{lev}_excl_complete_keys",
                    list(s.loc[exc, "key"]), src)
    for k, r in t.set_index("key").iterrows():
        for c in ("position", "band", "lo95", "hi95", "pred_auc_p05",
                  "n_H", "n_D", "n_T"):
            put(f"rc_{k}_{c}", None if pd.isna(r[c]) else float(r[c]), src)
    a = pd.read_csv(TABDIR / "real_controls_auc.csv")
    for r in a.itertuples():
        put(f"rcauc_{r.positive}", [float(r.auc_p05), float(r.pred_auc_p05),
                                    int(r.n_p05)], src)
    up = a[~a["positive"].str.contains("mds")]
    put("rcauc_unpaired_range", [float(up["auc_p05"].min()),
                                 float(up["auc_p05"].max())], src)
    put("rcauc_unpaired_pred_range", [float(up["pred_auc_p05"].min()),
                                      float(up["pred_auc_p05"].max())], src)
    put("rcauc_unpaired_n", int(len(up)), src)
    put("rcauc_unpaired_shortfall_median",
        float((up["pred_auc_p05"] - up["auc_p05"]).median()), src)


def table1_rereads():
    """The Table 1 studies read against their own floors
    (run_table1_rereads.py)."""
    f = TABDIR / "table1_rereads.csv"
    if not f.exists():
        return
    src = "table1_rereads.csv; table1_mds_bootstrap.csv; table1_nexmif*.csv"
    m = pd.read_csv(f).set_index("arm")
    for arm, r in m.iterrows():
        tag = (arm.replace(" ", "_").replace("(", "").replace(")", "")
               .replace(",", ""))
        put(f"t1_mds_{tag}_direction_p05", float(r["obs_p05_direction"]), src)
        put(f"t1_mds_{tag}_pos_p05", float(r["emp_pos_p05_mean"]), src)
        put(f"t1_mds_{tag}_model_floor_direction",
            float(r["model_floor_p05_direction"]), src)
        put(f"t1_mds_{tag}_n_p05", int(r["n_p05"]), src)
        put(f"t1_mds_{tag}_n_fdr05", int(r["n_fdr05"]), src)
    b = pd.read_csv(TABDIR / "table1_mds_bootstrap.csv")
    for c in ("pos1", "pos2"):
        put(f"t1_mds_boot_{c}", [float(b[c].median()),
                                 float(b[c].quantile(.025)),
                                 float(b[c].quantile(.975))], src)
    g = pd.read_csv(TABDIR / "table1_nexmif.csv")
    s = pd.read_csv(TABDIR / "table1_nexmif_sims.csv")
    for name, d in g.groupby("source"):
        put(f"t1_nexmif_{name}_genes_found", int(len(d)), src)
        put(f"t1_nexmif_{name}_genes_any_pair16",
            int((d["pairs_16fold"] > 0).sum()), src)
        put(f"t1_nexmif_{name}_sd_pctile_median",
            float(d["healthy_sd_pctile"].median()), src)
        ss = s[s["source"] == name]
        put(f"t1_nexmif_{name}_sim_selected_median",
            float(ss["n_selected"].median()), src)
    from run_table1_rereads import nexmif_table
    t = nexmif_table()
    rep = (t["NEX"] - t["WT"]).abs() <= 0.3 * t["WT"]
    put("t1_nexmif_genes", int(len(t)), src)
    put("t1_nexmif_within30", int(rep.sum()), src)


def refractory_tests():
    """Holm-corrected pair tests, the direct same- versus different-
    treatment contrast, minimum detectable overlap, and the false-discovery
    proportion of refractory lists (run_refractory_tests.py)."""
    f = TABDIR / "refractory_pairs.csv"
    if not f.exists():
        return
    src = "refractory_pairs.csv; refractory_contrast.csv; refractory_fdp.csv"
    t = pd.read_csv(f)
    for r in t.itertuples():
        put(f"refr_{r.a}", dict(jaccard=float(r.jaccard),
                                null_mean=float(r.null_mean),
                                z=float(r.z), p=float(r.p),
                                p_holm=float(r.p_holm),
                                min_core=float(r.min_detectable_core),
                                shared=int(r.shared_disease_genes)), src)
    put("refr_holm_survivors", list(t.loc[t["p_holm"] < 0.05, "a"]), src)
    put("refr_min_core_range", [float(t["min_detectable_core"].min()),
                                float(t["min_detectable_core"].max())], src)
    d = t[~t["same_treatment"]]
    put("refr_diff_min_core", [float(d["min_detectable_core"].min()),
                               float(d["min_detectable_core"].max())], src)
    c = pd.read_csv(TABDIR / "refractory_contrast.csv").set_index("scope")
    for s, r in c.iterrows():
        put(f"refr_contrast_{s}", [float(r["z_difference"]), float(r["p"])],
            src)
    fd = pd.read_csv(TABDIR / "refractory_fdp.csv")
    med = fd.groupby(["gate", "n", "prevalence"])[["fdp", "sensitivity"]] \
        .median().reset_index()
    med.to_csv(TABDIR / "v3_refractory_fdp.csv", index=False)
    for r in med.itertuples():
        put(f"refr_fdp_{r.gate}_n{r.n}_prev{r.prevalence:g}",
            [float(r.fdp), float(r.sensitivity)], src)
    asd = fd[fd["category"] == "idiopathic autism"]
    for r in asd.groupby(["gate", "n", "prevalence"])["fdp"].median() \
            .reset_index().itertuples():
        put(f"refr_fdp_asd_{r.gate}_n{r.n}_prev{r.prevalence:g}",
            float(r.fdp), src)


def survey_floors():
    """The survey papers coded by survey_code.py, and the floor that
    applies to each paper's own selection (adjusted or unadjusted) and
    group size, from the median neurodevelopmental signature
    (design_curve_ndd_raw.csv)."""
    f = TABDIR / "survey_coding.csv"
    if not f.exists():
        return
    src = "survey_coding.csv; design_curve_ndd_raw.csv; survey_code_check.csv"
    c = pd.read_csv(f)
    put("surveycode_n", int(len(c)), src)
    for k, v in c["selection"].value_counts().items():
        put(f"surveycode_selection_{k.replace(' ', '_')}", int(v), src)
    put("surveycode_fc_stated", int(c["fc_cutoff"].notna().sum()), src)
    put("surveycode_fc_median", float(c["fc_cutoff"].median()), src)
    for k, v in c["criterion"].value_counts().items():
        put(f"surveycode_criterion_{k.replace(' ', '_')}", int(v), src)
    has_geo = c["gses"].astype(str).str.contains("GSE")
    put("surveycode_geo", int(has_geo.sum()), src)
    put("surveycode_values_deposited",
        int((c["deposited_values"] == True).sum()), src)  # noqa: E712
    raw = pd.read_csv(TABDIR / "design_curve_ndd_raw.csv")
    grid = sorted(raw["n"].unique())
    med = raw.groupby("n").median(numeric_only=True)
    rows = []
    for r in c.dropna(subset=["n_best"]).itertuples():
        nn = min(grid, key=lambda g: abs(g - r.n_best))
        gate = "fdr05" if r.selection == "adjusted" else "p05"
        row = dict(pmcid=r.pmcid, n=r.n_best, n_grid=nn, gate=gate,
                   criterion=r.criterion)
        for rule in RULES:
            row[f"floor_{rule}"] = med.loc[nn, f"cr_{gate}_{rule}_n"]
            row[f"ceil_{rule}"] = med.loc[nn, f"cr_{gate}_{rule}_c"]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "v3_survey_floors.csv", index=False)
    put("surveyfloor_papers", int(len(t)), src)
    put("surveyfloor_fdr_papers", int((t["gate"] == "fdr05").sum()), src)
    for rule in RULES:
        put(f"surveyfloor_{rule}_median", float(t[f"floor_{rule}"].median()),
            src)
        put(f"surveyfloor_{rule}_iqr",
            [float(t[f"floor_{rule}"].quantile(.25)),
             float(t[f"floor_{rule}"].quantile(.75))], src)
    chk = TABDIR / "survey_code_check.csv"
    if chk.exists():
        k = pd.read_csv(chk)
        for col in ("selection_ok", "fc_ok"):
            put(f"surveycode_check_{col}", [int(k[col].sum()),
                                            int(k[col].notna().sum())], src)


def selection_rules():
    """Floors, ceilings and AUC under each selection rule, over the
    datasets where the rule selects at least 30 genes in the null
    experiments (run_selection_rules.py)."""
    f = TABDIR / "selection_rules.csv"
    if not f.exists():
        return
    t = pd.read_csv(f)
    src = "selection_rules.csv"
    rows = []
    for rule, s in t.groupby("rule"):
        s = s[s["n_selected"] >= 30]
        row = dict(rule=rule, datasets=int(len(s)),
                   genes_median=float(s["n_selected"].median()),
                   auc_median=float(s["auc"].median()))
        for r in RULES:
            row[f"{r}_floor"] = float(s[f"{r}_floor"].median())
            row[f"{r}_ceil"] = float(s[f"{r}_ceil"].median())
        rows.append(row)
        for k, v in row.items():
            if k != "rule":
                put(f"selrule_{rule}_{k}", v, src)
    pd.DataFrame(rows).to_csv(TABDIR / "v3_selection_rules.csv", index=False)


RELIABLE_AUC = 0.8     # pre-specified: gene-level calls "reliable"


def reliability(n):
    """How many datasets, designs and experiments reach the pre-specified
    AUC of 0.8 among the genes a study classifies (at least 30 genes)."""
    src = ("ndd_corpus_results.csv; auc_p05.csv; design_curve_ndd_raw.csv; "
           "cohort_predicted.csv; cohort_calls.csv")
    thr = RELIABLE_AUC
    put("reliable_threshold", thr, "pre-specified")
    for cat, d in (("ndd", n),
                   ("asd", n[n["category"] == "idiopathic autism"]),
                   ("gen", n[n["category"] == "genetic condition"])):
        put(f"reliable_{cat}_p05", int((d["auc_p05"] >= thr).sum()), src)
        put(f"reliable_{cat}_fdr", int((d["emp_ratio_gated"] >= thr).sum()),
            src)
        put(f"reliable_{cat}_n", int(len(d)), src)
    # by signature strength: median true effect above or below 0.5 SD
    for lab, d in (("strong", n[n["G_median_abs_mu"] >= 0.5]),
                   ("weak", n[n["G_median_abs_mu"] < 0.5])):
        put(f"reliable_sig_{lab}_n", int(len(d)), src)
        put(f"reliable_sig_{lab}_p05", int((d["auc_p05"] >= thr).sum()), src)
    raw = pd.read_csv(TABDIR / "design_curve_ndd_raw.csv")
    asd = set(n.loc[n["category"] == "idiopathic autism", "gse"])
    per = raw.groupby(["n", "gse"])[["auc_ratio_p05", "auc_ratio_gated"]] \
        .mean().reset_index()
    rows = []
    for nn, s in per.groupby("n"):
        rows.append(dict(n=int(nn),
                         p05=int((s["auc_ratio_p05"] >= thr).sum()),
                         fdr=int((s["auc_ratio_gated"] >= thr).sum()),
                         p05_asd=int((s.loc[s.gse.isin(asd),
                                            "auc_ratio_p05"] >= thr).sum()),
                         n_datasets=int(s["gse"].nunique())))
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "v3_reliable_by_n.csv", index=False)
    for r in t.itertuples():
        put(f"reliable_design_n{r.n}", [r.p05, r.fdr, r.p05_asd,
                                         r.n_datasets], src)
    p = pd.read_csv(TABDIR / "cohort_predicted.csv")
    c = pd.read_csv(TABDIR / "cohort_calls.csv").set_index("study")
    groups = cohort_groups()
    p = p[p["study"].map(groups).isin(AUTISM_GROUPS)].copy()
    p["obs_n_fdr05"] = p["study"].map(c["obs_n_fdr05"])
    ok_p = p["auc_ratio_p05"] >= thr
    ok_f = (p["auc_ratio_gated"] >= thr) & (p["obs_n_fdr05"] >= 30)
    put("reliable_cohort_p05_exp", int(ok_p.sum()), src)
    put("reliable_cohort_p05_series", int(p.loc[ok_p, "series"].nunique()),
        src)
    put("reliable_cohort_fdr_exp", int(ok_f.sum()), src)
    put("reliable_cohort_fdr_series", int(p.loc[ok_f, "series"].nunique()),
        src)
    put("reliable_cohort_fdr_keys", list(p.loc[ok_f, "study"]), src)
    from ndd_datasets import STUDIES
    species = {s.key: s.species for s in STUDIES}
    mouse = p["study"].map(species) == "mouse"
    put("reliable_cohort_mouse_fdr_exp", int((ok_f & mouse).sum()), src)
    put("reliable_cohort_mouse_n", int(mouse.sum()), src)
    put("reliable_cohort_n_series", int(p["series"].nunique()), src)


def autism_subsets(n):
    """The idiopathic autism datasets against the genetic conditions."""
    src = "ndd_corpus_results.csv; ndd_corpus_curation.csv; auc_p05.csv"
    for cat, key in (("idiopathic autism", "asd"),
                     ("genetic condition", "gen")):
        d = n[n["category"] == cat]
        put(f"{key}_series", int(len(d)), src)
        put(f"{key}_auc_ratio_median", float(d["emp_ratio"].median()), src)
        put(f"{key}_auc_ratio_range", [float(d["emp_ratio"].min()),
                                       float(d["emp_ratio"].max())], src)
        put(f"{key}_auc_p05_median", float(d["auc_p05"].median()), src)
        put(f"{key}_oracle_median", float(d["oracle"].median()), src)
        put(f"{key}_G_median_abs_mu_median",
            float(d["G_median_abs_mu"].median()), src)
        put(f"{key}_G_median_abs_mu_range",
            [float(d["G_median_abs_mu"].min()),
             float(d["G_median_abs_mu"].max())], src)
        put(f"{key}_nDE_median", float(d["n_DE"].median()), src)
        put(f"{key}_min_arm_range", [int(d["min_arm"].min()),
                                     int(d["min_arm"].max())], src)
        for rule in RULES:
            put(f"{key}_floor_{rule}_median",
                float(d[f"emp_cr_p05_{rule}_n"].median()), src)
            put(f"{key}_ceil_{rule}_median",
                float(d[f"emp_cr_p05_{rule}_c"].median()), src)
            band = d[f"emp_cr_p05_{rule}_c"] - d[f"emp_cr_p05_{rule}_n"]
            put(f"{key}_band_{rule}_median", float(band.median()), src)
    # design curve restricted to the idiopathic autism signatures
    raw = pd.read_csv(TABDIR / "design_curve_ndd_raw.csv")
    asd = set(n.loc[n["category"] == "idiopathic autism", "gse"])
    sub = raw[raw["gse"].isin(asd)]
    for nn, s in sub.groupby("n"):
        put(f"asd_design_n{int(nn)}_auc_median",
            float(s["auc_ratio"].median()), "design_curve_ndd_raw.csv")
        put(f"asd_design_n{int(nn)}_auc_range",
            [float(s["auc_ratio"].min()), float(s["auc_ratio"].max())],
            "design_curve_ndd_raw.csv")
        put(f"asd_design_n{int(nn)}_oracle_median",
            float(s["auc_oracle"].median()), "design_curve_ndd_raw.csv")
        put(f"asd_design_n{int(nn)}_gate_available",
            float(s["auc_ratio_gated"].notna().mean()),
            "design_curve_ndd_raw.csv")
        put(f"asd_design_n{int(nn)}_p05_median",
            float(s["auc_ratio_p05"].median()), "design_curve_ndd_raw.csv")
    pd.DataFrame([dict(category=c, gse=r.gse, disorder=r.disorder,
                       auc=r.emp_ratio, G=r.G_median_abs_mu)
                  for c, d in n.groupby("category")
                  for r in d.itertuples()]).to_csv(
        TABDIR / "v3_ndd_categories.csv", index=False)


def bootstrap_cis(n, g, both):
    """95% bootstrap intervals (datasets resampled) for headline medians."""
    src = "corpus results (bootstrap over datasets)"
    for name, d in (("ndd", n), ("general", g), ("all", both)):
        lo, hi = boot_ci(d["emp_ratio"].dropna(), np.median)
        put(f"{name}_auc_ratio_median_ci", [lo, hi], src)
        lo, hi = boot_ci(d["oracle"].dropna(), np.median)
        put(f"{name}_oracle_median_ci", [lo, hi], src)
        ap = d["auc_p05"].dropna()
        lo, hi = boot_ci(ap, np.median)
        put(f"{name}_auc_p05_median_ci", [lo, hi], src)
        for rule in RULES:
            for side, lab in (("n", "floor"), ("c", "ceil")):
                v = d[f"emp_cr_p05_{rule}_{side}"].dropna()
                lo, hi = boot_ci(v, np.median)
                put(f"{name}_{lab}_{rule}_median_ci", [lo, hi], src)


def independent_prediction():
    f = TABDIR / "independent_prediction.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    src = "independent_prediction.csv"
    put("indep_series", int(len(d)), src)
    put("indep_series_ndd", int((d["set"] == "ndd").sum()), src)
    r = np.corrcoef(d["pred"], d["emp"])[0, 1]
    lo, hi = boot_ci(np.c_[d["pred"], d["emp"]],
                     lambda a: np.corrcoef(a[:, 0], a[:, 1])[0, 1])
    put("indep_r", [float(r), lo, hi], src)
    put("indep_mae", float(np.mean(np.abs(d["pred"] - d["emp"]))), src)
    put("indep_bias", float(np.mean(d["pred"] - d["emp"])), src)
    put("indep_m_values", sorted(int(x) for x in d["m"].unique()), src)


def partial_rescue():
    f = TABDIR / "partial_rescue_raw.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    src = "partial_rescue_raw.csv"
    for (model, rho), s in d.groupby(["model", "rho"]):
        for rule in RULES:
            put(f"partial_{model}_rho{rho:g}_{rule}",
                float(s[f"{rule}_pos"].median()), src)
        mean_pos = s[[f"{r}_pos" for r in RULES]].mean(axis=1)
        put(f"partial_{model}_rho{rho:g}_mean", float(mean_pos.median()), src)


def null_gene_shares(n):
    """Shares called rescued among genes WITHOUT a disease effect, at three
    units per arm and the median prior degrees of freedom of the NDD sets:
    what every criterion credits to a gene selected by chance alone."""
    from calls import simulate_rates
    d0 = float(n["d0"].median())
    r = simulate_rates(np.array([0.0]), np.array([1.0]), 3, 3, 3, d0,
                       n_genes=400000, seed=11)
    for rule in RULES:
        put(f"nulls_{rule}", float(100 * (r[f"p05_{rule}_n"] +
                                          r[f"p05_{rule}_c"]) / 2),
            "simulation (calls.simulate_rates), G = point mass at zero")
    put("nulls_d0", d0, "ndd_corpus_results.csv")


def main():
    global CURATED
    cur, n, g, both = load_sets()
    CURATED = set(both["gse"])
    dataset_flow(cur, n, g, both)
    sensitivity(n, g, both)
    null_gene_shares(n)
    autism_subsets(n)
    bootstrap_cis(n, g, both)
    independent_prediction()
    partial_rescue()
    corpus_description(cur, n, g, both)
    resolution(n, g, both)
    prediction(n, g, both)
    call_rates(n, g, both)
    design()
    cohort()
    position_validation()
    cohort_positions()
    cohort_robustness()
    interval_coverage()
    reliability(n)
    real_controls()
    table1_rereads()
    nexmif_design()
    mouse_nulls()
    learned_models()
    stress_tests()
    external_benchmark()
    thesis_variance()
    selection_rules()
    survey_floors()
    refractory_tests()
    replication()
    replication_asd()
    normalisation_check()
    pooled()
    transfer()
    survey()
    (TABDIR / "v3_numbers.json").write_text(json.dumps(NUM, indent=1))
    print(f"{len(NUM)} numbers -> {TABDIR / 'v3_numbers.json'}")


if __name__ == "__main__":
    main()
