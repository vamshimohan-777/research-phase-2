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

from config import LOGS, TABDIR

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
                row = dict(set=name, gate=gate, rule=rule, n=int(ok.sum()),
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
        near = v[(v["band_mean"] - band).abs() <= 0.1]["err"].dropna()
        lo = pos - float(near.quantile(.975))
        hi = pos - float(near.quantile(.025))
        row = dict(study=study, position=pos, band=band, lo=lo, hi=hi,
                   n_validation=len(near),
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
    cur, n, g, both = load_sets()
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
