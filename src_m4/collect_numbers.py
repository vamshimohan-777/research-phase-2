"""Collect every number quoted in the manuscript into one auditable file.

Each entry records the value and the script that produced it, so any claim in
the paper can be traced back to code.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import DATA_PROC, TABDIR
from theory import (df_inflation_factor, false_rescue_rate, envelope_df,
                    shared_arm_correlation)

N = {}


def put(key, value, source):
    N[key] = {"value": value, "source": source}


# --------------------------------------------------------------- theory
put("corr_balanced", shared_arm_correlation(3, 3, 3), "theory.py")
put("corr_gse290979_design", shared_arm_correlation(9, 6, 8), "theory.py")
put("corr_control_heavy_20_3_3", shared_arm_correlation(20, 3, 3), "theory.py")
put("corr_disease_heavy_3_20_3", shared_arm_correlation(3, 20, 3), "theory.py")
put("frr_table_n334",
    {f"delta_over_sigma={d}": {f"r={r}": false_rescue_rate(r, d, 1.0, 3, 3, 4)
                               for r in (0.25, 0.5, 0.75, 0.9, 1.0)}
     for d in (0.5, 0.865, 1.0, 1.577, 2.553, 5.0)}, "theory.py")
put("df_inflation_2donor_3rep", df_inflation_factor(2, 3), "theory.py")
put("df_inflation_3donor_3rep", df_inflation_factor(3, 3), "theory.py")

# ----------------------------------------------------------- calibration
cal = json.loads((DATA_PROC / "calibration.json").read_text())["meta"]
put("n_genes_after_filter", cal["n_genes"], "calibrate.py")
put("n_samples", cal["n_samples"], "calibrate.py")
put("median_sigma_between_donor", cal["median_sigma_between"], "calibrate.py")
put("median_sigma_within_donor", cal["median_sigma_within"], "calibrate.py")
put("var_ratio_between_over_within", cal["var_ratio_between_within"],
    "calibrate.py")
put("delta_over_sigma_median", cal["delta_over_sigma_quantiles"]["0.5"],
    "calibrate.py")
put("delta_over_sigma_p75", cal["delta_over_sigma_quantiles"]["0.75"],
    "calibrate.py")
put("delta_over_sigma_p90", cal["delta_over_sigma_quantiles"]["0.9"],
    "calibrate.py")

# ------------------------------------------------------------- selection
sel = pd.read_csv(TABDIR / "selection_rule_effect.csv", index_col=0)
for unit in ("replicate", "donor"):
    s = sel[sel["unit"] == unit]
    put(f"selection_{unit}",
        {r: {"false_rescue_50": float(s.loc[r, "false_rescue_50"]),
             "false_rescue_90": float(s.loc[r, "false_rescue_90"]),
             "missed_rescue": float(s.loc[r, "missed_rescue"]),
             "n_selected": float(s.loc[r, "n_selected"])}
         for r in s.index}, "run_selection.py")

# ------------------------------------------------------------- benchmark
env = pd.read_csv(TABDIR / "benchmark_real_design_envelope.csv",
                  index_col=[0, 1])
put("benchmark_real_design_envelope_truth",
    {f"{u}|{m}": {c: (None if not np.isfinite(env.loc[(u, m), c])
                      else float(env.loc[(u, m), c]))
                  for c in ("call_rate", "acc", "false_restored",
                            "false_refractory", "prec_restored",
                            "rec_restored", "prec_refractory", "df_used")}
     for (u, m) in env.index}, "run_benchmark.py")

res = pd.read_csv(TABDIR / "design_resolution.csv")
put("design_resolution",
    res.to_dict(orient="records"), "run_benchmark.py")

# ------------------------------------------------------------------ SMA
ev = pd.read_csv(TABDIR / "label_conflict_evidence.csv")
put("sma_n_label_conflict", int(ev["label_conflict"].sum()), "run_sma.py")
put("sma_de_replicate_fdr05", 782, "run_sma.py")
put("sma_de_donor_fdr05", 10, "run_sma.py")
put("sma_de_ratio", 782 / 10, "run_sma.py")
put("sma_published_de", {"up": 666, "down": 463, "total": 1129},
    "Faravelli et al. 2025, as reported")
put("sma_floor_k_replicate", 0.826, "run_sma.py")
put("sma_floor_k_donor", 1.777, "run_sma.py")
put("sma_median_mmin_replicate", 1.466, "run_sma.py")
put("sma_median_mmin_donor", 2.628, "run_sma.py")
put("sma_certifiable_k1_replicate", {"n": 2570, "pct": 13.99}, "run_sma.py")
put("sma_certifiable_k1_donor", {"n": 0, "pct": 0.0}, "run_sma.py")
put("sma_disease_axis_perm_p", 0.934, "run_label_resolution.py")
put("sma_disease_axis_AB_over_sep", 0.010, "run_label_resolution.py")
put("sma_smn2_A_minus_B_log2", 0.3380, "run_label_resolution.py")
put("sma_smn2_fold", 2 ** 0.3380, "run_label_resolution.py")
put("sma_smn2_perm_p", 0.0011, "run_label_resolution.py")
put("sma_smn2_t_p", 0.0003, "run_label_resolution.py")
put("sma_smn2_per_donor", {"S2": 0.3980, "S3": 0.2780},
    "run_label_resolution.py")
put("sma_label_swap_agreement_pct",
    {"Venn": 41.1, "Ratio": 71.2, "Ratio+CI": 80.0, "Envelope": 64.7},
    "run_sma.py")

counts = pd.read_csv(TABDIR / "sma_classification_counts.csv",
                     header=[0, 1], index_col=0)
put("sma_classification_counts",
    {f"{u}|{m}": {k: (0 if not np.isfinite(counts.loc[k, (u, m)])
                      else int(counts.loc[k, (u, m)]))
                  for k in counts.index}
     for (u, m) in counts.columns}, "run_sma.py")

(TABDIR / "key_numbers.json").write_text(json.dumps(N, indent=2))

print(f"{len(N)} entries -> {TABDIR / 'key_numbers.json'}\n")
for k, v in N.items():
    val = v["value"]
    if isinstance(val, (int, float)):
        print(f"  {k:<42} {val:>12.4f}")
    elif isinstance(val, dict) and len(val) <= 4:
        print(f"  {k:<42} {val}")
    else:
        print(f"  {k:<42} [{type(val).__name__}]")

# ------------------------------------------------------------------ audit
from theory import conditional_false_normalisation_rate as _cfnr

put("audit_xlmtm_design", {"n_H": 2, "n_D": 3, "n_T": 2,
                           "threshold": "unadjusted p<0.05 + FC>2",
                           "reported_rescued_pct": 52.1},
    "run_audit.py / Dupont et al. 2019 as reported")
put("audit_xlmtm_null_expectation",
    {f"delta={d}": _cfnr(d, 1.0, 2, 3, 2, crit=1.959963985)
     for d in (0.5, 1.0, 1.5, 2.0, 3.0)}, "run_audit.py")
put("audit_threshold_paradox_delta1_n232",
    {lab: _cfnr(1.0, 1.0, 2, 3, 2, crit=c)
     for c, lab in [(1.645, "p<0.10"), (1.96, "p<0.05"), (2.58, "p<0.01"),
                    (3.0, "FDR-ish"), (3.5, "strict FDR")]}, "run_audit.py")
put("audit_sma_null_expectation_delta1", _cfnr(1.0, 1.0, 3, 2, 2, crit=3.0),
    "run_audit.py")
put("audit_rett_reported", {"brainstem_pct": 64.6, "hippocampus_pct": 84.1,
                            "n_reported_for_rnaseq": False,
                            "data_deposited": False},
    "Gogliotti et al. 2022 as reported")

(TABDIR / "key_numbers.json").write_text(json.dumps(N, indent=2))
print(f"\n+ audit entries; total {len(N)} -> {TABDIR / 'key_numbers.json'}")

# ------------------------------------------------------------- NDD cohort
_coh = pd.read_csv(TABDIR / "ndd_cohort.csv")
put("cohort_n_studies", int(len(_coh)), "run_ndd_cohort.py")
put("cohort_n_disorders", int(_coh["disorder"].nunique()), "run_ndd_cohort.py")
put("cohort_n_series", int(_coh["accession"].nunique()), "run_ndd_cohort.py")
put("cohort_resolution_floor_range",
    [float(_coh["resolution_floor_sd"].min()),
     float(_coh["resolution_floor_sd"].max())], "run_ndd_cohort.py")
put("cohort_studies_certifying_any_gene_at_k1",
    int((_coh["pct_certifiable_k1"] > 0).sum()), "run_ndd_cohort.py")
put("cohort_fnr_at_1sd_range",
    [float(_coh["fnr_at_1sd"].min()), float(_coh["fnr_at_1sd"].max())],
    "run_ndd_cohort.py")
put("cohort_median_delta_over_sigma_range",
    [float(_coh["median_delta_over_sigma"].min()),
     float(_coh["median_delta_over_sigma"].max())], "run_ndd_cohort.py")
put("cohort_corr_range",
    [float(_coh["corr_delta_tau"].min()), float(_coh["corr_delta_tau"].max())],
    "run_ndd_cohort.py")
put("cohort_total_Restored_by_measure",
    {m: int(_coh[f"{m}_Restored"].sum())
     for m in ("Venn", "Ratio", "Ratio+CI", "DESeq2", "Envelope")},
    "run_ndd_cohort.py")
put("cohort_studies_with_under_12_DE",
    int((_coh["n_DE_fdr05"] < 12).sum()), "run_ndd_cohort.py")

(TABDIR / "key_numbers.json").write_text(json.dumps(N, indent=2))
print(f"+ cohort entries; total {len(N)}")

# ----------------------------------------------- real-data nulls (revision)
_sep = pd.read_csv(TABDIR / "rho_separation.csv")
_sh = pd.read_csv(TABDIR / "sham_nulls.csv")
_mg = pd.read_csv(TABDIR / "margins_and_pi.csv")
_dr = pd.read_csv(TABDIR / "direction_two_sided.csv", index_col=0)
_a = _sh[_sh["mode"] == "complete"]
_b = _sh[_sh["mode"] == "none"]

put("sham_auc_values", sorted(round(float(x), 3) for x in _sep["auc"]),
    "run_separation.py")
put("sham_auc_mean", float(_sep["auc"].mean()), "run_separation.py")
put("sham_overlap_range",
    [float(_sep["frac_unrescued_inside_rescued_90pct"].min()),
     float(_sep["frac_unrescued_inside_rescued_90pct"].max())],
    "run_separation.py")
put("sham_missed_rescue_range",
    [float(_a["ratio_err"].min()), float(_a["ratio_err"].max())],
    "run_sham.py")
put("sham_overcorrected_tail_range",
    [float(_a["ratio_err_upper"].min()), float(_a["ratio_err_upper"].max())],
    "run_sham.py")
put("sham_false_rescue_range",
    [float(_b["ratio_err"].min()), float(_b["ratio_err"].max())],
    "run_sham.py")
put("sham_false_restored_by_measure",
    {m: float(_b[f"{m}_false"].mean())
     for m in ("Venn", "Ratio", "Ratio+CI", "DESeq2", "Envelope")},
    "run_sham.py")
put("direction_two_sided",
    {r: {"below_half": float(_dr.loc[r, "below_half"]),
         "above_1p5": float(_dr.loc[r, "above_1p5"])} for r in _dr.index},
    "run_direction.py")
put("pi_corrected_k2_range",
    [float(_mg["pi_corrected_k2.0"].min()),
     float(_mg["pi_corrected_k2.0"].max())], "run_margins.py")
put("pi_naive_over_corrected_k2_range",
    [float((_mg["pi_naive_k2.0"] / _mg["pi_corrected_k2.0"]).min()),
     float((_mg["pi_naive_k2.0"] / _mg["pi_corrected_k2.0"]).max())],
    "run_margins.py")
put("certifiable_by_margin",
    {f"k={k}": [float(_mg[f'certifiable_k{k}'].min() * 100),
                float(_mg[f'certifiable_k{k}'].max() * 100)]
     for k in (1.0, 1.5, 2.0, 3.0)}, "run_margins.py")
put("restored_actually_passing_by_margin",
    {f"k={k}": [int(_mg[f'restored_k{k}'].min()),
                int(_mg[f'restored_k{k}'].max())]
     for k in (1.0, 1.5, 2.0, 3.0)}, "run_margins.py")

(TABDIR / "key_numbers.json").write_text(json.dumps(N, indent=2))
print(f"+ revision entries; total {len(N)}")

# --------------------------------------------- validity threshold (revision 2)
_val = pd.read_csv(TABDIR / "validity.csv")
_gat = pd.read_csv(TABDIR / "separation_gated.csv")
_brd = pd.read_csv(TABDIR / "sham_broad.csv")

put("validity_n_series", int(len(_val)), "run_validity.py")
_base = _val["disorder"].str.replace(r" *\(.*\)", "", regex=True)
put("validity_n_disorders", int(_base.nunique()), "run_validity.py")
put("validity_disorders", sorted(set(_base)), "run_validity.py")
put("validity_corr_logDE_vs_auc_all",
    float(np.corrcoef(np.log10(_val["n_DE"] + 1), _val["auc_all"])[0, 1]),
    "run_validity.py")
_hi = _val[_val["n_DE"] >= 500]
_lo = _val[_val["n_DE"] < 500]
put("validity_gated_auc_above_threshold",
    [float(_hi["auc_gated"].min()), float(_hi["auc_gated"].max())],
    "run_validity.py")
put("validity_auc_all_below_threshold",
    [float(_lo["auc_all"].min()), float(_lo["auc_all"].max())],
    "run_validity.py")
put("validity_table",
    _val[["series", "disorder", "n_DE", "auc_all", "auc_gated"]]
    .to_dict(orient="records"), "run_validity.py")
_c = pd.read_csv(TABDIR / "ndd_cohort.csv")
_n_below = int((_c["n_DE_fdr05"] < 500).sum()) + 1   # + the organoid series
put("cohort_studyarms_below_threshold",
    {"below": _n_below, "total": int(len(_c)) + 1}, "run_validity.py")
put("gated_auc_by_filter",
    _gat.pivot_table(index="study", columns="gate", values="auc")
    .round(3).to_dict(), "run_separation_gated.py")

(TABDIR / "key_numbers.json").write_text(json.dumps(N, indent=2))
print(f"+ validity entries; total {len(N)}")
