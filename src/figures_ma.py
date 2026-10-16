"""Figures for the Molecular Autism manuscript (five main, four supplementary).

The panels are those of figures_v3.py regrouped around the genes studies
classify (disease genes) and the autism treatment experiments.

    FIG_OUT=molecular_autism FIG_W=6.69 python figures_ma.py          all
    FIG_OUT=molecular_autism FIG_W=6.69 python figures_ma.py 2 S1     some
"""
from __future__ import annotations

import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

import figures_v3 as F
from config import TABDIR
from figures_v3 import (ASD_C, BLUE, FIG_W, GEN_C, GREY, GRID, INK, INK2, INK3,
                        NDD_C, ORANGE, RULE_C, RULE_LAB, RULE_SHORT, RULES,
                        load_sets, numbers, save, tidy, title)


def _cats(n):
    return (n[n["category"] != "idiopathic autism"],
            n[n["category"] == "idiopathic autism"])


# ------------------------------------------------- Figure 2  disease genes
def fig2():
    """How many genes an experiment resolves: by selection threshold, by
    group size and by true effect; whether trained classifiers or the
    likelihood ratio improve on it; and what it is in idiopathic autism."""
    n, g, both = load_sets()
    N = numbers()
    n_gen, n_asd = _cats(n)
    asd_ids = set(n_asd["gse"])
    ndd_ids = set(n["gse"])
    fig = plt.figure(figsize=(FIG_W, 5.3))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.46,
                          hspace=0.75)
    thr = pd.read_csv(TABDIR / "v3_thresholds.csv")
    thr = thr[thr["set"] == "ndd"]

    # (a) by selection threshold, each dataset at its largest size
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    gates = [("p05", "p\n< 0.05"), ("lfsr10", "lfsr\n< 0.1"),
             ("q20", "FDR\n< 0.2"), ("q10", "FDR\n< 0.1"),
             ("q05", "FDR\n< 0.05")]
    counts = []
    top = thr[thr["m"] == thr["mmax"]]
    rng = np.random.default_rng(4)
    for i, (gate, _) in enumerate(gates):
        s = top[(top["gate"] == gate) & top["ok30"]]
        asd = s["gse"].isin(asd_ids).to_numpy()
        x = i + rng.uniform(-0.14, 0.14, len(s))
        ax.scatter(x[~asd], s["auc"][~asd], s=7, color=NDD_C, lw=0,
                   alpha=0.85, zorder=3)
        ax.scatter(x[asd], s["auc"][asd], s=12, color=ASD_C, marker="^",
                   lw=0, zorder=4)
        if len(s):
            ax.plot([i - 0.24, i + 0.24], [s["auc"].median()] * 2, color=INK,
                    lw=1.4, zorder=5)
        counts.append(len(s))
    ax.axhline(0.8, color=INK3, lw=0.7, ls="--")
    ax.set_xticks(range(len(gates)), [f"{lab}\n({k})" for (_, lab), k in
                                      zip(gates, counts)], fontsize=5.3)
    ax.set_xlim(-0.6, len(gates) - 0.4)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("separation of complete\nfrom no rescue (AUC)")
    title(ax, "a", "Selection threshold")

    # (b) by units per group: measured within the same datasets, predicted
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    p05 = thr[thr["gate"] == "p05"]
    big = p05.groupby("gse")["m"].max()
    big = big[big >= 4].index
    w = p05[p05["gse"].isin(big)].pivot_table(index="gse", columns="m",
                                              values="auc")
    for gse, row in w.iterrows():
        c = ASD_C if gse in asd_ids else NDD_C
        ax.plot(row.index, row.values, color=c, lw=0.5, alpha=0.3)
    for ids, c, mk, lab in ((set(w.index) - asd_ids, NDD_C, "o",
                             "genetic, measured"),
                            (set(w.index) & asd_ids, ASD_C, "^",
                             "idiopathic, measured")):
        med = w.loc[sorted(ids)].median()
        ax.plot(med.index, med.values, color=c, lw=1.6, marker=mk, ms=3,
                label=f"{lab} ({len(ids)})")
    d = pd.read_csv(TABDIR / "v3_design_ndd.csv")
    d = d[d["n"] <= 12]
    ax.plot(d["n"], d["p05_med"], color=INK2, lw=1.0, ls=":",
            label="predicted, all 26")
    ax.axhline(0.8, color=INK3, lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 6, 8, 12], ["2", "3", "4", "6", "8", "12"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("units per group")
    ax.set_ylabel("AUC (disease genes, p < 0.05)")
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="lower right", fontsize=4.8, handlelength=1.4,
              frameon=True, framealpha=0.9, edgecolor="none")
    title(ax, "b", "Group size")

    # (c) by true effect size (simulated from the 26 distributions)
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax)
    dt = pd.read_csv(TABDIR / "design_table.csv")
    dt = dt[dt["prevalence"] == dt["prevalence"].min()]
    bins = [("0.0", "<0.25"), ("0.25", "0.25-\n0.75"), ("0.75", "0.75-\n1.25"),
            ("1.25", "1.25-\n1.75"), ("1.75", ">1.75")]
    for nn, c in ((3, ORANGE), (6, BLUE)):
        s = dt[dt["n"] == nn]
        ax.plot(range(len(bins)), [s[f"auc_bin_{b}"].median() for b, _ in bins],
                color=c, marker="o", ms=3, lw=1.3, label=f"{nn} per group")
    s3 = dt[dt["n"] == 3]
    sh = np.array([s3[f"share_bin_{b}"].mean() for b, _ in bins])
    sh = sh / sh.sum()
    ax.axhline(0.8, color=INK3, lw=0.7, ls="--")
    ax.set_xticks(range(len(bins)), [f"{lab}\n{v * 100:.0f}%" for (_, lab), v
                                     in zip(bins, sh)], fontsize=5.2)
    ax.set_xlabel("true |disease effect| (residual SD);\nshare of genes at 3 per group",
                  fontsize=6)
    ax.set_ylabel("AUC (disease genes, p < 0.05)")
    ax.set_ylim(0.38, 1.02)
    ax.legend(loc="upper left", fontsize=5.2)
    title(ax, "c", "True effect size")

    # (d) trained classifiers and the likelihood ratio
    ml = pd.read_csv(TABDIR / "ml_calls_by_dataset.csv")
    ax = fig.add_subplot(gs[1, 0])
    tidy(ax, grid="both")
    for mask, c, z in ((~ml["gse"].isin(ndd_ids), GEN_C, 2),
                       (ml["gse"].isin(ndd_ids - asd_ids), NDD_C, 3),
                       (ml["gse"].isin(asd_ids), ASD_C, 4)):
        dd = ml[mask]
        ax.scatter(dd["rho"], dd["boosted trees"], s=8, color=c, lw=0,
                   alpha=0.8, zorder=z)
    lr = thr[(thr["gate"] == "p05") & (thr["m"] == thr["mmax"]) &
             thr["ok30"]]
    ax.scatter(lr["auc"], lr["auc_llr"], s=12, marker="x", color=INK,
               lw=0.7, zorder=5, label="likelihood ratio (NDD)")
    ax.plot([0.15, 1], [0.15, 1], color=INK3, lw=0.8)
    ax.text(0.04, 0.97,
            "median gain over the rescue fraction:\n"
            f"boosted trees {N['mlcalls_boosted_trees_gain_median']:+.3f}, "
            f"neural net {N['mlcalls_neural_network_gain_median']:+.3f}\n"
            f"logistic {N['mlcalls_logistic_gain_median']:+.3f}, "
            f"likelihood ratio "
            f"{N['thr_ndd_max_p05_llr_minus_ratio']:+.3f}\n"
            f"labels shuffled: AUC {N['mlcalls_permuted_median']:.2f}",
            transform=ax.transAxes, va="top", fontsize=4.6)
    ax.set_xlim(0.15, 1)
    ax.set_ylim(0.15, 1)
    ax.set_xlabel("rescue fraction (AUC)")
    ax.set_ylabel("trained classifier or\nlikelihood ratio (AUC)")
    ax.legend(loc="lower right", fontsize=5.0, handletextpad=0.2)
    title(ax, "d", "Better statistics")

    # (e) by signature strength
    ax = fig.add_subplot(gs[1, 1])
    tidy(ax, grid="both")
    for dd, c, lab, z in ((g, GEN_C, f"other ({len(g)})", 2),
                          (n_gen, NDD_C, f"genetic NDD ({len(n_gen)})", 3),
                          (n_asd, ASD_C, f"idiopathic ({len(n_asd)})", 4)):
        ax.scatter(dd["G_median_abs_mu"], dd["auc_p05"], s=8, color=c,
                   alpha=0.85, lw=0, label=lab, zorder=z)
    ax.axhline(0.5, color=INK3, lw=0.7)
    ax.set_xscale("log")
    ax.set_ylim(0.15, 1.02)
    ax.set_xlabel("signature strength\n(median true |effect|, SD)")
    ax.set_ylabel("AUC (disease genes, p < 0.05)")
    ax.legend(loc="lower right", fontsize=5.0, handletextpad=0.2,
              borderaxespad=0.2)
    title(ax, "e", "Signature strength")

    # (f) genes with a resolvable effect, and autism risk genes
    gsets = pd.read_csv(TABDIR / "gene_sets.csv")
    ax = fig.add_subplot(gs[1, 2])
    tidy(ax)
    rng = np.random.default_rng(5)
    for i, (cat, c, mk) in enumerate((("idiopathic autism", ASD_C, "^"),
                                      ("genetic condition", NDD_C, "o"))):
        s = gsets[gsets["category"] == cat]
        x = i + rng.uniform(-0.12, 0.12, len(s))
        ax.scatter(x - 0.1, s["all_p_big"] * 100 + 0.01, s=10, color=c,
                   marker=mk, lw=0, zorder=3)
        ax.scatter(x + 0.1, s["sfari_any_p_big"] * 100 + 0.01, s=10,
                   facecolor="none", edgecolor=c, marker="D", lw=0.6,
                   zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.008, 150)
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0", "0.1", "1", "10", "100"])
    ax.set_xticks([0, 1], ["idiopathic\nautism (5)", "genetic\n(21)"],
                  fontsize=6)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("genes with |effect| of at\nleast 1 SD (%, posterior)")
    ax.scatter([], [], color=INK2, s=8, label="all genes")
    ax.scatter([], [], facecolor="none", edgecolor=INK2, marker="D", s=8,
               label="SFARI genes")
    ax.legend(loc="upper left", fontsize=5.2, handletextpad=0.2)
    title(ax, "f", "Resolvable genes")
    save(fig, "Fig2")


# ------------------------------------------- Figure 3  floors, calibration
def fig3():
    """What an untreated group is credited with, by threshold; and what can
    be estimated instead: the empirical-Bayes share and calibrated lists."""
    n, g, both = load_sets()
    fig = plt.figure(figsize=(FIG_W, 4.9))
    gs = fig.add_gridspec(2, 3, hspace=0.66, wspace=0.46,
                          width_ratios=[1.0, 1.0, 1.0])

    # (a) floors and ceilings in the 26 datasets at p < 0.05
    ax = fig.add_subplot(gs[0, :2])
    tidy(ax)
    rng = np.random.default_rng(2)
    for i, rule in enumerate(RULES):
        f = n[f"emp_cr_p05_{rule}_n"] * 100
        c = n[f"emp_cr_p05_{rule}_c"] * 100
        jit = rng.uniform(-0.08, 0.08, len(n))
        asd = (n["category"] == "idiopathic autism").to_numpy()
        for a, b, j in zip(f, c, jit):
            ax.plot([i - 0.17 + j, i + 0.17 + j], [a, b], color=GREY,
                    lw=0.5, alpha=0.7)
        ax.scatter((i - 0.17 + jit)[~asd], f[~asd], s=7, color=ORANGE, lw=0,
                   zorder=3)
        ax.scatter((i + 0.17 + jit)[~asd], c[~asd], s=7, color=BLUE, lw=0,
                   zorder=3)
        ax.scatter((i - 0.17 + jit)[asd], f[asd], s=12, color=ORANGE,
                   marker="^", edgecolor=ASD_C, lw=0.6, zorder=4)
        ax.scatter((i + 0.17 + jit)[asd], c[asd], s=12, color=BLUE,
                   marker="^", edgecolor=ASD_C, lw=0.6, zorder=4)
        ax.plot([i - 0.32, i - 0.02], [f.median()] * 2, color=INK, lw=1.4)
        ax.plot([i + 0.02, i + 0.32], [c.median()] * 2, color=INK, lw=1.4)
    ax.set_xticks(range(len(RULES)), [RULE_LAB[r] for r in RULES],
                  fontsize=6.2)
    ax.set_ylabel("disease genes called\nrescued (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.5, 4.9)
    ax.scatter([], [], color=ORANGE, s=10, label="untreated (floor)")
    ax.scatter([], [], color=BLUE, s=10, label="healthy (ceiling)")
    ax.scatter([], [], color="white", edgecolor=ASD_C, marker="^", s=12,
               lw=0.8, label="idiopathic autism")
    ax.legend(loc="upper right", fontsize=5.6, handletextpad=0.2)
    title(ax, "a", f"Floors and ceilings, {len(n)} NDD datasets (p < 0.05)")

    # (b) floors by selection threshold
    thr = pd.read_csv(TABDIR / "v3_thresholds.csv")
    thr = thr[(thr["set"] == "ndd") & (thr["m"] == thr["mmax"]) &
              thr["ok30"]]
    gates = [("p05", "p\n<.05"), ("lfsr10", "lfsr\n<.1"),
             ("q20", "FDR\n<.2"), ("q10", "FDR\n<.1"), ("q05", "FDR\n<.05")]
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax)
    for rule in RULES:
        med = [thr.loc[thr["gate"] == gt, f"floor_{rule}"].median() * 100
               for gt, _ in gates]
        ax.plot(range(len(gates)), med, color=RULE_C[rule], marker="o",
                ms=2.6, lw=1.2, label=RULE_SHORT[rule])
    ax.set_xticks(range(len(gates)), [lab for _, lab in gates], fontsize=5.6)
    ax.set_ylabel("floor (%, median)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=4.8, handlelength=1.2,
              borderaxespad=0.1)
    title(ax, "b", "Floor by threshold")

    # (c) known partial rescue: calibrated position and EB share
    v = pd.read_csv(TABDIR / "eb_validation_raw.csv")
    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    pis = sorted(v["pi"].unique())
    for j, (col, c, lab) in enumerate((("position", GREY, "calibrated "
                                        "position"),
                                       ("pi_ebk", BLUE, "empirical-Bayes "
                                        "share"))):
        data = [v.loc[v["pi"] == p_, col].dropna().clip(-1.5, 2.5)
                for p_ in pis]
        pos_ = np.array(pis) + (j - 0.5) * 0.07
        bp = ax.boxplot(data, positions=pos_, widths=0.06,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.0),
                        whiskerprops=dict(color=c, lw=0.7),
                        capprops=dict(color=c, lw=0.7))
        for b in bp["boxes"]:
            b.set(facecolor=mpl.colors.to_rgba(c, 0.4), edgecolor=c, lw=0.7)
        ax.plot([], [], color=c, lw=4, alpha=0.6, label=lab)
    ax.plot([-0.1, 1.1], [-0.1, 1.1], color=INK3, lw=0.8)
    ax.set_xticks(pis, [f"{p_:g}" for p_ in pis])
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-1.0, 2.0)
    ax.set_xlabel("true fraction of genes rescued")
    ax.set_ylabel("estimate")
    ax.legend(loc="upper left", fontsize=5.2, handlelength=1.2)
    title(ax, "c", "Known partial rescue")

    # (d) precision by band
    p = pd.read_csv(TABDIR / "v3_eb_precision.csv")
    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    mid = (p["lo"] + p["hi"]) / 2
    wd = (p["hi"] - p["lo"]) * 0.42
    ax.bar(mid - wd / 2, p["sd_pos"].clip(upper=1.0), width=wd, color=GREY,
           edgecolor="white", label="calibrated position")
    ax.bar(mid + wd / 2, p["sd_ebk"].clip(upper=1.0), width=wd, color=BLUE,
           edgecolor="white", label="empirical-Bayes share")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("band between floor and ceiling")
    ax.set_ylabel("error of one experiment (SD)")
    ax.legend(loc="upper right", fontsize=5.2)
    title(ax, "d", "Precision")

    # (e) refractory lists: share in truth rescued, by units per group
    dt = pd.read_csv(TABDIR / "v3_design_table.csv")
    dt = dt[(dt["category"] == "all") & (dt["prevalence"] == 0.1)]
    ax = fig.add_subplot(gs[1, 2])
    tidy(ax)
    for col, c, lab in (("p05_rescued", ORANGE, "p < 0.05 list"),
                        ("fdr_rescued", INK2, "FDR < 0.05 list"),
                        ("eb_rescued", BLUE, "empirical-Bayes list")):
        ax.plot(dt["n"], dt[col] * 100, color=c, marker="o", ms=2.6, lw=1.2,
                label=lab)
    ax.axhline(10, color=BLUE, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 6, 8, 12], ["2", "3", "4", "6", "8", "12"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("units per group")
    ax.set_ylabel("refractory list in truth\nrescued (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=5.0)
    title(ax, "e", "Refractory lists")
    save(fig, "Fig3")


# --------------------------------------------- Figure 4  treatment cohort
GOLD_C = "#b07d00"
# extra treated-group variance (multiples of the variance of its mean) at
# which a treated group differs from both reference groups for reasons other
# than rescue: 8 to 20 in every single-clone or other-batch control, at most
# 5 in the others (Results; Table S36)
TAU_FLAG = 8
GROUP_C = {"autism-syndromic": ORANGE, "autism-environmental": ASD_C,
           "related": GOLD_C, "control": INK3, "reference": BLUE}
# sections top to bottom: (heading, [(key, label)])
COHORT_SECTIONS = [
    ("Autism-associated syndromes, mice", [
        ("rtt_aav_cx", r"Rett, cortex: AAV9 $\it{MECP2}$"),
        ("rtt_aav_hip", r"Rett, hippocampus: AAV9 $\it{MECP2}$"),
        ("rtt_ngf", "Rett, cortex: NGF"),
        ("dup_rescue", r"$\it{MECP2}$ dup., hippocampus: transgene excision"),
        ("dup_aso4", r"$\it{MECP2}$ dup., hippocampus: ASO, 4 weeks"),
        ("dup_aso8", r"$\it{MECP2}$ dup., hippocampus: ASO, 8 weeks"),
        ("dup_aso", r"$\it{MECP2}$ dup. (humanised), hippocampus: ASO"),
        ("shank3_unc", r"$\it{Shank3}$, PFC: UNC0642"),
        ("shank3_cbd", r"$\it{Shank3}$, hippocampus: cannabidiol"),
        ("fxs_ra", "Fragile X, brain: retinoic acid"),
        ("fxs_cbd", "Fragile X, hippocampus: cannabidiol"),
        ("fxs_nutlin", "Fragile X, hippocampus: Nutlin-3"),
        ("fxs_il17", "Fragile X, cerebellum: IL-17A induction"),
        ("fxs_rimonabant", "Fragile X, synaptoneurosomes: rimonabant"),
        ("dravet_cx", r"Dravet, cortex: $\it{Scn1a}$ reactivation"),
        ("dravet_hip", r"Dravet, hippocampus: $\it{Scn1a}$ reactivation"),
        ("syngap1_ttk21", r"$\it{Syngap1}$, hippocampus: CSP-TTK21"),
        ("arid1b_fluox", r"$\it{Arid1b}$, brain: fluoxetine"),
    ]),
    ("Autism-associated syndromes, human cells", [
        ("rtt_t158m_e2ko", r"Rett T158M neurons: $\it{MECP2}$ exon 2 deletion"),
        ("cdkl5_abe1", r"$\it{CDKL5}$ neurons: base editing, batch 1"),
        ("cdkl5_abe2", r"$\it{CDKL5}$ neurons: base editing, batch 2"),
        ("tsc2_eft508", r"$\it{TSC2}$ progenitors: eFT-508"),
        ("tsc1_rapa", r"$\it{TSC1}$ progenitors: rapamycin"),
        ("kdm5c_wnt16", r"$\it{KDM5C}$ neurons: Wnt inhibition, day 16"),
        ("kdm5c_wnt32", r"$\it{KDM5C}$ neurons: Wnt inhibition, day 32"),
    ]),
    ("Idiopathic and environmental models, mice", [
        ("btbr_asiv", "BTBR, PFC: astragaloside IV"),
        ("mia_plx_hpc_f", "MIA, hippocampus, female: PLX5622"),
        ("mia_plx_hpc_m", "MIA, hippocampus, male: PLX5622"),
        ("mia_plx_pfc_f", "MIA, PFC, female: PLX5622"),
        ("mia_plx_pfc_m", "MIA, PFC, male: PLX5622"),
        ("vpa_notch", r"Valproate, forebrain: $\it{Notch1/2}$ deletion"),
    ]),
    ("Down syndrome, mice", [
        ("ds_lam_cx", "Down, cortex: lamivudine"),
        ("ds_lam_hip", "Down, hippocampus: lamivudine"),
    ]),
    ("Negative control", [
        ("top1_topotecan", r"$\it{Top1}$ loss, neurons: topotecan"),
    ]),
    ("SMA reference", [
        ("sma_nusinersen", "SMA, spinal cord: nusinersen"),
        ("sma_ms023", "SMA, spinal cord: MS023"),
        ("sma_cdna", r"SMA, spinal cord: $\it{Smn1}$ cDNA"),
        ("sma_hiti", "SMA, spinal cord: HITI editing"),
        ("sma_harmine", "SMA, muscle: harmine"),
        ("sma_organoid", "SMA organoids, human (resolution only)"),
    ]),
]


def fig4():
    """Forest plot: one row per treatment experiment. (a) how many genes pass
    a corrected filter, by the moderated t test and by DESeq2; (b) the
    calibrated position with its interval. The predicted resolution and the
    shares behind each position are in Additional file 1 (Tables S17, S18).

    The spinal muscular atrophy reference experiments are a different
    condition, kept as a reference in the supplement rather than here.
    """
    from analyse_v3 import CONFOUNDED, UNINFORMATIVE_BAND, cohort_groups
    groups = cohort_groups()
    p = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index("study")
    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv").set_index("study")
    f_ds = TABDIR / "deseq2_cohort.csv"
    ds = (pd.read_csv(f_ds).set_index("study") if f_ds.exists()
          else pd.DataFrame())

    rows, heads, y = [], [], 0.0
    for head, items in COHORT_SECTIONS:
        if head.startswith("SMA"):
            continue
        items = [(k, lab) for k, lab in items if k in p.index]
        if not items:
            continue
        heads.append((y, head))
        y += 1.1
        for k, lab in items:
            rows.append((y, k, lab))
            y += 1.0
        y += 0.3
    ymax = y
    fig = plt.figure(figsize=(FIG_W, 0.112 * ymax + 1.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.55, 1.0, 1.0], wspace=0.08,
                          left=0.36, right=0.985, top=0.955, bottom=0.075)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axes:
        tidy(ax, grid="x")
        ax.set_ylim(ymax - 0.2, -0.8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for yy, _ in heads:
            ax.axhspan(yy - 0.55, yy + 0.55, color=GRID, lw=0, zorder=0)
        ax.tick_params(axis="x", labelsize=5.4)
    lab_ax = axes[0]
    for yy, head in heads:
        lab_ax.text(-0.04, yy, head, transform=lab_ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=5.6, fontweight="bold",
                    color=INK)
    for yy, k, lab in rows:
        lab_ax.text(-0.04, yy, lab, transform=lab_ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=5.2,
                    color=GROUP_C[groups[k]])

    # (a) genes passing the disease filter, two tests
    ax = axes[0]
    for yy, k, _ in rows:
        nf = p.loc[k, "obs_frac_gated"]
        nf = 0.0 if pd.isna(nf) else 100 * nf
        ax.barh([yy], [max(nf, 0.25)], height=0.62,
                color=GROUP_C[groups[k]], alpha=0.85, lw=0)
        if k in ds.index:
            v = 100 * ds.loc[k, "deseq2_n_fdr05"] / ds.loc[k, "n_genes"]
            ax.scatter([max(v, 0.25)], [yy], marker="D", s=7,
                       facecolor="white", edgecolor=INK, lw=0.6, zorder=3)
    ax.axvline(1.0, color=INK3, lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(0.2, 100)
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("% genes, FDR < 0.05\n(bar: t; diamond:\nDESeq2)",
                  fontsize=5.4)
    title(ax, "a", "FDR genes")

    # (b) calibrated position with its empirical interval, truncated to the
    # 0-1 range it estimates; arrows mark truncated ends, open symbols and
    # grey intervals bands too narrow to be informative, daggers
    # comparisons confounded by processing or by single clonal lines
    ax = axes[1]
    for yy, k, _ in rows:
        if k not in pos.index or pd.isna(pos.loc[k, "position"]):
            ax.text(0.5, yy, "no position", ha="center", va="center",
                    fontsize=4.6, color=INK3)
            continue
        r = pos.loc[k]
        weak = r["band"] < UNINFORMATIVE_BAND
        col = INK3 if weak else INK
        lo, hi = max(r["lo"], 0.0), min(r["hi"], 1.0)
        ax.plot([lo, hi], [yy, yy], color=col, lw=0.9, zorder=3)
        for end_, cut, sgn in ((lo, r["lo"] < 0, -1), (hi, r["hi"] > 1, 1)):
            if cut:
                ax.annotate("", xy=(end_ + sgn * 0.06, yy), xytext=(end_, yy),
                            arrowprops=dict(arrowstyle="-|>", lw=0.6,
                                            color=col, mutation_scale=4),
                            zorder=3)
        x = float(np.clip(r["position"], -0.18, 1.18))
        ax.scatter([x], [yy], s=10, zorder=4,
                   facecolor="white" if weak else col, edgecolor=col, lw=0.7)
        if k in CONFOUNDED:
            ax.text(1.3, yy, r"$\dagger$", ha="left", va="center",
                    fontsize=5.4, color=INK2)
    ax.axvline(0, color=ORANGE, lw=0.8, ls="--")
    ax.axvline(1, color=BLUE, lw=0.8, ls="--")
    ax.set_xlim(-0.25, 1.4)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("calibrated position, 0 no rescue\nto 1 complete "
                  "(95% interval)", fontsize=5.6)
    title(ax, "b", "Position")

    # (c) the empirical-Bayes share with its interval; double daggers mark
    # treated groups that differ from both reference groups beyond sampling
    # noise (extra variance at the top of its range)
    ax = axes[2]
    fe = TABDIR / "v3_eb_readings.csv"
    eb = pd.read_csv(fe).set_index("key") if fe.exists() else pd.DataFrame()
    for yy, k, _ in rows:
        if k not in eb.index:
            continue
        e = eb.loc[k]
        weak = (not np.isfinite(e["band"])) or e["band"] < UNINFORMATIVE_BAND
        col = INK3 if weak else BLUE
        if np.isfinite(e["eb_lo95"]):
            lo, hi = max(e["eb_lo95"], 0.0), min(e["eb_hi95"], 1.0)
            ax.plot([lo, hi], [yy, yy], color=col, lw=0.9, zorder=3)
        ax.scatter([e["pi_ebk"]], [yy], s=10, marker="D", zorder=4,
                   facecolor="white" if weak else col, edgecolor=col, lw=0.7)
        if e["tau_ebk"] >= TAU_FLAG:
            ax.text(1.3, yy, r"$\ddagger$", ha="left", va="center",
                    fontsize=5.4, color=INK2)
    ax.axvline(0, color=ORANGE, lw=0.8, ls="--")
    ax.axvline(1, color=BLUE, lw=0.8, ls="--")
    ax.set_xlim(-0.25, 1.4)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("empirical-Bayes share of genes\nrescued (95% interval)",
                  fontsize=5.6)
    title(ax, "c", "Empirical Bayes")
    save(fig, "Fig5")


# --------------------------------------------- Figure 4  real-data controls
CONTROL_LABEL = {
    "pc_fxs_ra": "Fragile X: WT + retinoic acid",
    "pc_rtt_ngf": "Rett: WT + NGF",
    "pc_fxs_nutlin": "Fragile X: WT + Nutlin-3",
    "pc_fxs_rimonabant": "Fragile X: WT + rimonabant",
    "pc_arid1b_fluox": r"$\it{Arid1b}$: WT + fluoxetine",
    "pc_btbr_asiv": "BTBR: C57BL/6 + astragaloside IV",
    "pc_vpa_notch": r"Valproate: unexposed + $\it{Notch1/2}$ deletion",
    "pc_ds_lam_cx": "Down, cortex: WT + lamivudine",
    "pc_ds_lam_hip": "Down, hippocampus: WT + lamivudine",
    "pc_mia_hpc_f": "MIA, HPC, female: saline + PLX5622",
    "pc_mia_hpc_m": "MIA, HPC, male: saline + PLX5622",
    "pc_mia_pfc_f": "MIA, PFC, female: saline + PLX5622",
    "pc_mia_pfc_m": "MIA, PFC, male: saline + PLX5622",
    "pc_syngap1_ttk21": r"$\it{Syngap1}$: WT + CSP-TTK21",
    "pc_fxs_cbd": "Fragile X: WT + cannabidiol",
    "pc_shank3_cbd": r"$\it{Shank3}$: WT + cannabidiol",
    "pc_sma_harmine": "SMA, muscle: WT + harmine",
    "pc_top1": "Top1: WT + topotecan",
    "pc_tsc2_eft508": r"$\it{TSC2}$: WT line + eFT-508",
    "pc_tsc1_rapa": r"$\it{TSC1}$: WT line + rapamycin",
    "pc_syngap1_saline": r"$\it{Syngap1}$: WT, saline not carrier",
    "pc_dup_cross4": r"$\it{MECP2}$ dup.: WT, other cohort (4 w)",
    "pc_dup_cross8": r"$\it{MECP2}$ dup.: WT, other cohort (8 w)",
    "pc_cdkl5_b1": r"$\it{CDKL5}$: control line, other batch (1)",
    "pc_cdkl5_b2": r"$\it{CDKL5}$: control line, other batch (2)",
    "pc_g118e_npc": "MECP2 G118E: other WT clone, NPC neurons",
    "pc_g118e_1m": "MECP2 G118E: other WT clone, 1 month",
    "pc_g118e_2m": "MECP2 G118E: other WT clone, 2 months",
    "pc_mds_noaso": "MDS neurons: control lines, no ASO (paired)",
    "nc_syngap1_saline": r"$\it{Syngap1}$: Het, saline not carrier",
    "nc_dup_nocre": r"$\it{MECP2}$ dup.: floxed, no Cre",
    "nc_dup_cross4": r"$\it{MECP2}$ dup.: untreated, other cohort (4 w)",
    "nc_dup_cross8": r"$\it{MECP2}$ dup.: untreated, other cohort (8 w)",
    "nc_cdkl5_b1": r"$\it{CDKL5}$: mutant line, other batch (1)",
    "nc_cdkl5_b2": r"$\it{CDKL5}$: mutant line, other batch (2)",
    "nc_g118e_npc": "MECP2 G118E: other mutant clone, NPC neurons",
    "nc_g118e_1m": "MECP2 G118E: other mutant clone, 1 month",
    "nc_g118e_2m": "MECP2 G118E: other mutant clone, 2 months",
    "nc_mds_noaso": "MDS neurons: MDS lines, no ASO (paired)",
    "nc_top1": "Top1 loss + topotecan (target absent)",
}


def fig_controls():
    """Real-data controls: calibrated positions where the truth is
    complete (blue) or absent (orange) rescue, and gene-level separation
    between real positive and negative controls against the prediction."""
    from analyse_v3 import EXCLUDED_CONTROLS, UNINFORMATIVE_BAND
    t = pd.read_csv(TABDIR / "real_controls.csv")
    t = t[~t["key"].isin(EXCLUDED_CONTROLS)]
    a = pd.read_csv(TABDIR / "real_controls_auc.csv")
    a = a[~a["positive"].isin(EXCLUDED_CONTROLS)]
    sections = [
        ("Complete rescue: treated healthy", t[(t.kind == "positive") &
                                               (t.source == "treated healthy")]),
        ("Complete rescue: other batch, clone or vehicle",
         t[(t.kind == "positive") & (t.source != "treated healthy")]),
        ("No rescue", t[t.kind == "negative"]),
    ]
    rows, heads, y = [], [], 0.0
    for head, sub in sections:
        heads.append((y, head))
        y += 1.1
        for r in sub.itertuples():
            rows.append((y, r))
            y += 1.0
        y += 0.3
    ymax = y
    fig = plt.figure(figsize=(FIG_W, 0.112 * ymax + 1.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.32,
                          left=0.34, right=0.99, top=0.96, bottom=0.07)
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, grid="x")
    ax.set_ylim(ymax - 0.2, -0.8)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for yy, head in heads:
        ax.axhspan(yy - 0.55, yy + 0.55, color=GRID, lw=0, zorder=0)
        ax.text(-0.02, yy, head, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=5.6, fontweight="bold",
                color=INK)
    fe = TABDIR / "v3_eb_readings.csv"
    eb = pd.read_csv(fe).set_index("key") if fe.exists() else pd.DataFrame()
    for yy, r in rows:
        col = BLUE if r.kind == "positive" else ORANGE
        ax.text(-0.02, yy, CONTROL_LABEL.get(r.key, r.key),
                transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=5.0, color=INK2)
        # empirical-Bayes share, just below the position
        if r.key in eb.index:
            e = eb.loc[r.key]
            if np.isfinite(e["eb_lo95"]):
                ax.plot([max(e["eb_lo95"], -0.5), min(e["eb_hi95"], 1.5)],
                        [yy + 0.28] * 2, color=INK2, lw=0.6, zorder=3)
            ax.scatter([np.clip(e["pi_ebk"], -0.45, 1.45)], [yy + 0.28],
                       s=9, marker="D", facecolor=INK2, edgecolor=INK2,
                       lw=0.4, zorder=4)
            if e["tau_ebk"] >= TAU_FLAG:
                ax.text(1.47, yy, r"$\ddagger$", ha="right", va="center",
                        fontsize=5.2, color=INK2)
        if pd.isna(r.position):
            ax.text(0.5, yy - 0.15, "no position", ha="center",
                    va="center", fontsize=4.6, color=INK3)
            continue
        weak = r.band < UNINFORMATIVE_BAND
        lo, hi = max(r.lo95, -0.5), min(r.hi95, 1.5)
        ax.plot([lo, hi], [yy - 0.12, yy - 0.12],
                color=INK3 if weak else col, lw=0.9, zorder=3)
        ax.scatter([np.clip(r.position, -0.45, 1.45)], [yy - 0.12], s=11,
                   zorder=4, facecolor="white" if weak else col,
                   edgecolor=col, lw=0.7)
    ax.axvline(0, color=ORANGE, lw=0.8, ls="--")
    ax.axvline(1, color=BLUE, lw=0.8, ls="--")
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("circle: calibrated position; diamond: empirical-Bayes "
                  "share\n(95% intervals)", fontsize=5.6)
    title(ax, "a", "Known outcome, real treated group")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax, grid="both")
    for r in a.itertuples():
        paired = "mds" in r.positive
        human = any(s in r.positive for s in ("cdkl5", "g118e", "mds"))
        ax.scatter([r.pred_auc_p05], [r.auc_p05], s=18, lw=0.7,
                   facecolor="white" if paired else
                   (GEN_C if human else NDD_C),
                   edgecolor=GEN_C if human else NDD_C, zorder=3)
    ax.plot([0.45, 1], [0.45, 1], color=INK3, lw=0.8)
    ax.axhline(0.5, color=GREY, lw=0.6, ls=":")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("AUC predicted for the design", fontsize=5.8)
    ax.set_ylabel("AUC, real positive vs negative control", fontsize=5.8)
    ax.set_aspect("equal")
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=NDD_C, label="mice"),
        Line2D([], [], marker="o", ls="", color=GEN_C, label="human lines"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white",
               markeredgecolor=GEN_C, label="paired lines")],
        loc="lower right", fontsize=5.4, handletextpad=0.2)
    title(ax, "b", "Gene-level separation")
    save(fig, "Fig4")


# ------------------------------- Figure S4  floors by design, practice
def figS4():
    """Floors and ceilings by units per group, and the designs of published
    rescue claims (the former Figure 6c,d)."""
    d = pd.read_csv(TABDIR / "v3_design_ndd.csv")
    ticks = [2, 3, 4, 6, 8, 12, 24]
    fig = plt.figure(figsize=(FIG_W, 2.4))
    gs = fig.add_gridspec(1, 2, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    for rule in RULES:
        ax.plot(d["n"], d[f"floor_{rule}"] * 100, color=RULE_C[rule],
                marker="o", ms=2.5, label=RULE_SHORT[rule])
        ax.plot(d["n"], d[f"ceil_{rule}"] * 100, color=RULE_C[rule],
                ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(k) for k in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("units per group")
    ax.set_ylabel("disease genes called rescued (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", fontsize=5.4, handlelength=1.2, ncol=2,
              columnspacing=0.6)
    title(ax, "a", "Floors (solid) and ceilings (dotted)")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    sv = pd.read_csv(TABDIR / "v3_survey.csv")
    v = sv["n_best"].dropna()
    bins = np.arange(0.5, 13.5, 1)
    ax.hist(v.clip(upper=12.5), bins=bins, color=GREY, edgecolor="white")
    ax.axvline(v.median(), color=INK, lw=1.0, ls="--")
    ax.text(v.median() + 0.3, ax.get_ylim()[1] * 0.92,
            f"median {v.median():.1f}", fontsize=5.8)
    ax.set_xlabel("units per group in published rescue claims\n"
                  "(last bin: 12 or more)")
    ax.set_ylabel("papers")
    title(ax, "b", f"Designs in the literature ({len(v)} papers)")
    save(fig, "FigS4")


# ------------------------------------------------- supplementary figures
def figS1():
    """All-gene separation against signature strength, and other
    statistics (the former Figure 2a,b)."""
    n, g, both = load_sets()
    n_gen, n_asd = _cats(n)
    fig = plt.figure(figsize=(FIG_W, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, grid="both")
    for d, c, lab, z in ((g, GEN_C, f"other data ({len(g)})", 2),
                         (n_gen, NDD_C, f"genetic NDD ({len(n_gen)})", 3),
                         (n_asd, ASD_C, f"idiopathic autism ({len(n_asd)})",
                          4)):
        ax.scatter(d["G_median_abs_mu"], d["emp_ratio"], s=10, color=c,
                   alpha=0.85, lw=0, label=lab, zorder=z)
    order = both.sort_values("G_median_abs_mu")
    ax.plot(order["G_median_abs_mu"],
            order["oracle"].rolling(15, center=True, min_periods=5).median(),
            color=INK, lw=1.0, ls="--", label="ceiling")
    ax.axhline(0.5, color=INK3, lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("disease signature strength\n(median true |effect|, SD units)")
    ax.set_ylabel("AUC, all genes")
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="upper left", fontsize=5.6, handlelength=1.2,
              borderaxespad=0.2, handletextpad=0.3)
    title(ax, "a", "All genes, by signature")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    stats_ = [("ratio", "ratio"), ("eb_ratio", "shrunk"),
              ("signed_tau", "effect"), ("z_tau", "std. effect"),
              ("nearest_arm", "nearest group"), ("oracle", "ceiling")]
    for d, c, off in ((n, NDD_C, -0.18), (g, GEN_C, 0.18)):
        data = [d[f"emp_{s}"] if s != "oracle" else d["oracle"]
                for s, _ in stats_]
        bp = ax.boxplot(data, positions=np.arange(len(stats_)) + off,
                        widths=0.3, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.0),
                        whiskerprops=dict(color=c, lw=0.8),
                        capprops=dict(color=c, lw=0.8))
        for b in bp["boxes"]:
            b.set(facecolor=mpl.colors.to_rgba(c, 0.35), edgecolor=c, lw=0.8)
    ax.axhline(0.5, color=INK3, lw=0.7)
    ax.set_xticks(range(len(stats_)), [s for _, s in stats_], fontsize=5.6,
                  rotation=35, ha="right")
    ax.set_ylabel("AUC, all genes")
    ax.set_ylim(0.3, 1.0)
    ax.text(0.03, 0.97, "NDD", color=NDD_C, transform=ax.transAxes,
            fontsize=6.2, va="top", fontweight="bold")
    ax.text(0.03, 0.90, "other", color=GEN_C, transform=ax.transAxes,
            fontsize=6.2, va="top", fontweight="bold")
    title(ax, "b", "Statistics that do not divide, and the ceiling")
    save(fig, "FigS1")


def figS2():
    """What predicts the separation, transfer across data sizes, and
    predicted against observed floors and ceilings."""
    n, g, both = load_sets()
    fig = plt.figure(figsize=(FIG_W, 4.5))
    gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.32)
    p = pd.read_csv(TABDIR / "v3_predictors.csv")
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, grid="x")
    lab = {"predicted AUC (effect distribution + design)": "predicted AUC",
           "median deconvolved |effect|": "median |effect|",
           "disease-gene count (FDR < 0.05)": "disease-gene count",
           "units per arm": "units per group"}
    p = p.iloc[::-1]
    y = np.arange(len(p))
    ax.barh(y, p["spearman"], color=[BLUE, GREY, GREY, GREY][::-1][:len(p)],
            height=0.6)
    ax.errorbar(p["spearman"], y, xerr=[p["spearman"] - p["lo"],
                                        p["hi"] - p["spearman"]],
                fmt="none", ecolor=INK, lw=0.8, capsize=1.5)
    ax.set_yticks([])
    for yi, (s, v) in enumerate(zip(p["predictor"], p["spearman"])):
        ax.text(0.03 if v > 0.3 else 0.12, yi, lab[s], va="center",
                ha="left", fontsize=6.2, color="white" if v > 0.3 else INK)
    ax.axvline(0, color=INK3, lw=0.7)
    ax.set_xlim(-0.3, 1.0)
    ax.set_xlabel("rank correlation with observed AUC")
    title(ax, "a", "What predicts the separation")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax, grid="both")
    for rule in RULES:
        for side, mk in (("n", "o"), ("c", "^")):
            ax.scatter(both[f"pred_cr_p05_{rule}_{side}"] * 100,
                       both[f"emp_cr_p05_{rule}_{side}"] * 100, s=5,
                       color=RULE_C[rule], marker=mk, lw=0, alpha=0.6)
    ax.plot([0, 100], [0, 100], color=INK3, lw=0.8)
    for rule in RULES:
        ax.scatter([], [], color=RULE_C[rule], s=10, label=RULE_SHORT[rule])
    ax.legend(loc="upper left", fontsize=5.4, handletextpad=0.2)
    ax.set_xlabel("predicted from healthy and disease groups (%)")
    ax.set_ylabel("observed in null experiments (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    title(ax, "b", "Floors (o) and ceilings (^) are predictable")

    t = pd.read_csv(TABDIR / "v3_transfer.csv")
    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    for gse, dd in t.groupby("gse"):
        ax.plot(dd["n_sub"], dd["pred"], color=BLUE, lw=0.8, alpha=0.8,
                marker="o", ms=2)
        ax.plot([dd["n_sub"].max() + 0.6], [dd["target"].iloc[0]],
                marker="_", color=INK, ms=7, mew=1.2)
    ax.set_xlabel("units per group in the data used")
    ax.set_ylabel("AUC at 3 per group (dash: observed)")
    ax.set_xticks([4, 6, 8, 12, 16])
    title(ax, "c", "Prediction from less or more data")

    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    for gse, dd in t.groupby("gse"):
        ax.plot(dd["n_sub"], dd["n_DE"].clip(lower=1), color=GREY, lw=0.8,
                marker="o", ms=2)
    ax.set_yscale("log")
    ax.set_xticks([4, 6, 8, 12, 16])
    ax.set_xlabel("units per group in the data used")
    ax.set_ylabel("disease genes (FDR < 0.05)")
    title(ax, "d", "Disease-gene count from less or more data")
    save(fig, "FigS2")


def figS3():
    """Replication of refractory lists in spinal muscular atrophy (the
    former Figure 5c,d)."""
    t = pd.read_csv(TABDIR / "replication.csv")
    labs = ["nusinersen\nvs " r"$\it{Smn1}$ cDNA", "nusinersen\nvs harmine",
            r"$\it{Smn1}$ cDNA" "\nvs harmine"]
    fig = plt.figure(figsize=(FIG_W, 2.3))
    gs = fig.add_gridspec(1, 2, wspace=0.32)
    x = np.arange(len(t))
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    ax.bar(x - 0.2, t["disease_signature_spearman"], 0.38, color=GREY,
           label="disease effect")
    ax.bar(x + 0.2, t["excess_residual_spearman"], 0.38, color=BLUE,
           label="rescue beyond effect size")
    ax.scatter(x + 0.2, t["excess_null_95pct"], marker="_", color=INK, s=60,
               lw=1.2, label="95th percentile of null", zorder=3)
    ax.axhline(0, color=INK3, lw=0.7)
    ax.set_xticks(x, labs, fontsize=5.8)
    ax.set_ylabel("agreement between experiments\n(Spearman)")
    ax.set_ylim(-0.2, 0.55)
    ax.legend(loc="upper right", fontsize=5.6)
    title(ax, "a", "Three independent SMA experiments")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    ax.bar(x, t["refractory_jaccard"], 0.55, color=ORANGE,
           label="observed overlap")
    ax.scatter(x, t["jaccard_null_mean"], marker="_", color=INK, s=80,
               lw=1.4, label="expected from effect size", zorder=3)
    for i, pv in enumerate(t["jaccard_excess_p"]):
        ax.text(i, max(t["refractory_jaccard"].iloc[i],
                       t["jaccard_null_mean"].iloc[i]) + 0.014,
                f"p = {pv:.2f}", ha="center", fontsize=5.6)
    ax.set_xticks(x, labs, fontsize=5.8)
    ax.set_ylabel("overlap of refractory lists\n(Jaccard)")
    ax.set_ylim(0, 0.48)
    ax.legend(loc="upper left", fontsize=5.6)
    title(ax, "b", "Refractory gene lists")
    save(fig, "FigS3")


def figS5():
    """The constructed experiments scored by the moderated t test and by
    DESeq2 on the same splits and genes (run_deseq2.py)."""
    parts = []
    for tag, c in (("human", NDD_C), ("mouse", ASD_C)):
        f = TABDIR / f"v3_deseq2_{tag}.csv"
        if f.exists():
            parts.append((pd.read_csv(f), c))
    fig = plt.figure(figsize=(FIG_W, 2.0))
    gs = fig.add_gridspec(1, 4, wspace=0.55)
    panels = [("n_fdr05", "genes at FDR < 0.05", "a", "FDR genes", True),
              ("auc_p05", "AUC, disease genes (p < 0.05)", "b", "Separation",
               False),
              ("p05_venn_n", "floor, no longer significant", "c", "Floor",
               False),
              ("null_dd_p05", "null comparisons at p < 0.05", "d",
               "Calibration", False)]
    for i, (col, lab, letter, ttl, logs) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        tidy(ax, grid="both")
        lo, hi = np.inf, -np.inf
        for d, c in parts:
            x, y = d[f"t_{col}"], d[f"deseq2_{col}"]
            if logs:
                x, y = x + 1, y + 1
            ax.scatter(x, y, s=10, color=c, lw=0, alpha=0.85)
            lo = min(lo, np.nanmin(x), np.nanmin(y))
            hi = max(hi, np.nanmax(x), np.nanmax(y))
        if logs:
            ax.set_xscale("log")
            ax.set_yscale("log")
            lo, hi = 0.8, hi * 1.5
        else:
            pad = 0.05 * (hi - lo)
            lo, hi = lo - pad, hi + pad
        ax.plot([lo, hi], [lo, hi], color=INK3, lw=0.8)
        if col == "null_dd_p05":
            ax.axhline(0.05, color=GREY, lw=0.6, ls=":")
            ax.axvline(0.05, color=GREY, lw=0.6, ls=":")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("moderated t" + (" (+1)" if logs else ""), fontsize=6)
        ax.set_ylabel("DESeq2" + (" (+1)" if logs else ""), fontsize=6)
        ax.tick_params(labelsize=5.4)
        title(ax, letter, ttl)
        ax.text(0.5, -0.42, lab, transform=ax.transAxes, ha="center",
                fontsize=5.4, color=INK2)
    save(fig, "FigS5")


def _box(ax, x, y, w, h, text, fc="#f4f3ef", ec=INK3, size=6.2, wrap=None,
          bold_first=False, style="round,pad=0.008,rounding_size=0.012"):
    import textwrap
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=style, fc=fc, ec=ec, lw=0.6,
                                transform=ax.transAxes, clip_on=False))
    lines = text.split("\n")
    if wrap:
        lines = sum((textwrap.wrap(t, wrap) or [""] for t in lines), [])
    ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=size,
            color=INK, transform=ax.transAxes, linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, text=None, side=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2,
                                shrinkA=0, shrinkB=0, mutation_scale=7))
    if text:
        ax.text((x0 + x1) / 2 + side, (y0 + y1) / 2, text, fontsize=6,
                color=INK2, ha="center", va="center",
                transform=ax.transAxes)


def fig_flowchart():
    """Planning and reading a transcriptomic rescue experiment."""
    fig = plt.figure(figsize=(FIG_W, 6.3))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.axis("off")
    W = 0.64
    ax.text(0.02, 0.985, "Before the experiment", fontsize=7.5,
            fontweight="bold", color=INK, transform=ax.transAxes, va="top")
    _box(ax, 0.5, 0.925, W, 0.06, "Healthy and untreated disease groups of "
         "the same model and tissue, from a pilot or a public dataset",
         wrap=78)
    _arrow(ax, 0.5, 0.895, 0.5, 0.865)
    _box(ax, 0.5, 0.82, W, 0.085, "Estimate the distribution of true disease "
         "effects and predict, at the planned number of units per group, how "
         "well rescued and unrescued genes will separate and how many genes "
         "will pass FDR < 0.05 (rescuefloor)", wrap=78)
    _arrow(ax, 0.5, 0.777, 0.5, 0.745)
    _box(ax, 0.5, 0.715, 0.46, 0.055, "Predicted separation of at least 0.80 "
         "with at least 30 genes at FDR < 0.05?", fc="#fff6ec", ec=ORANGE,
         wrap=60, style="round,pad=0.008,rounding_size=0.03")
    _arrow(ax, 0.27, 0.715, 0.2, 0.63, "no", side=-0.03)
    _arrow(ax, 0.73, 0.715, 0.8, 0.63, "yes", side=0.03)
    _box(ax, 0.2, 0.575, 0.36, 0.105, "Plan a signature-level reading: the "
         "share of genes rescued, with a validated interval. Add units per "
         "group before planning gene-level claims. Expected for idiopathic "
         "autism and weak signatures.", wrap=48)
    _box(ax, 0.8, 0.575, 0.36, 0.105, "Gene-level claims are possible for "
         "genes with large disease effects (at least about one residual SD); "
         "plan them, and their replication, in advance.", wrap=48)
    ax.text(0.02, 0.495, "After sequencing", fontsize=7.5, fontweight="bold",
            color=INK, transform=ax.transAxes, va="top")
    _arrow(ax, 0.2, 0.522, 0.42, 0.445)
    _arrow(ax, 0.8, 0.522, 0.58, 0.445)
    _box(ax, 0.5, 0.405, W, 0.075, "Check the test on the data: compare two "
         "halves of one group. Genes at FDR < 0.05 in more than about 5% of "
         "such comparisons point to structure (line, batch, litter) or an "
         "anti-conservative test.", wrap=80)
    _arrow(ax, 0.5, 0.367, 0.5, 0.338)
    _box(ax, 0.5, 0.31, W, 0.05, "Select disease genes with a correction for "
         "multiple testing, not at p < 0.05", wrap=80)
    _arrow(ax, 0.5, 0.285, 0.5, 0.255)
    _box(ax, 0.5, 0.21, W, 0.085, "Report how much of the signature was "
         "rescued: the reported share against its floor (no rescue) and "
         "ceiling (complete rescue), or the empirical-Bayes share, each with "
         "a validated interval. Avoid the any-movement criterion.", wrap=80)
    _arrow(ax, 0.5, 0.167, 0.5, 0.137)
    _box(ax, 0.5, 0.09, W, 0.09, "Call genes refractory only from a list "
         "with a controlled false discovery proportion; an empty list is an "
         "answer. Treat a residue as shown only when the same treatment "
         "leaves it in an independent experiment.", wrap=80)
    save(fig, "Fig6")


def figS6():
    """Flow of datasets and treatment series."""
    fig = plt.figure(figsize=(FIG_W, 4.6))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.axis("off")
    W, S = 0.31, 5.6
    cols = (0.165, 0.5, 0.835)
    heads = ("Neurodevelopmental datasets", "Replication datasets",
             "Treatment experiments")
    for x, h in zip(cols, heads):
        ax.text(x, 0.985, h, ha="center", va="top", fontsize=7,
                fontweight="bold", color=INK, transform=ax.transAxes)
    # each box: what passed the step, then (in brackets) what did not
    steps = [
        ["GEO search, 12 Oct 2026: human RNA-seq series with NCBI counts "
         "naming autism, a DSM-5 neurodevelopmental disorder, or one of 53 "
         "syndromes, genes and copy-number variants: 458 series",
         "Met the design rule: 66\n(excluded: no clean two-group contrast "
         "373; counts not covering the samples 19)",
         "Analysed: 26, 5 of idiopathic autism and 21 of genetic conditions"
         "\n(excluded at curation: not a neurodevelopmental contrast 27; "
         "treatment contrast 7; non-neural cells 5; pooled stages 1)"],
        ["GEO search, 12 Oct 2026: the 1400 most recent human RNA-seq "
         "series with NCBI counts (2016-2025), any biology",
         "Met the design rule: 135\n(excluded: no clean two-group contrast "
         "1150; counts not covering the samples 93; no series matrix 22)",
         "Analysed: 134\n(1 also in the neurodevelopmental set, counted "
         "there)"],
        ["GEO search, 13 Oct 2026: syndromic genes, idiopathic and "
         "environmental models, and human cell models, each with treatment "
         "terms: 327 series of at least nine samples",
         "Examined for healthy, untreated and treated groups: 46",
         "Included: 25 series; 24 in autism-associated conditions including "
         "Down syndrome (33 experiments) and 1 negative control (topotecan)"
         "\n(excluded: a required group missing 9; fewer than three units in "
         "a group 6; data not usable per sample 5; treated and untreated "
         "groups from the same animals 1)"],
    ]
    ys = (0.84, 0.6, 0.31)
    hs = (0.18, 0.15, 0.25)
    for x, col in zip(cols, steps):
        for i, (txt, y, h) in enumerate(zip(col, ys, hs)):
            _box(ax, x, y, W, h, txt, size=S, wrap=46)
            if i:
                _arrow(ax, x, ys[i - 1] - hs[i - 1] / 2, x, y + h / 2)
    _box(ax, cols[2], 0.07, W, 0.1, "Added as references, from a search of "
         "12 Oct 2026: spinal muscular atrophy, 3 series (5 experiments), "
         "and 1 organoid series used for predictions only", size=S, wrap=46,
         fc="#ffffff", style="round,pad=0.008,rounding_size=0.012")
    save(fig, "FigS6")


def figS7():
    """The within-group check: two halves of one group, where nothing
    differs, tested as a study would test two groups."""
    import glob
    n, g, both = load_sets()
    d = pd.read_csv(TABDIR / "null_diagnosis.csv")
    ndd, gen = set(n["gse"]), set(g["gse"])
    d = d[d["gse"].isin(ndd | gen)].copy()
    d["set"] = np.where(d["gse"].isin(ndd), "ndd", "general")
    fig = plt.figure(figsize=(FIG_W, 4.4))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.34)

    # (a) per-dataset rate of comparisons with any FDR gene, by test
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    tests = [("random", "ref", "reference\nvariance"),
             ("random", "two", "two halves"),
             ("random", "trend", "with\ntrend"),
             ("sex", "two", "balanced\nfor sex")]
    rng = np.random.default_rng(3)
    for i, (sp, te, _) in enumerate(tests):
        for st_, c, dx in (("general", GEN_C, 0.17), ("ndd", NDD_C, -0.17)):
            sub = d[(d["split"] == sp) & (d["test"] == te) &
                    (d["set"] == st_)]
            per = sub.groupby("gse")["any_fdr"].mean() * 100
            x = i + dx + rng.uniform(-0.07, 0.07, len(per))
            ax.scatter(x, per, s=5, color=c, lw=0, alpha=0.7)
            ax.plot([i + dx - 0.12, i + dx + 0.12], [sub["any_fdr"].mean()
                                                     * 100] * 2,
                    color=INK, lw=1.3)
    ax.axhline(5, color=INK3, lw=0.7, ls="--")
    ax.set_xticks(range(len(tests)), [t[2] for t in tests], fontsize=5.6)
    ax.set_ylabel("comparisons with any gene\nat FDR < 0.05 (%)")
    ax.set_ylim(-2, 102)
    ax.text(0.99, 0.97, "NDD", color=NDD_C, transform=ax.transAxes,
            ha="right", va="top", fontsize=6, fontweight="bold")
    ax.text(0.99, 0.88, "other", color=GEN_C, transform=ax.transAxes,
            ha="right", va="top", fontsize=6, fontweight="bold")
    title(ax, "a", "Two halves of one group")

    # (b) chance-sized hits against structure-sized ones
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    labs = []
    for i, (sp, te, lab) in enumerate(tests):
        for j, (st_, c) in enumerate((("ndd", NDD_C), ("general", GEN_C))):
            sub = d[(d["split"] == sp) & (d["test"] == te) & (d["set"] == st_)]
            small = ((sub["n_fdr"] > 0) & (sub["n_fdr"] < 10)).mean() * 100
            big = (sub["n_fdr"] >= 10).mean() * 100
            x = i + (j - 0.5) * 0.36
            ax.bar(x, small, width=0.32, color=mpl.colors.to_rgba(c, 0.45),
                   edgecolor=c, lw=0.6)
            ax.bar(x, big, bottom=small, width=0.32, color=c, edgecolor=c,
                   lw=0.6)
        labs.append(lab)
    ax.axhline(5, color=INK3, lw=0.7, ls="--")
    ax.set_xticks(range(len(tests)), labs, fontsize=5.6)
    ax.set_ylabel("comparisons (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=mpl.colors.to_rgba(INK2, 0.45),
                             label="1 to 9 genes"),
                       Patch(color=INK2, label="10 or more genes")],
              loc="upper right", fontsize=5.6)
    title(ax, "b", "Chance or structure")

    # (c) inflation factor per dataset
    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    x_ = d[(d["split"] == "random") & (d["test"] == "two")]
    lam = x_.groupby(["set", "gse"])["lam"].median()
    bins = np.linspace(0, 2.4, 25)
    ax.hist(lam.loc["general"], bins=bins, color=GEN_C, alpha=0.6,
            label=f"other ({len(lam.loc['general'])})")
    ax.hist(lam.loc["ndd"], bins=bins, color=NDD_C, alpha=0.85,
            label=f"NDD ({len(lam.loc['ndd'])})")
    ax.axvline(1, color=INK3, lw=0.8, ls="--")
    ax.set_xlabel("inflation factor (median over comparisons)")
    ax.set_ylabel("datasets")
    ax.legend(loc="upper right", fontsize=5.6)
    title(ax, "c", "Genome-wide inflation")

    # (d) the reference implementations on the same splits
    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    fr = sorted(glob.glob(str(TABDIR / "count_check_r_*.tsv")))
    fp = sorted(glob.glob(str(TABDIR / "count_check_py_[0-9]*.tsv")))
    if fr and fp:
        r = pd.concat([pd.read_csv(f, sep="\t") for f in fr])
        r = r.drop_duplicates(["name", "kind", "split", "method"])
        p = pd.concat([pd.read_csv(f, sep="\t") for f in fp])
        ds = pd.read_csv(TABDIR.parent.parent / "data" / "processed" /
                         "count_check" / "datasets.tsv", sep="\t")
        t = pd.concat([r, p[p["name"].isin(set(r["name"]))]])
        t["species"] = t["name"].map(ds.set_index("name")["species"])
        t = t[t["kind"].isin(["HH", "DD"])]
        meths = [("DESeq2", "DESeq2"), ("edgeR_QL", "edgeR\nQL"),
                 ("voom", "voom"), ("limma_trend", "limma-\ntrend"),
                 ("modt", "moderated\nt")]
        from matplotlib.patches import Patch
        handles = []
        for j, (sp_, c) in enumerate((("human", NDD_C), ("mouse", BLUE))):
            s_ = t[t["species"] == sp_]
            if s_.empty:
                continue
            for i, (m_, _) in enumerate(meths):
                sub = s_[s_["method"] == m_]
                if sub.empty:
                    continue
                small = ((sub["n_fdr"] > 0) & (sub["n_fdr"] < 10)).mean() * 100
                big = (sub["n_fdr"] >= 10).mean() * 100
                x = i + (j - 0.5) * 0.36
                ax.bar(x, small, width=0.32,
                       color=mpl.colors.to_rgba(c, 0.45), edgecolor=c, lw=0.6)
                ax.bar(x, big, bottom=small, width=0.32, color=c,
                       edgecolor=c, lw=0.6)
            nds = s_["name"].nunique()
            handles.append(Patch(color=c, label=f"{sp_} ({nds} datasets)"))
        ax.set_xticks(range(len(meths)), [m[1] for m in meths], fontsize=5.6)
        ax.axhline(5, color=INK3, lw=0.7, ls="--")
        ax.legend(handles=handles, loc="upper right", fontsize=5.6)
    ax.set_ylabel("comparisons with any gene\nat FDR < 0.05 (%)")
    title(ax, "d", "Count models and limma in R")
    save(fig, "FigS7")


def figS8():
    """Separation and floors by selection threshold (Figures 2a and 3b of
    the previous version), now in the supplement."""
    n, g, both = load_sets()
    asd_ids = set(_cats(n)[1]["gse"])
    thr_all = pd.read_csv(TABDIR / "v3_thresholds.csv")
    thr_all = thr_all[thr_all["set"] == "ndd"]
    gates = [("p05", "p\n< 0.05"), ("lfsr10", "lfsr\n< 0.1"),
             ("q20", "FDR\n< 0.2"), ("q10", "FDR\n< 0.1"),
             ("q05", "FDR\n< 0.05")]
    fig = plt.figure(figsize=(FIG_W, 2.6))
    gs = fig.add_gridspec(1, 2, wspace=0.35)
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    top = thr_all[thr_all["m"] == thr_all["mmax"]]
    rng = np.random.default_rng(4)
    counts = []
    for i, (gate, _) in enumerate(gates):
        s = top[(top["gate"] == gate) & top["ok30"]]
        asd = s["gse"].isin(asd_ids).to_numpy()
        x = i + rng.uniform(-0.14, 0.14, len(s))
        ax.scatter(x[~asd], s["auc"][~asd], s=7, color=NDD_C, lw=0,
                   alpha=0.85, zorder=3)
        ax.scatter(x[asd], s["auc"][asd], s=12, color=ASD_C, marker="^",
                   lw=0, zorder=4)
        if len(s):
            ax.plot([i - 0.24, i + 0.24], [s["auc"].median()] * 2, color=INK,
                    lw=1.4, zorder=5)
        counts.append(len(s))
    ax.axhline(0.8, color=INK3, lw=0.7, ls="--")
    ax.set_xticks(range(len(gates)), [f"{lab}\n({k})" for (_, lab), k in
                                      zip(gates, counts)], fontsize=5.3)
    ax.set_xlim(-0.6, len(gates) - 0.4)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("separation of complete\nfrom no rescue (AUC)")
    title(ax, "a", "Selection threshold")
    thr = thr_all[(thr_all["m"] == thr_all["mmax"]) & thr_all["ok30"]]
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    for rule in RULES:
        med = [thr.loc[thr["gate"] == gt, f"floor_{rule}"].median() * 100
               for gt, _ in gates]
        ax.plot(range(len(gates)), med, color=RULE_C[rule], marker="o",
                ms=2.6, lw=1.2, label=RULE_SHORT[rule])
    ax.set_xticks(range(len(gates)), [lab for _, lab in gates], fontsize=5.6)
    ax.set_ylabel("floor (%, median)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=4.8, handlelength=1.2,
              borderaxespad=0.1)
    title(ax, "b", "Floor by threshold")
    save(fig, "FigS8")


FIGS = {"2": fig2, "3": fig3, "4": fig_controls, "5": fig4,
        "6": fig_flowchart, "S7": figS7,
        "S1": figS1, "S2": figS2, "S3": figS3, "S4": figS4,
        "S5": figS5, "S6": figS6, "S8": figS8}

if __name__ == "__main__":
    which = sys.argv[1:] or ["1", *FIGS]
    for k in which:
        if k == "1":
            F.figure1()
        else:
            FIGS[k]()
