"""Figures for the Molecular Autism manuscript (five main, three supplementary).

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
    n, g, both = load_sets()
    N = numbers()
    n_gen, n_asd = _cats(n)
    fig = plt.figure(figsize=(FIG_W, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.1, 1.0], wspace=0.42)

    # (a) the gene set decides the separation
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    cols = [("emp_ratio", "all\ngenes"), ("auc_p05", "disease\np<0.05"),
            ("emp_ratio_gated", "disease\nFDR<0.05")]
    for d, c, z in ((g, GEN_C, 2), (n_gen, NDD_C, 3), (n_asd, ASD_C, 4)):
        for _, r in d.iterrows():
            ax.plot(range(3), [r[k] for k, _ in cols], color=c, lw=0.4,
                    alpha=0.5, zorder=z, marker="o", ms=1.6)
    for d, c, dx in ((n, NDD_C, -0.13), (g, GEN_C, 0.13)):
        for i, (k, _) in enumerate(cols):
            v = d[k].dropna()
            if len(v):
                ax.plot([i + dx - 0.1, i + dx + 0.1], [v.median()] * 2,
                        color=c, lw=2.2, zorder=5)
    ax.axhline(0.5, color=INK3, lw=0.7)
    labs = [lab for _, lab in cols]
    na = int(n["emp_ratio_gated"].notna().sum())
    labs[2] += f"\n({na} NDD)"
    ax.set_xticks(range(3), labs, fontsize=5.8)
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("separation of complete from no rescue (AUC)")
    title(ax, "a", "Which genes are classified")

    # (b) among disease genes, by strength of the signature
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax, grid="both")
    for d, c, lab, z in ((g, GEN_C, f"other data ({len(g)})", 2),
                         (n_gen, NDD_C, f"genetic NDD ({len(n_gen)})", 3),
                         (n_asd, ASD_C, f"idiopathic autism ({len(n_asd)})",
                          4)):
        ax.scatter(d["G_median_abs_mu"], d["auc_p05"], s=10, color=c,
                   alpha=0.85, lw=0, label=lab, zorder=z)
    ax.axhline(0.5, color=INK3, lw=0.7)
    ax.set_xscale("log")
    ax.set_ylim(0.15, 1.02)
    ax.set_xlabel("disease signature strength\n(median true |effect|, SD units)")
    ax.set_ylabel("AUC among disease genes (p < 0.05)")
    ax.legend(loc="lower right", fontsize=5.5, handletextpad=0.2,
              borderaxespad=0.2)
    title(ax, "b", "Disease genes, by signature")

    # (c) predictable from the healthy and disease groups
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax, grid="both")
    for d, c in ((g, GEN_C), (n_gen, NDD_C), (n_asd, ASD_C)):
        ax.scatter(d["pred_ratio"], d["emp_ratio"], s=9, color=c, lw=0,
                   alpha=0.85)
    ax.plot([0.35, 1], [0.35, 1], color=INK3, lw=0.8)
    r = N["indep_r"]
    ax.text(0.04, 0.97, f"all datasets r = {N['all_pred_ratio_r'][0]:.2f}\n"
            f"independent samples\nr = {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]",
            transform=ax.transAxes, va="top", fontsize=5.6)
    ax.set_xlim(0.35, 1)
    ax.set_ylim(0.35, 1)
    ax.set_xlabel("predicted from healthy and\ndisease groups alone")
    ax.set_ylabel("observed AUC, all genes")
    title(ax, "c", "Predictable before treatment")
    save(fig, "Fig2")


# ------------------------------------------- Figure 3  floors, calibration
def fig3():
    n, g, both = load_sets()
    n_gen, n_asd = _cats(n)
    fig = plt.figure(figsize=(FIG_W, 4.6))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42,
                          height_ratios=[1, 1.0])

    # (a) floors and ceilings in the 26 datasets
    ax = fig.add_subplot(gs[0, :])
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
        ax.scatter((i - 0.17 + jit)[~asd], f[~asd], s=8, color=ORANGE, lw=0,
                   zorder=3)
        ax.scatter((i + 0.17 + jit)[~asd], c[~asd], s=8, color=BLUE, lw=0,
                   zorder=3)
        ax.scatter((i - 0.17 + jit)[asd], f[asd], s=14, color=ORANGE,
                   marker="^", edgecolor=ASD_C, lw=0.6, zorder=4)
        ax.scatter((i + 0.17 + jit)[asd], c[asd], s=14, color=BLUE,
                   marker="^", edgecolor=ASD_C, lw=0.6, zorder=4)
        ax.plot([i - 0.32, i - 0.02], [f.median()] * 2, color=INK, lw=1.4)
        ax.plot([i + 0.02, i + 0.32], [c.median()] * 2, color=INK, lw=1.4)
    ax.set_xticks(range(len(RULES)), [RULE_LAB[r] for r in RULES],
                  fontsize=6.4)
    ax.set_ylabel("disease genes called rescued (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.5, 5.2)
    ax.scatter([], [], color=ORANGE, s=12,
               label="treated group untreated (floor)")
    ax.scatter([], [], color=BLUE, s=12,
               label="treated group healthy (ceiling)")
    ax.scatter([], [], color="white", edgecolor=ASD_C, marker="^", s=14,
               lw=0.8, label="triangles: idiopathic autism")
    ax.legend(loc="upper right", fontsize=5.8, handletextpad=0.2)
    title(ax, "a", f"Shares called rescued in {len(n)} NDD datasets "
          f"(disease genes at p < 0.05; bars: medians)")

    # (b) the floor rises as signatures weaken
    ax = fig.add_subplot(gs[1, 0])
    tidy(ax, grid="both")
    for rule, mk in (("direction", "o"), ("venn", "s")):
        for d, c in ((g, GEN_C), (n_gen, NDD_C), (n_asd, ASD_C)):
            ax.scatter(d["G_median_abs_mu"], d[f"emp_cr_p05_{rule}_n"] * 100,
                       s=8, color=c, marker=mk, lw=0, alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("disease signature strength\n(median true |effect|)")
    ax.set_ylabel("share credited to an\nuntreated group (%)")
    ax.scatter([], [], marker="o", color=INK2, s=8,
               label="moved toward healthy")
    ax.scatter([], [], marker="s", color=INK2, s=8,
               label="no longer significant")
    ax.legend(loc="lower left", fontsize=5.6, handletextpad=0.2)
    ax.set_ylim(0, 100)
    title(ax, "b", "Floor by signature")

    # (c) calibration against known partial rescue
    v = pd.read_csv(TABDIR / "position_validation_raw.csv")
    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    pis = sorted(v["pi"].unique())
    for j, (st_, c) in enumerate((("ndd", NDD_C), ("general", GEN_C))):
        data = [v.loc[(v["set"] == st_) & (v["pi"] == p_), "mean_pos"]
                .dropna().clip(-1.5, 2.5) for p_ in pis]
        pos_ = np.array(pis) + (j - 0.5) * 0.06
        bp = ax.boxplot(data, positions=pos_, widths=0.05,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.0),
                        whiskerprops=dict(color=c, lw=0.7),
                        capprops=dict(color=c, lw=0.7))
        for b in bp["boxes"]:
            b.set(facecolor=mpl.colors.to_rgba(c, 0.35), edgecolor=c, lw=0.7)
    raw = v.groupby("pi")["venn_obs"].median()
    ax.plot(raw.index, raw.values, color=ORANGE, ls=":", lw=1.2,
            marker="s", ms=2.5, label="raw share, no longer significant")
    ax.plot([-0.1, 1.1], [-0.1, 1.1], color=INK3, lw=0.8)
    ax.set_xticks(pis, [f"{p_:g}" for p_ in pis])
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-1.0, 2.0)
    ax.set_xlabel("true fraction of genes rescued")
    ax.set_ylabel("calibrated position")
    ax.text(0.02, 0.97, "NDD", color=NDD_C, transform=ax.transAxes,
            fontsize=6.2, va="top", fontweight="bold")
    ax.text(0.02, 0.89, "other", color=GEN_C, transform=ax.transAxes,
            fontsize=6.2, va="top", fontweight="bold")
    ax.legend(loc="lower right", fontsize=5.2, handlelength=1.4)
    title(ax, "c", "Known partial rescue")

    # (d) precision depends on the band between floor and ceiling
    p = pd.read_csv(TABDIR / "v3_position_precision.csv")
    ax = fig.add_subplot(gs[1, 2])
    tidy(ax)
    mid = (p["lo"] + p["hi"]) / 2
    ax.bar(mid, p["sd"].clip(upper=1.0), width=(p["hi"] - p["lo"]) * 0.9,
           color=GREY, edgecolor="white")
    for xm, sd in zip(mid, p["sd"]):
        ax.text(xm, min(sd, 1.0) + 0.02, f"{sd:.2f}", ha="center",
                fontsize=5.2)
    from analyse_v3 import cohort_groups
    groups = cohort_groups()
    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv")
    for _, r in pos.iterrows():
        ax.plot([r["band"]] * 2, [-0.07, -0.01],
                color=GROUP_C[groups[r["study"]]], lw=0.9, clip_on=False)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("band between floor and ceiling\n(ticks: treatment "
                  "experiments)")
    ax.set_ylabel("error of one experiment (SD)")
    title(ax, "d", "Precision")
    save(fig, "Fig3")


# --------------------------------------------- Figure 4  treatment cohort
GOLD_C = "#b07d00"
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
    """Forest plot: one row per treatment experiment, four panels.

    The spinal muscular atrophy reference experiments are a different
    condition, kept as a reference in the supplement rather than here.
    """
    from analyse_v3 import cohort_groups
    groups = cohort_groups()
    p = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index("study")
    c = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv").set_index("study")
    venn = c[(c["gate"] == "p05") & (c["rule"] == "venn")].set_index("study")
    subp = c[c["gate"] == "p05"]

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
    fig = plt.figure(figsize=(FIG_W, 0.118 * ymax + 1.0))
    gs = fig.add_gridspec(1, 4, width_ratios=[0.55, 1, 1, 1.2], wspace=0.1,
                          left=0.355, right=0.99, top=0.955, bottom=0.075)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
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

    # (a) genes passing the disease filter
    ax = axes[0]
    for yy, k, _ in rows:
        nf = p.loc[k, "obs_frac_gated"]
        nf = 0.0 if pd.isna(nf) else 100 * nf
        ax.barh([yy], [nf], height=0.62, color=GROUP_C[groups[k]],
                alpha=0.85, lw=0)
    ax.set_xlim(0, 80)
    ax.set_xticks([0, 40])
    ax.set_xlabel("% at FDR<0.05", fontsize=5.8)
    title(ax, "a", "Filter")

    # (b) resolution at each study's design
    ax = axes[1]
    for yy, k, _ in rows:
        cl = GROUP_C[groups[k]]
        a05, aall = p.loc[k, "auc_ratio_p05"], p.loc[k, "auc_ratio"]
        ax.plot([aall, a05], [yy, yy], color=GREY, lw=0.8, zorder=1)
        ax.scatter([a05], [yy], color=cl, s=9, zorder=3, lw=0)
        ax.scatter([aall], [yy], facecolor="white", edgecolor=cl, s=9,
                   zorder=3, lw=0.6)
    ax.axvline(0.5, color=INK3, lw=0.7)
    ax.set_xlim(0.45, 1.0)
    ax.set_xticks([0.5, 0.75, 1.0])
    ax.set_xlabel("predicted AUC", fontsize=5.8)
    title(ax, "b", "Resolution")

    # (c) the reported share between its floor and ceiling
    ax = axes[2]
    for yy, k, _ in rows:
        fl, ce = venn.loc[k, "floor"] * 100, venn.loc[k, "ceiling"] * 100
        ax.plot([fl, ce], [yy, yy], color=GREY, lw=2.6,
                solid_capstyle="butt", zorder=1)
        ax.scatter([fl], [yy], marker="|", color=ORANGE, s=22, lw=1.3,
                   zorder=2)
        ax.scatter([ce], [yy], marker="|", color=BLUE, s=22, lw=1.3,
                   zorder=2)
        ob = venn.loc[k, "observed"]
        if pd.notna(ob):
            ax.scatter([ob * 100], [yy], color=INK, s=8, zorder=3, lw=0)
    ax.set_xlim(0, 100)
    ax.set_xticks([25, 50, 75])
    ax.set_xlabel("no longer significant (%)", fontsize=5.8)
    title(ax, "c", "Share")

    # (d) calibrated position with its empirical interval, truncated to the
    # 0-1 range it estimates; arrows mark truncated ends, open symbols and
    # grey intervals bands too narrow to be informative, daggers
    # comparisons confounded by processing or by single clonal lines
    from analyse_v3 import CONFOUNDED, UNINFORMATIVE_BAND
    ax = axes[3]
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
        for end, cut, sgn in ((lo, r["lo"] < 0, -1), (hi, r["hi"] > 1, 1)):
            if cut:
                ax.annotate("", xy=(end + sgn * 0.06, yy), xytext=(end, yy),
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
    ax.set_xlabel("calibrated position (95% interval)", fontsize=5.8)
    title(ax, "d", "Position")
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
    from analyse_v3 import UNINFORMATIVE_BAND
    t = pd.read_csv(TABDIR / "real_controls.csv")
    a = pd.read_csv(TABDIR / "real_controls_auc.csv")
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
    for yy, r in rows:
        col = BLUE if r.kind == "positive" else ORANGE
        ax.text(-0.02, yy, CONTROL_LABEL.get(r.key, r.key),
                transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=5.0, color=INK2)
        if pd.isna(r.position):
            ax.text(0.5, yy, "no position", ha="center", va="center",
                    fontsize=4.6, color=INK3)
            continue
        weak = r.band < UNINFORMATIVE_BAND
        lo, hi = max(r.lo95, -0.5), min(r.hi95, 1.5)
        ax.plot([lo, hi], [yy, yy], color=INK3 if weak else col, lw=0.9,
                zorder=3)
        ax.scatter([np.clip(r.position, -0.45, 1.45)], [yy], s=11, zorder=4,
                   facecolor="white" if weak else col, edgecolor=col, lw=0.7)
    ax.axvline(0, color=ORANGE, lw=0.8, ls="--")
    ax.axvline(1, color=BLUE, lw=0.8, ls="--")
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("calibrated position (95% interval)", fontsize=5.8)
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


# ----------------------------------------------- Figure 5  design, practice
def fig5():
    d = pd.read_csv(TABDIR / "v3_design_ndd.csv")
    raw = pd.read_csv(TABDIR / "design_curve_ndd_raw.csv")
    cat = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    asd = set(cat.loc[cat["category"] == "idiopathic autism", "gse"])
    a = raw[raw["gse"].isin(asd)].groupby("n")
    ticks = [2, 3, 4, 6, 8, 12, 24]
    fig = plt.figure(figsize=(FIG_W, 4.5))
    gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.3)

    def logx(ax):
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(k) for k in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("units per group")

    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    ax.fill_between(d["n"], d["p05_q25"], d["p05_q75"], color=NDD_C,
                    alpha=0.18, lw=0)
    ax.plot(d["n"], d["p05_med"], color=NDD_C, marker="o", ms=3,
            label="disease genes, p < 0.05 (median, IQR)")
    ax.plot(d["n"], d["auc_med"], color=NDD_C, ls=":", lw=1.1,
            label="all genes (median)")
    ax.plot(a["auc_ratio_p05"].median().index,
            a["auc_ratio_p05"].median().values, color=ASD_C, marker="^",
            ms=3, lw=1.1, label=f"idiopathic autism, p < 0.05 ({len(asd)})")
    ax.axhline(0.5, color=INK3, lw=0.7)
    logx(ax)
    ax.set_ylabel("predicted AUC of rescue calls")
    ax.set_ylim(0.45, 1.0)
    ax.legend(loc="upper left", fontsize=5.5)
    title(ax, "a", "Gene-level resolution in 26 NDD signatures")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    ax.plot(d["n"], d["gate_available"] * 100, color=BLUE, marker="s",
            ms=3, label="all 26")
    ga = a["auc_ratio_gated"].apply(lambda s: s.notna().mean())
    ax.plot(ga.index, ga.values * 100, color=ASD_C, marker="^", ms=3,
            lw=1.1, label="idiopathic autism")
    ax.legend(loc="upper left", fontsize=5.6)
    logx(ax)
    ax.set_ylabel("signatures with at least 30\ngenes at FDR < 0.05 (%)")
    ax.set_ylim(0, 100)
    title(ax, "b", "Genes available to classify reliably")

    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    for rule in RULES:
        ax.plot(d["n"], d[f"floor_{rule}"] * 100, color=RULE_C[rule],
                marker="o", ms=2.5, label=RULE_SHORT[rule])
        ax.plot(d["n"], d[f"ceil_{rule}"] * 100, color=RULE_C[rule],
                ls=":", lw=1.0)
    logx(ax)
    ax.set_ylabel("disease genes called rescued (%)")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", fontsize=5.4, handlelength=1.2, ncol=2,
              columnspacing=0.6)
    title(ax, "c", "Floors (solid) and ceilings (dotted)")

    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    s = pd.read_csv(TABDIR / "v3_survey.csv")
    v = s["n_best"].dropna()
    bins = np.arange(0.5, 13.5, 1)
    ax.hist(v.clip(upper=12.5), bins=bins, color=GREY, edgecolor="white")
    ax.axvline(v.median(), color=INK, lw=1.0, ls="--")
    ax.text(v.median() + 0.3, ax.get_ylim()[1] * 0.92,
            f"median {v.median():.1f}", fontsize=5.8)
    ax.set_xlabel("units per group in published rescue claims\n"
                  "(last bin: 12 or more)")
    ax.set_ylabel("papers")
    title(ax, "d", f"Designs in the literature ({len(v)} papers)")
    save(fig, "Fig6")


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


FIGS = {"2": fig2, "3": fig3, "4": fig_controls, "5": fig4, "6": fig5,
        "S1": figS1, "S2": figS2, "S3": figS3}

if __name__ == "__main__":
    which = sys.argv[1:] or ["1", *FIGS]
    for k in which:
        if k == "1":
            F.figure1()
        else:
            FIGS[k]()
