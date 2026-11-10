"""Figures for the manuscript (v3). Run after analyse_v3.py.

    python figures_v3.py            all figures
    python figures_v3.py 1 4        selected figures

Every figure is drawn from the result tables; nothing is typed in.
"""
from __future__ import annotations

import json
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import LOGS, ROOT, TABDIR

import os

# output folder and full width are set per journal: NARGAB 178 mm,
# Molecular Autism 170 mm (FIG_OUT=molecular_autism FIG_W=6.69)
OUT = ROOT / "paper" / os.environ.get("FIG_OUT", "nargab") / "Fig"
OUT.mkdir(parents=True, exist_ok=True)
FIG_W = float(os.environ.get("FIG_W", "7.0"))

# ------------------------------------------------------------------ style
BLUE, ORANGE, GREEN, GOLD, PINK = ("#2a78d6", "#eb6834", "#1baf7a",
                                   "#eda100", "#e87ba4")
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
GREY = "#b9b8b3"
GRID = "#e6e5e1"
NDD_C, GEN_C = ORANGE, "#9a9994"
ASD_C = "#8c1c13"          # idiopathic autism datasets
RULES = ("direction", "ratio", "venn", "reversal")
RULE_C = {"direction": PINK, "ratio": BLUE, "venn": ORANGE,
          "reversal": GREEN}
RULE_LAB = {"direction": "Moved toward\nhealthy",
            "ratio": "Half or more\nrecovered",
            "venn": "No longer\nsignificant",
            "reversal": "Significant\nreversal"}
RULE_SHORT = {"direction": "moved toward healthy",
              "ratio": "half or more recovered",
              "venn": "no longer significant",
              "reversal": "significant reversal"}

mpl.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 7.0,
    "axes.edgecolor": INK3, "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "axes.titlesize": 7.6,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 6,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.frameon": False, "legend.fontsize": 6.2,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "lines.markersize": 3.4,
    "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def tidy(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid)
    return ax


def title(ax, letter, text):
    ax.set_title(f"{letter}   {text}", loc="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  wrote {name}")


def numbers():
    return {k: v["value"] for k, v in
            json.loads((TABDIR / "v3_numbers.json").read_text()).items()}


def load_sets():
    from analyse_v3 import load_sets as ls
    _, n, g, both = ls()
    return n, g, both


# ===================================================== FIGURE 1  design
def _example_split(gse="GSE117248", n_splits=15):
    """The split whose all-gene AUC is closest to the dataset's mean."""
    from run_corpus import SETS, prepare
    from sham2 import auc, score_split, split_units
    lx, st, nH, nD = prepare(SETS["ndd"][0] / f"{gse}.npz")
    rng = np.random.default_rng(20261012)
    splits, aucs = [], []
    for _ in range(n_splits):
        sp = split_units(st, rng)
        out, *_ = score_split(lx, *sp)
        splits.append(sp)
        aucs.append(auc(out["ratio"]["c"], out["ratio"]["n"]))
    k = int(np.argmin(np.abs(np.array(aucs) - np.mean(aucs))))
    return lx, splits[k], float(np.mean(aucs)), (min(aucs), max(aucs))


def figure1():
    from calls import calls, rates
    from ebayes import fit_prior
    from sham2 import auc

    fig = plt.figure(figsize=(FIG_W, 4.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.75, 1.25],
                          height_ratios=[1, 1.05], hspace=0.55, wspace=0.28)

    # (a) one gene in a rescue experiment
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, grid=None)
    means = {"Healthy": 0.0, "Disease": 2.0, "Treated": 0.9}
    cols = {"Healthy": BLUE, "Disease": ORANGE, "Treated": GREEN}
    for i, (k, mu) in enumerate(means.items()):
        y = mu + np.array([-0.3, -0.1, 0.12, 0.28])
        ax.scatter(np.full(4, i) + np.array([-.1, .05, -.05, .1]), y, s=14,
                   color=cols[k], zorder=3, lw=0)
        ax.plot([i - .25, i + .25], [mu, mu], color=cols[k], lw=1.6)
    ax.annotate("", xy=(0.45, 2.0), xytext=(0.45, 0.0),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8))
    ax.text(0.5, 1.0, "disease\neffect", fontsize=6, color=INK2,
            va="center")
    ax.annotate("", xy=(1.5, 0.9), xytext=(1.5, 2.0),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.text(1.56, 1.5, "treatment\neffect", fontsize=6, color=INK2,
            va="center")
    ax.set_xticks(range(3), list(means))
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.6, 2.6)
    ax.set_ylabel("expression of one gene")
    ax.set_yticks([])
    title(ax, "a", "A rescue experiment")
    ax.text(0.0, -0.2, "rescue fraction = treatment effect / disease effect",
            fontsize=6, color=INK2, transform=ax.transAxes)

    # (b) the null construction
    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-0.8, 8.6)

    def dots(x0, y, n, color, filled=True):
        for i in range(n):
            ax.scatter([x0 + 0.42 * i], [y], s=26,
                       facecolor=color if filled else "white",
                       edgecolor=color, lw=0.9, zorder=3)

    def bracket(x0, x1, y, label, color):
        ax.plot([x0, x0, x1, x1], [y + 0.25, y, y, y + 0.25], color=color,
                lw=0.8)
        ax.text((x0 + x1) / 2, y - 0.35, label, ha="center", va="top",
                fontsize=6.2, color=color)

    ax.text(0.0, 8.2, "One dataset: each group split at random into halves",
            fontsize=6.6, color=INK, fontweight="bold")
    dots(0.3, 7.2, 4, BLUE)
    dots(2.9, 7.2, 4, BLUE, False)
    dots(6.3, 7.2, 4, ORANGE)
    dots(8.9, 7.2, 4, ORANGE, False)
    bracket(0.2, 1.65, 6.8, "healthy 1", BLUE)
    bracket(2.8, 4.25, 6.8, "healthy 2", BLUE)
    bracket(6.2, 7.65, 6.8, "disease 1", ORANGE)
    bracket(8.8, 10.25, 6.8, "disease 2", ORANGE)
    for y, ttl, tcol, tlab in (
            (3.9, "Complete rescue", BLUE, "treated = healthy half 2"),
            (1.2, "No rescue", ORANGE, "treated = disease half 2")):
        ax.text(0.0, y + 0.95, ttl, fontsize=6.6, fontweight="bold",
                color=INK)
        ax.text(0.0, y + 0.45, "reference groups", fontsize=6.0, color=INK2)
        dots(0.3, y, 4, BLUE)
        dots(2.2, y, 4, ORANGE)
        ax.text(4.3, y, "+", fontsize=9, va="center", color=INK2)
        dots(5.0, y, 4, tcol, False)
        ax.text(5.0, y + 0.45, tlab, fontsize=6.0, color=tcol)
    ax.text(0.0, -0.45, "Same reference groups; only the treated group differs. "
            "An analysis that cannot tell the two\nexperiments apart has no "
            "information about rescue (area under the curve, AUC, 0.5).",
            fontsize=6.0, color=INK2, va="center")
    title(ax, "b", "Null experiments with known truth")

    # (c, d) a real NDD example: fragile X neurons
    lx, (H1, H2, D1, D2), mean_auc, (amin, amax) = _example_split()
    m = len(H1)
    A = {k: lx[c].to_numpy(float) for k, c in
         (("H1", H1), ("H2", H2), ("D1", D1), ("D2", D2))}
    df = 2 * (m - 1)
    s2 = sum(((A[a] - A[a].mean(1, keepdims=True)) ** 2).sum(1)
             for a in ("H1", "D1")) / df
    d0, s02 = fit_prior(s2, df)
    s2m, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    h, d = A["H1"].mean(1), A["D1"].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rc = (d - A["H2"].mean(1)) / (d - h)
        rn = (d - A["D2"].mean(1)) / (d - h)
    g_c, r_c = calls(h, d, A["H2"].mean(1), s2m, dft, m, m, m)
    g_n, r_n = calls(h, d, A["D2"].mean(1), s2m, dft, m, m, m)
    sel = g_c["p05"]

    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    bins = np.linspace(-1.0, 2.0, 31)
    ax.hist(np.clip(rn[sel], -1.0, 2.0), bins=bins, color=ORANGE, alpha=0.6,
            label="no rescue", density=True)
    ax.hist(np.clip(rc[sel], -1.0, 2.0), bins=bins, color=BLUE, alpha=0.6,
            label="complete rescue", density=True)
    top = ax.get_ylim()[1]
    # the dashed line stops below the text; AUCs on top, legend under them
    ax.plot([0.5, 0.5], [0, top * 1.05], color=INK3, lw=0.7, ls="--")
    ax.set_xlabel("rescue fraction of disease genes\n(values beyond -1 and 2 "
                  "pooled at the ends)")
    ax.set_ylabel("density")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.79), handlelength=1.0,
              fontsize=5.8, borderaxespad=0.2)
    ax.text(0.02, 0.98, f"AUC, disease genes {auc(rc[sel], rn[sel]):.2f}; "
            f"all genes {auc(rc, rn):.2f}\n(all genes over 15 splits: "
            f"{amin:.2f}-{amax:.2f})", transform=ax.transAxes, ha="left",
            va="top", fontsize=5.6)
    ax.set_ylim(0, top * 1.75)
    title(ax, "c", "Fragile X neurons, 5 per group")

    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    sh_n, sh_c = rates(g_n, r_n), rates(g_c, r_c)
    x = np.arange(len(RULES))
    b1 = ax.bar(x - 0.19, [sh_n[f"p05_{r}"] * 100 for r in RULES], 0.36,
                color=ORANGE, label="treated group untreated (floor)")
    b2 = ax.bar(x + 0.19, [sh_c[f"p05_{r}"] * 100 for r in RULES], 0.36,
                color=BLUE, label="treated group healthy (ceiling)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{b.get_height():.0f}", ha="center", fontsize=5.8)
    ax.set_xticks(x, [RULE_LAB[r] for r in RULES], fontsize=6.0)
    ax.set_ylabel("share called rescued (%)")
    ax.set_ylim(0, 132)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper center", fontsize=5.8, handlelength=1.0, ncol=2)
    title(ax, "d", f"Share called rescued, same experiment "
          f"({sh_c['n_p05']} genes at p < 0.05)")
    save(fig, "Fig1")


# ============================================= FIGURE 2  gene-level limit
def figure2():
    n, g, both = load_sets()
    N = numbers()
    fig = plt.figure(figsize=(FIG_W, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 0.9], wspace=0.38)

    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, grid="both")
    n_asd = n[n["category"] == "idiopathic autism"]
    n_gen = n[n["category"] != "idiopathic autism"]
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
    ax.set_ylabel("separation of complete from no rescue (AUC)")
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="upper left", fontsize=5.6, handlelength=1.2,
              borderaxespad=0.2, handletextpad=0.3)
    title(ax, "a", "Rescue calls, all genes")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    stats_ = [("ratio", "ratio"), ("eb_ratio", "shrunk"),
              ("signed_tau", "effect"), ("z_tau", "std.\neffect"),
              ("nearest_arm", "nearest\ngroup"), ("oracle", "ceiling")]
    for j, (d, c, off) in enumerate(((n, NDD_C, -0.18), (g, GEN_C, 0.18))):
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
    ax.set_xticks(range(len(stats_)), [s.replace(chr(10), " ") for _, s in stats_],
                  fontsize=5.6, rotation=35, ha="right")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.3, 1.0)
    ax.text(0.03, 0.97, "NDD", color=NDD_C, transform=ax.transAxes,
            fontsize=6.2, va="top", fontweight="bold")
    ax.text(0.03, 0.90, "other", color=GEN_C, transform=ax.transAxes,
            fontsize=6.2, va="top", fontweight="bold")
    title(ax, "b", "Other statistics, ceiling")

    ax = fig.add_subplot(gs[0, 2])
    tidy(ax)
    cols_ = [("emp_ratio", "all\ngenes"), ("auc_p05", "p<0.05"),
             ("emp_ratio_gated", "FDR<0.05")]
    for d, c, z in ((g, GEN_C, 2), (n, NDD_C, 3)):
        for _, r in d.iterrows():
            ys = [r[k] for k, _ in cols_]
            ax.plot(range(3), ys, color=c, lw=0.4, alpha=0.45, zorder=z,
                    marker="o", ms=1.6)
    for d, c, dx in ((n, NDD_C, -0.12), (g, GEN_C, 0.12)):
        for i, (k, _) in enumerate(cols_):
            v = d[k].dropna()
            if len(v):
                ax.plot([i + dx - 0.1, i + dx + 0.1], [v.median()] * 2,
                        color=c, lw=2.2, zorder=4)
    na = n["emp_ratio_gated"].notna().sum()
    ga = both["emp_ratio_gated"].notna().sum()
    ax.axhline(0.5, color=INK3, lw=0.7)
    labs = [lab for _, lab in cols_]
    labs[2] = f"FDR<0.05\n({na} NDD,\n{ga} all)"
    ax.set_xticks(range(3), labs, fontsize=5.6)
    ax.set_ylabel("AUC")
    # full range: a few datasets with hidden group structure fall far below
    # 0.5 and must stay visible
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(-0.4, 2.4)
    title(ax, "c", "Selecting disease genes")
    save(fig, "Fig2")


# ============================================== FIGURE 3  prediction
def figure3():
    n, g, both = load_sets()
    N = numbers()
    fig = plt.figure(figsize=(FIG_W, 4.5))
    gs = fig.add_gridspec(2, 2, hspace=0.6, wspace=0.32)

    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, grid="both")
    n_asd = n[n["category"] == "idiopathic autism"]
    n_gen = n[n["category"] != "idiopathic autism"]
    for d, c in ((g, GEN_C), (n_gen, NDD_C), (n_asd, ASD_C)):
        ax.scatter(d["pred_ratio"], d["emp_ratio"], s=10, color=c, lw=0,
                   alpha=0.85)
    ax.plot([0.35, 1], [0.35, 1], color=INK3, lw=0.8)
    r = N["all_pred_ratio_r"]
    ax.text(0.04, 0.96, f"r = {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]\n"
            f"mean abs. error {N['all_pred_ratio_mae']:.3f}",
            transform=ax.transAxes, va="top", fontsize=6)
    ax.set_xlim(0.35, 1)
    ax.set_ylim(0.35, 1)
    ax.set_xlabel("predicted from healthy and\ndisease groups alone")
    ax.set_ylabel("observed in null experiments")
    title(ax, "a", "Predicted against observed separation")

    t = pd.read_csv(TABDIR / "v3_transfer.csv")
    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    for gse, d in t.groupby("gse"):
        ax.plot(d["n_sub"], d["pred"], color=BLUE, lw=0.8, alpha=0.8,
                marker="o", ms=2)
        ax.plot([d["n_sub"].max() + 0.6], [d["target"].iloc[0]], marker="_",
                color=INK, ms=7, mew=1.2)
    ax.set_xlabel("units per group in the data used")
    ax.set_ylabel("AUC at 3 per group (dash: observed)")
    ax.set_xticks([4, 6, 8, 12, 16])
    title(ax, "c", "Prediction from less or more data")


    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    for gse, d in t.groupby("gse"):
        ax.plot(d["n_sub"], d["n_DE"].clip(lower=1), color=GREY, lw=0.8,
                marker="o", ms=2)
    ax.set_yscale("log")
    ax.set_xticks([4, 6, 8, 12, 16])
    ax.set_xlabel("units per group in the data used")
    ax.set_ylabel("disease genes (FDR < 0.05)")
    title(ax, "d", "Disease-gene count from less or more data")

    p = pd.read_csv(TABDIR / "v3_predictors.csv")
    ax = fig.add_subplot(gs[0, 1])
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
                ha="left", fontsize=6.2,
                color="white" if v > 0.3 else INK)
    ax.axvline(0, color=INK3, lw=0.7)
    ax.set_xlim(-0.3, 1.0)
    ax.set_xlabel("rank correlation with\nobserved separation")
    title(ax, "b", "What predicts the separation")
    save(fig, "Fig3")


# ================================================ FIGURE 4  shares
def figure4():
    n, g, both = load_sets()
    N = numbers()
    fig = plt.figure(figsize=(FIG_W, 4.6))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.3,
                          height_ratios=[1, 1.05])

    ax = fig.add_subplot(gs[0, :])
    tidy(ax)
    rng = np.random.default_rng(2)
    for i, rule in enumerate(RULES):
        f = n[f"emp_cr_p05_{rule}_n"] * 100
        c = n[f"emp_cr_p05_{rule}_c"] * 100
        jit = rng.uniform(-0.08, 0.08, len(n))
        for a, b, j in zip(f, c, jit):
            ax.plot([i - 0.17 + j, i + 0.17 + j], [a, b], color=GREY, lw=0.5,
                    alpha=0.7)
        ax.scatter(i - 0.17 + jit, f, s=8, color=ORANGE, lw=0, zorder=3)
        ax.scatter(i + 0.17 + jit, c, s=8, color=BLUE, lw=0, zorder=3)
        ax.plot([i - 0.32, i - 0.02], [f.median()] * 2, color=INK, lw=1.4)
        ax.plot([i + 0.02, i + 0.32], [c.median()] * 2, color=INK, lw=1.4)
    ax.set_xticks(range(len(RULES)), [RULE_LAB[r] for r in RULES],
                  fontsize=6.4)
    ax.set_ylabel("disease genes called rescued (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.5, 5.1)
    ax.scatter([], [], color=ORANGE, s=12,
               label="treated group untreated (floor)")
    ax.scatter([], [], color=BLUE, s=12,
               label="treated group healthy (ceiling)")
    ax.legend(loc="upper right", fontsize=6.0, handletextpad=0.2)
    title(ax, "a", f"Share of disease genes called rescued in "
          f"{len(n)} NDD datasets (p < 0.05 selection; bars: medians)")

    ax = fig.add_subplot(gs[1, 0])
    tidy(ax, grid="both")
    for rule, mk in (("direction", "o"), ("venn", "s")):
        for d, c in ((g, GEN_C),
                     (n[n["category"] != "idiopathic autism"], NDD_C),
                     (n[n["category"] == "idiopathic autism"], ASD_C)):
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
    title(ax, "b", "The floor rises as signatures weaken")

    ax = fig.add_subplot(gs[1, 1])
    tidy(ax, grid="both")
    for rule in RULES:
        for side, mk in (("n", "o"), ("c", "^")):
            ax.scatter(both[f"pred_cr_p05_{rule}_{side}"] * 100,
                       both[f"emp_cr_p05_{rule}_{side}"] * 100, s=5,
                       color=RULE_C[rule], marker=mk, lw=0, alpha=0.6)
    ax.plot([0, 100], [0, 100], color=INK3, lw=0.8)
    for rule in RULES:
        ax.scatter([], [], color=RULE_C[rule], s=10,
                   label=RULE_SHORT[rule])
    ax.legend(loc="upper left", fontsize=5.4, handletextpad=0.2)
    ax.set_xlabel("predicted from healthy and disease groups (%)")
    ax.set_ylabel("observed in null experiments (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    title(ax, "c", "Floors (o) and ceilings (^) are predictable")
    save(fig, "Fig4")


# ================================================ FIGURE 6  cohort
COHORT_LAB = {
    "fxs_ra": "Fragile X\nretinoic acid",
    "dravet_cx": "Dravet cortex\n" r"$\it{Scn1a}$ restored",
    "dravet_hip": "Dravet hippoc.\n" r"$\it{Scn1a}$ restored",
    "top1_topotecan": r"$\it{Top1}$ loss" "\ntopotecan*",
    "sma_nusinersen": "SMA\nnusinersen",
    "sma_ms023": "SMA\nMS023",
    "sma_cdna": "SMA\n" r"$\it{Smn1}$ cDNA",
    "sma_hiti": "SMA\nHITI editing",
    "sma_harmine": "SMA muscle\nharmine",
    "sma_organoid": "SMA organoid\n(human)",
}
COHORT_ORDER = ["fxs_ra", "dravet_cx", "dravet_hip", "top1_topotecan",
                "sma_nusinersen", "sma_ms023", "sma_cdna", "sma_hiti",
                "sma_harmine", "sma_organoid"]


def figure6_cohort():
    p = pd.read_csv(TABDIR / "cohort_predicted.csv").set_index("study")
    c = pd.read_csv(TABDIR / "v3_cohort_calls.csv")
    fig = plt.figure(figsize=(FIG_W, 3.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1, 1],
                          hspace=0.8, wspace=0.34)
    keys = COHORT_ORDER
    x = np.arange(len(keys))
    colr = [ORANGE if not k.startswith("sma") else BLUE for k in keys]

    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    ax.scatter(x, p.loc[keys, "auc_ratio"], color=colr, s=18, zorder=3,
               label="rescue fraction")
    ax.scatter(x, p.loc[keys, "auc_oracle"], facecolor="white",
               edgecolor=colr, s=18, zorder=3, label="ceiling")
    for i, k in enumerate(keys):
        ax.plot([i, i], [p.loc[k, "auc_ratio"], p.loc[k, "auc_oracle"]],
                color=GREY, lw=0.8)
    ax.axhline(0.5, color=INK3, lw=0.7)
    ax.set_xticks(x, [COHORT_LAB[k] for k in keys], fontsize=5.0,
                  rotation=90)
    ax.set_ylabel("predicted AUC, all genes")
    ax.set_ylim(0.45, 1.0)

    title(ax, "a", "Resolution at each study's design")

    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    w = 0.38
    ax.bar(x - w / 2, p.loc[keys, "obs_frac_gated"].fillna(0) * 100, w,
           color=INK2, label="observed")
    ax.bar(x + w / 2, p.loc[keys, "frac_gated"] * 100, w, color=GREY,
           label="predicted")
    ax.set_xticks(x, [COHORT_LAB[k] for k in keys], fontsize=5.0,
                  rotation=90)
    ax.set_ylabel("genes passing FDR < 0.05 (%)")
    ax.legend(loc="upper left", fontsize=5.6)
    title(ax, "b", "Genes passing FDR < 0.05")

    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    sub = c[(c["gate"] == "p05") & (c["rule"] == "venn")].set_index("study")
    for i, k in enumerate(keys):
        fl, ce = sub.loc[k, "floor"] * 100, sub.loc[k, "ceiling"] * 100
        ax.plot([i, i], [fl, ce], color=GREY, lw=3.2, solid_capstyle="butt")
        ax.scatter([i], [fl], marker="_", color=ORANGE, s=60, lw=1.6)
        ax.scatter([i], [ce], marker="_", color=BLUE, s=60, lw=1.6)
        ob = sub.loc[k, "observed"]
        if pd.notna(ob):
            ax.scatter([i], [ob * 100], color=INK, s=16, zorder=3)
    ax.set_xticks(x, [COHORT_LAB[k] for k in keys], fontsize=5.0,
                  rotation=90)
    ax.set_ylabel("'no longer significant' (%)")
    ax.set_ylim(0, 105)
    ax.scatter([], [], marker="_", color=ORANGE, s=40, lw=1.6,
               label="if untreated")
    ax.scatter([], [], marker="_", color=BLUE, s=40, lw=1.6,
               label="if healthy")
    ax.scatter([], [], color=INK, s=14, label="reported by therapy")

    title(ax, "c", "Reported share, floor and ceiling")

    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    sub = c[c["gate"] == "p05"]
    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv").set_index("study")
    for j, rule in enumerate(RULES):
        s = sub[sub["rule"] == rule].set_index("study")
        ax.scatter(x + (j - 1.5) * 0.07 - 0.18, s.loc[keys, "position"],
                   color=RULE_C[rule], s=7, lw=0, zorder=3)

    for i, k in enumerate(keys):
        if k not in pos.index:
            continue
        r = pos.loc[k]
        ax.errorbar([i + 0.08], [r["position"]],
                    yerr=[[r["position"] - r["lo"]], [r["hi"] - r["position"]]],
                    fmt="o", color=INK, ms=3.2, lw=0.9, capsize=1.6, zorder=4)
        if pd.notna(r.get("slope_corrected", np.nan)):
            ax.scatter([i + 0.28], [r["slope_corrected"]], marker="D",
                       facecolor="white", edgecolor=INK, s=14, lw=0.9,
                       zorder=5)
    ax.errorbar([], [], fmt="o", color=INK, ms=3, lw=0.9,
                label="mean, 95% interval")
    ax.scatter([], [], marker="D", facecolor="white", edgecolor=INK, s=12,
               label="pooled slope")
    ax.axhline(0, color=ORANGE, lw=0.8, ls="--")
    ax.axhline(1, color=BLUE, lw=0.8, ls="--")
    ax.set_xticks(x, [COHORT_LAB[k] for k in keys], fontsize=5.0,
                  rotation=90)
    ax.set_ylabel("position between floor (0)\nand ceiling (1)")
    ax.set_ylim(-1.0, 2.1)
    ax.legend(loc="upper right", fontsize=5.4, ncol=1, handletextpad=0.2)

    title(ax, "d", "Calibrated position")
    save(fig, "Fig6")


# ======================================== FIGURE 5  calibration, replication
def figure5_calibration():
    fig = plt.figure(figsize=(FIG_W, 4.6))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.32)
    t = pd.read_csv(TABDIR / "replication.csv")
    # rows: nusinersen (cord) vs Smn1 cDNA (cord), nusinersen vs harmine
    # (muscle), Smn1 cDNA vs harmine
    labs = ["nusinersen\nvs " r"$\it{Smn1}$ cDNA", "nusinersen\nvs harmine",
            r"$\it{Smn1}$ cDNA" "\nvs harmine"]

    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    x = np.arange(len(t))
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
    title(ax, "c", "Three independent SMA experiments")

    ax = fig.add_subplot(gs[1, 1])
    tidy(ax)
    ax.bar(x, t["refractory_jaccard"], 0.55, color=ORANGE,
           label="observed overlap")
    ax.scatter(x, t["jaccard_null_mean"], marker="_", color=INK, s=80,
               lw=1.4, label="expected from effect size", zorder=3)
    for i, pv in enumerate(t["jaccard_excess_p"]):
        ax.text(i, max(t["refractory_jaccard"].iloc[i],
                       t["jaccard_null_mean"].iloc[i]) + 0.014, f"p = {pv:.2f}",
                ha="center", fontsize=5.6)
    ax.set_xticks(x, labs, fontsize=5.8)
    ax.set_ylabel("overlap of refractory lists\n(Jaccard)")
    ax.set_ylim(0, 0.48)
    ax.legend(loc="upper left", fontsize=5.6)
    title(ax, "d", "Refractory gene lists")

    v = pd.read_csv(TABDIR / "position_validation_raw.csv")
    ax = fig.add_subplot(gs[0, 0])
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
    ax.legend(loc="lower right", fontsize=5.6)
    title(ax, "a", "Calibration against known partial rescue")

    p = pd.read_csv(TABDIR / "v3_position_precision.csv")
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    mid = (p["lo"] + p["hi"]) / 2
    ax.bar(mid, p["sd"].clip(upper=1.0), width=(p["hi"] - p["lo"]) * 0.9,
           color=GREY, edgecolor="white")
    for xm, sd in zip(mid, p["sd"]):
        ax.text(xm, min(sd, 1.0) + 0.02, f"{sd:.2f}", ha="center",
                fontsize=5.6)
    pos = pd.read_csv(TABDIR / "v3_cohort_positions.csv")
    short = {"fxs_ra": "FXS", "dravet_cx": "Dr cx", "dravet_hip": "Dr hip",
             "sma_nusinersen": "nus", "sma_ms023": "MS023",
             "sma_cdna": "cDNA", "sma_hiti": "HITI", "sma_harmine": "harm",
             "top1_topotecan": "topo"}
    for _, r in pos.iterrows():
        col = BLUE if r["study"].startswith("sma") else ORANGE
        ax.plot([r["band"]] * 2, [-0.06, -0.01], color=col, lw=1.2,
                clip_on=False)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("band between floor and ceiling\n(ticks: the nine "
                  "experiments; orange NDD, blue SMA)")
    ax.set_ylabel("error of a single experiment (SD)")
    title(ax, "b", "Precision depends on band width")
    save(fig, "Fig5")


# ======================================== FIGURE 7  design and practice
def figure7():
    from matplotlib.ticker import NullFormatter
    d = pd.read_csv(TABDIR / "v3_design_ndd.csv")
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
    ax.fill_between(d["n"], d["auc_q25"], d["auc_q75"], color=NDD_C,
                    alpha=0.2, lw=0)
    ax.plot(d["n"], d["auc_med"], color=NDD_C, marker="o", ms=3,
            label="rescue fraction, all genes (median, IQR)")
    ax.plot(d["n"], d["oracle_med"], color=INK, ls="--", lw=1.0,
            label="ceiling, true means known")
    # the five idiopathic autism signatures on their own
    raw = pd.read_csv(TABDIR / "design_curve_ndd_raw.csv")
    cat = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    asd = set(cat.loc[cat["category"] == "idiopathic autism", "gse"])
    a = raw[raw["gse"].isin(asd)].groupby("n")
    ax.plot(a["auc_ratio"].median().index, a["auc_ratio"].median().values,
            color=ASD_C, marker="^", ms=3, lw=1.1,
            label=f"idiopathic autism only ({len(asd)})")
    ax.axhline(0.5, color=INK3, lw=0.7)
    logx(ax)
    ax.set_ylabel("predicted AUC")
    ax.set_ylim(0.45, 1.0)
    ax.legend(loc="upper left", fontsize=5.6)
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
    title(ax, "b", "Genes available to classify")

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
    save(fig, "Fig7")


FIGS = {1: figure1, 2: figure2, 3: figure3, 4: figure4,
        5: figure5_calibration, 6: figure6_cohort, 7: figure7}

if __name__ == "__main__":
    which = [int(a) for a in sys.argv[1:]] or list(FIGS)
    for k in which:
        FIGS[k]()
