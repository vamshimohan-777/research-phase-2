"""Publication figures. Run after run_benchmark, run_selection, run_sma."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import FIGDIR, TABDIR
from theory import (df_inflation_factor, false_rescue_rate,
                    shared_arm_correlation)

# ------------------------------------------------------------------ style
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
S5 = "#e87ba4"
METH = ["Significance (Venn)", "Ratio (percent normalisation)",
        "Ratio + Fieller CI", "DESeq2 lessAbs equivalence",
        "Envelope equivalence (proposed)"]
SHORT_GROUPS = ["healthy", "SMA\nuntr.", "disp.\nA", "disp.\nB"]
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e6e5e1"
SURFACE = "#ffffff"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
       "#0d366b"]

mpl.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 7.0,
    "axes.edgecolor": INK3, "axes.linewidth": 0.7,
    "axes.labelcolor": INK, "axes.titlesize": 8.0,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 7,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.frameon": False, "legend.fontsize": 6.3,
    "grid.color": GRID, "grid.linewidth": 0.7,
    "lines.linewidth": 1.5, "lines.markersize": 3.6,
    "savefig.dpi": 400, "savefig.bbox": "tight",
})


def tidy(ax, xgrid=False, ygrid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y" if ygrid else "x", visible=ygrid or xgrid)
    if xgrid:
        ax.grid(axis="x", visible=True)
    return ax


def panel(ax, letter, title):
    ax.set_title(f"{letter}  {title}", loc="left")


def barlabel(ax, bars, fmt="{:.0f}", dy=0.01, size=7.2, color=INK):
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for b in bars:
        h = b.get_height()
        if not np.isfinite(h):
            continue
        ax.text(b.get_x() + b.get_width() / 2, h + dy * span, fmt.format(h),
                ha="center", va="bottom", fontsize=size, color=color)


# =================================================== FIGURE 1  the estimand
def figure1():
    fig = plt.figure(figsize=(7.0, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.08, 1.05], wspace=0.34)

    # (a) induced correlation
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    nd = np.arange(2, 31)
    for nh, c, lab in [(3, S1, "3 healthy"), (9, S2, "9 healthy"),
                       (30, S3, "30 healthy")]:
        ax.plot(nd, [shared_arm_correlation(nh, n, n) for n in nd],
                color=c, label=lab)
    ax.axhline(-0.5, color=INK3, ls=(0, (4, 3)), lw=1.1)
    ax.text(29, -0.495, "balanced: exactly $-$0.5", ha="right", va="bottom",
            fontsize=7.4, color=INK2)
    ax.scatter([6], [shared_arm_correlation(9, 6, 8)], s=42, zorder=5,
               color=INK, edgecolor=SURFACE, linewidth=1.2)
    ax.annotate("GSE290979\n(9, 6, 8): $-$0.586", (6, shared_arm_correlation(9, 6, 8)),
                textcoords="offset points", xytext=(13, -4), fontsize=7.4,
                color=INK)
    ax.set_xlabel("replicates in the disease arm  $n_D$")
    ax.set_ylabel(r"Corr($\hat\delta$, $\hat\tau$)")
    ax.set_ylim(-0.78, -0.06)
    ax.legend(loc="lower right", handlelength=1.4)
    panel(ax, "a", "Sharing the disease arm")

    # (b) false rescue heatmap
    ax = fig.add_subplot(gs[0, 1])
    dz = np.linspace(0.3, 4.0, 90)
    rr = np.linspace(0.0, 1.2, 80)
    Z = np.array([[false_rescue_rate(r, d, 1.0, 3, 3, 4) for d in dz]
                  for r in rr])
    cmap = mpl.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.pcolormesh(dz, rr, Z, cmap=cmap, vmin=0, vmax=0.5,
                       shading="auto", rasterized=True)
    cs = ax.contour(dz, rr, Z, levels=[0.05, 0.10, 0.20, 0.35],
                    colors=[INK], linewidths=0.8)
    ax.clabel(cs, fmt=lambda v: f"{v:.0%}", fontsize=6.8, inline=True)
    for x, lab, yy in [(0.865, "median gene", 1.16), (1.577, "75th pct", 1.00)]:
        ax.axvline(x, color=S2, lw=1.3, ls=(0, (3, 2)))
        ax.text(x + 0.06, yy, lab, color=S2, fontsize=6.9, va="top")
    ax.set_xlabel(r"true disease effect  $\delta/\sigma$")
    ax.set_ylabel(r"reported rescue threshold  $r$")
    cb = fig.colorbar(im, ax=ax, pad=0.035, fraction=0.046)
    cb.set_label("P(reported $\\geq r$ | therapy did nothing)", fontsize=5.6,
                 labelpad=4)
    cb.ax.tick_params(labelsize=5.6, pad=1.5)
    cb.outline.set_visible(False)
    panel(ax, "b", "False rescue rate")

    # (c) the rho-hat distribution under a null therapy
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax)
    rng = np.random.default_rng(4)
    nH, nD, nT, n = 3, 3, 4, 400000
    d0 = 0.865
    Hh = rng.normal(0, 1 / np.sqrt(nH), n)
    Dh = rng.normal(d0, 1 / np.sqrt(nD), n)
    Th = rng.normal(d0, 1 / np.sqrt(nT), n)
    B = Dh - Hh
    rho = (Dh - Th)[B > 0] / B[B > 0]
    LO, HI = -1.5, 2.5
    inside = rho[(rho > LO) & (rho < HI)]          # no clipping spike
    ax.hist(inside, bins=170, range=(LO, HI), color=SEQ[2], edgecolor="none")
    for b in (-0.25, 0.25, 0.75, 1.25):
        ax.axvline(b, color=INK2, lw=0.9, ls=(0, (3, 2)))
    ax.set_xlabel(r"reported rescue fraction  $\hat\rho$")
    ax.set_ylabel("genes (simulated)")
    ax.set_yticks([])
    ax.set_xlim(LO, HI)
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.34)
    frac = [(rho < -0.25).mean(),
            ((rho >= -0.25) & (rho < 0.25)).mean(),
            ((rho >= 0.25) & (rho < 0.75)).mean(),
            ((rho >= 0.75) & (rho < 1.25)).mean(),
            (rho >= 1.25).mean()]
    for x, f, lab, yy in zip(
            [-0.88, 0.0, 0.5, 1.0, 1.88], frac,
            ["worsened", "refractory", "partial", "restored", "over-\ncorrected"],
            [1.30, 1.11, 1.30, 1.11, 1.30]):
        ax.text(x, top * yy, f"{lab}\n{f:.0%}", ha="center", va="top",
                fontsize=6.8, color=INK, linespacing=1.25)
    panel(ax, "c", r"One true value ($\rho=0$), every verdict")
    fig.savefig(FIGDIR / "figure1_estimand.png")
    fig.savefig(FIGDIR / "figure1_estimand.pdf")
    plt.close(fig)
    print("figure1 written")


# ============================================ FIGURE 2  benchmark
def figure2():
    sel = pd.read_csv(TABDIR / "selection_rule_effect.csv", index_col=0)
    env = pd.read_csv(TABDIR / "benchmark_real_design_envelope.csv",
                      header=[0], index_col=[0, 1])
    sweep = pd.read_csv(TABDIR / "benchmark_donor_sweep_raw.csv")

    fig = plt.figure(figsize=(7.0, 3.05))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1, 1], wspace=0.40)

    # (a) selection rule
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    s = sel[sel["unit"] == "replicate"]
    order = ["sign", "fc1", "p05", "fdr05", "fdr_fc"]
    s = s.reindex(order)
    x = np.arange(len(order))
    w = 0.38
    b1 = ax.bar(x - w / 2, s["false_rescue_50"] * 100, w, color=S1,
                label="truly unresponsive,\nreported $\\geq$50% rescued")
    b2 = ax.bar(x + w / 2, s["missed_rescue"] * 100, w, color=S2,
                label="truly fully rescued,\nreported <50%")
    ax.set_xticks(x)
    ax.set_xticklabels(["sign\nonly", "|lfc|\n>1", "p\n<.05", "FDR\n<.05",
                        "FDR\n+lfc"], fontsize=6.0)
    ax.set_ylabel("% of genes misreported")
    ax.set_ylim(0, 52)
    barlabel(ax, b1, "{:.0f}")
    barlabel(ax, b2, "{:.0f}")
    ax.legend(loc="upper right", fontsize=6.8, handlelength=1.0,
              borderpad=0.2, labelspacing=0.55, handletextpad=0.5)
    panel(ax, "a", "Stricter gating does not fix it")

    # (b) precision of Restored by method and unit
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax)
    meth = METH
    short = ["Venn", "Ratio", "Ratio\n+CI", "DESeq2\nlessAbs",
             "Envelope\n(ours)"]
    cols = [S1, S2, S3, S4, S5]
    x = np.arange(len(meth))
    for i, (unit, hatch, alpha) in enumerate(
            [("replicate", "///", 1.0), ("donor", None, 1.0)]):
        vals = []
        for m in meth:
            try:
                vals.append(env.loc[(unit, m), "prec_restored"] * 100)
            except KeyError:
                vals.append(np.nan)
        bb = ax.bar(x + (i - 0.5) * 0.40, vals, 0.40,
                    color=[c for c in cols], hatch=hatch,
                    edgecolor=SURFACE, linewidth=1.0, alpha=alpha)
        barlabel(ax, bb, "{:.0f}", size=5.6)
    ax.axhline(100, color=INK3, lw=0.9, ls=(0, (3, 2)))
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("\n", " ") for s in short], fontsize=6.0,
                       rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylabel("% of 'Restored' calls that are correct")
    ax.set_ylim(0, 142)
    ax.legend(handles=[Patch(facecolor=INK3, hatch="///", edgecolor=SURFACE,
                             label="replicate unit"),
                       Patch(facecolor=INK3, edgecolor=SURFACE,
                             label="donor unit")],
              loc="upper left", fontsize=6.9, handlelength=1.2,
              borderpad=0.2, labelspacing=0.4)
    ax.text(4, 6, "never\ncertifies", ha="center", va="bottom",
            fontsize=6.0, color=INK2, linespacing=1.3)
    panel(ax, "b", "Precision at the real design")

    # (c) donor sweep accuracy
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax)
    sw = sweep[(sweep["truth"] == "envelope") & (sweep["unit"] == "donor")]
    piv = sw.pivot_table(index="n_donor", columns="method",
                         values="accuracy_among_calls", aggfunc="mean")
    for m, c, lab in zip(meth, cols, ["Venn", "Ratio", "Ratio+CI",
                                      "DESeq2 lessAbs", "Envelope (ours)"]):
        if m in piv.columns:
            ax.plot(piv.index, piv[m] * 100, color=c, marker="o", label=lab)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 6, 10, 16])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax.get_xaxis().set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("independent donor lines per arm")
    ax.set_ylabel("% of calls that are correct")
    ax.legend(loc="lower right", fontsize=7, handlelength=1.4)
    panel(ax, "c", "Accuracy vs donors")
    fig.savefig(FIGDIR / "figure2_benchmark.png")
    fig.savefig(FIGDIR / "figure2_benchmark.pdf")
    plt.close(fig)
    print("figure2 written")


# ===================================== FIGURE 3  design resolution
def figure3():
    res = pd.read_csv(TABDIR / "design_resolution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))

    ax = tidy(axes[0])
    for unit, c, lab in [("replicate", S2, "replicates as units\n(overconfident)"),
                         ("donor", S1, "donors as units\n(correct)")]:
        r = res[res["unit"] == unit].sort_values("n_donor")
        ax.plot(r["n_donor"], r["median_m_min"], color=c, marker="o",
                label=lab)
    ax.axhline(1.0, color=INK3, ls=(0, (4, 3)), lw=1.1)
    ax.text(2.05, 1.06, "1 healthy SD", ha="left", fontsize=7.2, color=INK2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 3, 4, 6, 10, 16, 25])
    ax.set_yticks([0.4, 0.5, 0.7, 1, 1.5, 2, 3])
    for a in (ax.get_xaxis(), ax.get_yaxis()):
        a.set_major_formatter(mpl.ticker.ScalarFormatter())
        a.set_minor_formatter(mpl.ticker.NullFormatter())
        a.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("independent donor lines per arm")
    ax.set_ylabel("narrowest certifiable envelope\n(healthy between-donor SDs)")
    ax.legend(loc="upper right", fontsize=7, handlelength=1.4)
    panel(ax, "a", "What a design can certify")

    ax = tidy(axes[1])
    r = res[res["unit"] == "donor"].sort_values("n_donor")
    b = ax.bar(np.arange(len(r)), r["frac_certifiable_at_k1"] * 100,
               0.62, color=S1)
    ax.set_xticks(np.arange(len(r)))
    ax.set_xticklabels(r["n_donor"].astype(int))
    ax.set_xlabel("independent donor lines per arm")
    ax.set_ylabel("% of genes that could be\ncertified as normalised (k=1)")
    ax.set_ylim(0, 100)
    barlabel(ax, b, "{:.0f}")
    ax.annotate("typical rescue\nexperiment", xy=(0.4, 6), xytext=(1.5, 42),
                fontsize=7.2, color=S2, ha="center",
                arrowprops=dict(arrowstyle="->", color=S2, lw=1.1))
    panel(ax, "b", "Most of the transcriptome is unresolvable")
    fig.tight_layout()
    fig.savefig(FIGDIR / "figure3_resolution.png")
    fig.savefig(FIGDIR / "figure3_resolution.pdf")
    plt.close(fig)
    print("figure3 written")


# ===================================== FIGURE 4  the SMA dataset
def figure4():
    ev = pd.read_csv(TABDIR / "label_conflict_evidence.csv")
    counts = pd.read_csv(TABDIR / "sma_classification_counts.csv",
                         header=[0, 1], index_col=0)

    fig = plt.figure(figsize=(7.0, 5.7))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.46)

    # (a) DE counts
    ax = tidy(fig.add_subplot(gs[0, 0]))
    b = ax.bar([0, 1], [782, 10], 0.55, color=[S2, S1])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["replicates\nas units", "donors\nas units"])
    ax.set_ylabel("genes with a disease effect\n(BH FDR < 0.05)")
    ax.set_yscale("log")
    ax.set_ylim(1, 3000)
    for bb, v in zip(b, [782, 10]):
        ax.text(bb.get_x() + bb.get_width() / 2, v * 1.18, str(v),
                ha="center", fontsize=8, color=INK)
    ax.annotate("", xy=(0.80, 11.5), xytext=(0.20, 620),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.1,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(0.50, 72, "78x fewer", ha="center", fontsize=8.5, color=INK,
            fontweight="bold")
    panel(ax, "a", "Healthy vs untreated SMA")

    # (b) disease axis
    ax = tidy(fig.add_subplot(gs[0, 1]))
    grp = {"healthy": ev[ev["treatment_from_title"].eq("NT")
                         & ev["donor"].str.startswith("C")],
           "SMA\nuntreated": ev[ev["treatment_from_title"].eq("NT")
                                & ev["donor"].str.startswith("S")],
           "disputed\nA": ev[ev["sample"].isin(
               [f"BULK-SAM-{i}" for i in (150, 151, 152, 153, 161, 162, 163, 164)])],
           "disputed\nB": ev[ev["sample"].isin(
               [f"BULK-SAM-{i}" for i in (154, 155, 156, 157, 165, 166, 167, 168)])]}
    rng = np.random.default_rng(1)
    for i, (k, d) in enumerate(grp.items()):
        c = [S1, S2, S3, S4][i]
        y = d["disease_axis_score"].to_numpy()
        ax.scatter(np.full(len(y), i) + rng.uniform(-.13, .13, len(y)), y,
                   s=26, color=c, alpha=.85, edgecolor=SURFACE, linewidth=.7)
        ax.plot([i - .26, i + .26], [y.mean()] * 2, color=INK, lw=1.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(SHORT_GROUPS, fontsize=5.8)
    ax.set_ylabel("disease-axis score")
    ax.text(2.5, ax.get_ylim()[1] * .99, "p = 0.93", ha="center", va="top",
            fontsize=6.2, color=INK2)
    panel(ax, "b", "Disputed arms coincide")

    # (c) SMN2
    ax = tidy(fig.add_subplot(gs[0, 2]))
    lab = {"healthy": ("C", "NT"), "SMA\nuntr.": ("S", "NT")}
    vals, cols, names = [], [], []
    h = ev[ev["donor"].str.startswith("C")]["SMN2t_log2cpm"]
    d = ev[ev["donor"].str.startswith("S") &
           ev["treatment_from_title"].eq("NT")]["SMN2t_log2cpm"]
    A = ev[ev["sample"].isin([f"BULK-SAM-{i}" for i in
                              (150, 151, 152, 153, 161, 162, 163, 164)])]
    B = ev[ev["sample"].isin([f"BULK-SAM-{i}" for i in
                              (154, 155, 156, 157, 165, 166, 167, 168)])]
    for i, (y, c, nm) in enumerate([(h, S1, "healthy"), (d, S2, "SMA\nuntr."),
                                    (A["SMN2t_log2cpm"], S3, "disputed\nA"),
                                    (B["SMN2t_log2cpm"], S4, "disputed\nB")]):
        yy = np.asarray(y)
        ax.scatter(np.full(len(yy), i) + rng.uniform(-.12, .12, len(yy)), yy,
                   s=26, color=c, alpha=.9, edgecolor=SURFACE, linewidth=.7)
        ax.plot([i - .26, i + .26], [yy.mean()] * 2, color=INK, lw=1.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(SHORT_GROUPS, fontsize=5.8)
    ax.set_ylabel("SMN2 (log$_2$ CPM)")
    ax.set_ylim(1.45, 4.25)
    ax.annotate("", xy=(2, 3.62), xytext=(3, 3.62),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
    ax.text(2.5, 3.70, "1.26x\np = 0.001", ha="center", va="bottom",
            fontsize=5.8, color=INK, linespacing=1.2)
    panel(ax, "c", "SMN2 favours library names")

    # (d) classification counts
    ax = tidy(fig.add_subplot(gs[1, :2]))
    keep = ["Restored", "Partial", "Refractory", "Overcorrected",
            "Treatment-induced"]
    meth = METH
    short = ["Venn", "Ratio", "Ratio+CI", "DESeq2 lessAbs", "Envelope (ours)"]
    x = np.arange(len(keep))
    w = 0.165
    for j, (m, c) in enumerate(zip(meth, [S1, S2, S3, S4, S5])):
        v = [counts.loc[k, ("replicate", m)]
             if (k in counts.index and ("replicate", m) in counts.columns)
             else 0 for k in keep]
        v = [0 if (isinstance(q, float) and not np.isfinite(q)) else q
             for q in v]
        bb = ax.bar(x + (j - 2) * w, v, w, color=c, label=short[j])
        for b_, q in zip(bb, v):
            if q > 0:
                # stagger vertically so neighbouring labels never touch
                lift = 1.18 if j % 2 == 0 else 2.6
                ax.text(b_.get_x() + b_.get_width() / 2, q * lift, f"{int(q)}",
                        ha="center", fontsize=5.4, color=INK)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0, 4.5e4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Restored", "Partial", "Refract.", "Overcorr.",
                        "Treat.-ind."], fontsize=6.0)
    ax.set_ylabel("genes called (replicate unit)")
    ax.legend(loc="upper center", fontsize=5.8, ncol=5, handlelength=0.85,
              columnspacing=0.75, borderpad=0.2, handletextpad=0.35,
              bbox_to_anchor=(0.5, 1.02))
    panel(ax, "d", "The same data, five verdicts")

    # (e) label-swap agreement
    ax = tidy(fig.add_subplot(gs[1, 2]))
    ag = pd.read_csv(TABDIR / "sma_label_swap_agreement.csv")
    ag = ag[ag["unit"] == "replicate"].set_index("method")
    agree = [ag.loc[m, "agreement_among_called"] * 100 for m in METH]
    b = ax.bar(np.arange(len(METH)), agree, 0.62,
               color=[S1, S2, S3, S4, S5])
    ax.axhline(100, color=INK3, lw=0.9, ls=(0, (3, 2)))
    ax.set_xticks(np.arange(len(METH)))
    ax.set_xticklabels(["Venn", "Ratio", "Ratio+CI", "DESeq2 lessAbs",
                        "Envelope (ours)"], fontsize=5.6, rotation=30,
                       ha="right", rotation_mode="anchor")
    ax.set_ylabel("% of calls unchanged when\nthe disputed labels swap")
    ax.set_ylim(0, 112)
    barlabel(ax, b, "{:.0f}")
    panel(ax, "e", "Annotation fragility")

    fig.savefig(FIGDIR / "figure4_sma.png")
    fig.savefig(FIGDIR / "figure4_sma.pdf")
    plt.close(fig)
    print("figure4 written")



# ===================================== FIGURE 5  re-audit of published claims
def figure5():
    from theory import conditional_false_normalisation_rate as cfnr

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # (a) the threshold paradox
    ax = tidy(axes[0])
    crits = np.linspace(1.4, 4.0, 60)
    for d, c, lab in [(0.5, S1, "0.5"), (1.0, S2, "1.0"),
                      (2.0, S3, "2.0"), (3.0, S4, "3.0")]:
        y = [cfnr(d, 1.0, 2, 3, 2, crit=cc) * 100 for cc in crits]
        ax.plot(crits, y, color=c, label=lab)
    for xv, lab in [(1.96, "p<.05"), (3.0, "FDR")]:
        ax.axvline(xv, color=INK3, lw=0.8, ls=(0, (3, 2)))
        ax.text(xv + 0.04, 4, lab, fontsize=6.9, color=INK2)
    ax.set_xlabel("significance threshold (standardised critical value)")
    ax.set_ylabel("% called 'normalised' when the\ntherapy did nothing")
    ax.set_ylim(0, 100)
    ax.legend(title="true disease\neffect (SDs)", title_fontsize=6.9,
              fontsize=6.9, loc="lower right", handlelength=1.3,
              borderpad=0.25)
    ax.annotate("stricter testing makes\nthis estimand worse",
                xy=(3.45, 86), xytext=(2.25, 92), fontsize=7, color=INK,
                ha="center", va="top",
                arrowprops=dict(arrowstyle="->", color=INK, lw=1.0))
    panel(ax, "a", "The threshold paradox")

    # (b) XLMTM worked example
    ax = tidy(axes[1])
    dd = np.linspace(0.3, 4.0, 80)
    y = [cfnr(d, 1.0, 2, 3, 2, crit=1.959963985) * 100 for d in dd]
    ax.plot(dd, y, color=S1, label="expected if the therapy\ndid nothing")
    ax.fill_between(dd, 0, y, color=S1, alpha=0.11)
    ax.axhline(52.1, color=S2, lw=1.8)
    ax.text(3.95, 54, "reported: 52.1% 'Rescued'", ha="right", va="bottom",
            fontsize=7.4, color=S2, fontweight="bold")
    xi = float(np.interp(52.1, y[::-1], dd[::-1]))
    ax.plot([xi], [52.1], marker="o", ms=6, color=INK, zorder=5,
            markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.set_xlabel("true disease effect (between-animal SDs)")
    ax.set_ylabel("% of disrupted genes called 'Rescued'")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=7, handlelength=1.3)
    panel(ax, "b", "XLMTM dogs (n = 2/3/2)")

    fig.tight_layout()
    fig.savefig(FIGDIR / "figure5_audit.png")
    fig.savefig(FIGDIR / "figure5_audit.pdf")
    plt.close(fig)
    print("figure5 written")


# ============================ FIGURE 6  the NDD cohort
DISORDER_COLOUR = {
    "Spinal muscular atrophy": S1,
    "Dravet syndrome": S2,
    "Fragile X syndrome": S3,
    "Topoisomerase 1 loss": S4,
}

STUDY_LABEL = {
    "fxs_ra": "FXS / retinoic acid",
    "dravet_cx": "Dravet / Scn1a (ctx)",
    "dravet_hip": "Dravet / Scn1a (hip)",
    "sma_nusinersen": "SMA / nusinersen",
    "sma_ms023": "SMA / MS023",
    "sma_cdna": "SMA / Smn1 cDNA",
    "sma_hiti": "SMA / HITI editing",
    "sma_harmine": "SMA / harmine",
    "top1_topotecan": "Top1 / topotecan",
    "sma_organoid": "SMA / r6-MO (human)",
}


def figure6():
    df = pd.read_csv(TABDIR / "ndd_cohort.csv")
    df = df.sort_values(["disorder", "study"]).reset_index(drop=True)
    lab = [STUDY_LABEL.get(s, s) for s in df["study"]]
    col = [DISORDER_COLOUR.get(d, INK3) for d in df["disorder"]]
    y = np.arange(len(df))[::-1]

    fig = plt.figure(figsize=(7.0, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.82, 1.25], wspace=0.14,
                          bottom=0.26, top=0.90, left=0.155, right=0.985)

    # (a) what each design can certify
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, ygrid=False, xgrid=True)
    ax.barh(y, df["resolution_floor_sd"], 0.66, color=col)
    ax.axvline(1.0, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(1.06, len(df) - 0.4, "1 healthy SD", fontsize=5.8, color=INK,
            va="top")
    for yy, v in zip(y, df["resolution_floor_sd"]):
        ax.text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=5.4,
                color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=5.8)
    ax.set_xlim(0, 2.45)
    ax.set_xlabel("narrowest certifiable\nenvelope (healthy SDs)",
                  fontsize=6.2)
    panel(ax, "a", "No design can certify")

    # (b) false normalisation rate
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax, ygrid=False, xgrid=True)
    ax.barh(y, df["fnr_at_1sd"] * 100, 0.66, color=col)
    for yy, v in zip(y, df["fnr_at_1sd"] * 100):
        ax.text(v + 1.5, yy, f"{v:.0f}", va="center", fontsize=5.4,
                color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% called 'normalised'\nif therapy did nothing",
                  fontsize=6.2)
    panel(ax, "b", "Noise alone")

    # (c) Restored calls by measure
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax, ygrid=False, xgrid=True)
    meas = ["Venn", "Ratio", "Ratio+CI", "DESeq2", "Envelope"]
    mk = ["o", "s", "^", "D", "*"]
    mc = [S1, S2, S3, S4, S5]
    for m, k_, c in zip(meas, mk, mc):
        v = df[f"{m}_Restored"].to_numpy(float)
        v = np.where(v < 1, 0.55, v)          # show zeros on a log axis
        ax.scatter(v, y, marker=k_, s=22 if k_ != "*" else 42, color=c,
                   label=m, edgecolor=SURFACE, linewidth=0.5, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.35, 4e4)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax.axvline(0.55, color=INK3, lw=0.7, ls=(0, (2, 2)))
    ax.text(0.40, -0.72, "none", fontsize=5.2, color=INK2, ha="center")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("genes called 'Restored' (same data)", fontsize=6.2)
    ax.legend(fontsize=5.4, loc="upper left", handletextpad=0.25,
              borderpad=0.2, labelspacing=0.25, handlelength=1.0,
              bbox_to_anchor=(0.005, 1.0))
    panel(ax, "c", "Five measures, one dataset each")

    handles = [Patch(facecolor=c, label=d)
               for d, c in DISORDER_COLOUR.items()]
    fig.legend(handles=handles, fontsize=5.8, ncol=4, frameon=False,
               loc="lower center", bbox_to_anchor=(0.55, 0.005),
               handlelength=1.1, columnspacing=1.6)

    fig.savefig(FIGDIR / "figure6_ndd_cohort.png")
    fig.savefig(FIGDIR / "figure6_ndd_cohort.pdf")
    plt.close(fig)
    print("figure6 written")


# ==================== FIGURE 7  real-data nulls and the usable estimand
def figure7():
    import numpy as np
    from ndd_datasets import STUDIES, build
    from run_separation import rho_under, auc
    from config import RANDOM_SEED

    sep = pd.read_csv(TABDIR / "rho_separation.csv")
    mar = pd.read_csv(TABDIR / "margins_and_pi.csv")

    fig = plt.figure(figsize=(7.0, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.92, 1.06], wspace=0.40,
                          bottom=0.23, top=0.88, left=0.085, right=0.985)

    # (a) the two sham distributions for one study
    ax = tidy(fig.add_subplot(gs[0, 0]))
    study = [s for s in STUDIES if s.key == "sma_nusinersen"][0]
    logx, st = build(study)
    rng = np.random.default_rng(RANDOM_SEED)
    p = rho_under(logx, st, "H", rng)
    n = rho_under(logx, st, "D", rng)
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    LO, HI = -2.0, 3.0
    bins = np.linspace(LO, HI, 90)
    # drop out-of-range values rather than piling them on the edge bins
    ax.hist(p[(p > LO) & (p < HI)], bins=bins, color=S1, alpha=0.62,
            edgecolor="none", label="truly fully rescued")
    ax.hist(n[(n > LO) & (n < HI)], bins=bins, color=S2, alpha=0.62,
            edgecolor="none", label="truly not rescued")
    ax.set_yticks([])
    ax.set_xlim(-2, 3)
    ax.set_xlabel(r"reported rescue fraction $\hat\rho$")
    ax.set_ylabel("genes")
    ax.legend(fontsize=5.6, loc="upper left", handlelength=1.0,
              borderpad=0.2, labelspacing=0.3)
    a = auc(p, n)
    ax.text(0.97, 0.52, f"AUC = {a:.2f}", transform=ax.transAxes,
            ha="right", fontsize=7.0, color=INK, fontweight="bold")
    panel(ax, "a", "Same data, opposite truths")

    # (b) AUC per study
    ax = tidy(fig.add_subplot(gs[0, 1]), ygrid=False, xgrid=True)
    sep = sep.sort_values("auc")
    y = np.arange(len(sep))
    cols = [DISORDER_COLOUR.get(d, INK3) for d in sep["disorder"]]
    ax.barh(y, sep["auc"], 0.6, color=cols)
    ax.axvline(0.5, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.505, len(sep) - 0.35, "no information", fontsize=5.6,
            color=INK, va="top")
    for yy, v in zip(y, sep["auc"]):
        ax.text(v + 0.012, yy, f"{v:.2f}", va="center", fontsize=5.6,
                color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([STUDY_LABEL.get(s, s) for s in sep["study"]],
                       fontsize=5.6)
    ax.set_xlim(0.4, 0.85)
    ax.set_xlabel("AUC: complete vs absent rescue", fontsize=6.2)
    panel(ax, "b", "A coin flip, in places")

    # (c) the distribution-level estimand
    ax = tidy(fig.add_subplot(gs[0, 2]), ygrid=False, xgrid=True)
    mar = mar.sort_values("pi_corrected_k2.0")
    y = np.arange(len(mar))
    ax.barh(y + 0.19, mar["pi_naive_k2.0"] * 100, 0.36, color=S4,
            label="naive")
    ax.barh(y - 0.19, mar["pi_corrected_k2.0"] * 100, 0.36, color=S1,
            label="noise-corrected")
    lo = (mar["pi_corrected_k2.0"] - mar["pi_lo_k2.0"]) * 100
    hi = (mar["pi_hi_k2.0"] - mar["pi_corrected_k2.0"]) * 100
    ax.errorbar(mar["pi_corrected_k2.0"] * 100, y - 0.19,
                xerr=np.vstack([lo, hi]), fmt="none", ecolor=INK,
                elinewidth=0.7, capsize=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels([STUDY_LABEL.get(s, s) for s in mar["study"]],
                       fontsize=5.6)
    ax.set_xlabel("% of disease genes inside a\n2-SD healthy range",
                  fontsize=6.2)
    ax.legend(fontsize=5.6, loc="lower right", handlelength=1.0,
              borderpad=0.2, labelspacing=0.3)
    panel(ax, "c", "What is estimable")

    fig.savefig(FIGDIR / "figure7_realdata.png")
    fig.savefig(FIGDIR / "figure7_realdata.pdf")
    plt.close(fig)
    print("figure7 written")


# ============ FIGURE 8  when is the rescue fraction a valid measurement
def figure8():
    import numpy as np
    val = pd.read_csv(TABDIR / "validity.csv")
    coh = pd.read_csv(TABDIR / "ndd_cohort.csv")

    DCOL = {"SMA": S1, "SMA (spinal cord)": S1, "Dravet (cortex)": S2,
            "Dravet (hippocampus)": S2, "Fragile X": S3,
            "Tuberous sclerosis": S4, "Phelan-McDermid": S5, "Rett": "#4a3aa7"}

    fig = plt.figure(figsize=(7.0, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.30,
                          bottom=0.30, top=0.88, left=0.085, right=0.985)

    # (a) AUC against disease-signature strength
    ax = tidy(fig.add_subplot(gs[0, 0]))
    x = val["n_DE"].to_numpy(float) + 1
    ax.axhline(0.5, color=INK3, lw=0.9, ls=(0, (3, 2)))
    ax.axvspan(0.7, 500, color=S2, alpha=0.065, lw=0)
    ax.text(1.5, 0.80, "disease signature\ntoo weak to validate\nthe metric",
            fontsize=5.6, color=S2, va="top")

    for _, r in val.iterrows():
        c = DCOL.get(r["disorder"], INK3)
        ax.plot([r["n_DE"] + 1] * 2, [r["auc_all"], r["auc_gated"]],
                color=c, lw=0.8, alpha=0.5, zorder=1)
        ax.scatter(r["n_DE"] + 1, r["auc_all"], s=20, facecolor="none",
                   edgecolor=c, linewidth=1.1, zorder=3)
        if np.isfinite(r["auc_gated"]):
            ax.scatter(r["n_DE"] + 1, r["auc_gated"], s=26, color=c,
                       edgecolor=SURFACE, linewidth=0.6, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 2e4)
    ax.set_ylim(0.22, 1.02)
    ax.set_xlabel("genes differing between disease and healthy (FDR < 0.05)")
    ax.set_ylabel("AUC: complete vs absent rescue")
    ax.scatter([], [], s=26, color=INK3, label="disease genes only")
    ax.scatter([], [], s=20, facecolor="none", edgecolor=INK3,
               linewidth=1.1, label="all genes")
    ax.legend(fontsize=5.6, loc="lower right", handletextpad=0.3,
              borderpad=0.25, labelspacing=0.3)
    r = np.corrcoef(np.log10(x), val["auc_all"])[0, 1]
    ax.text(0.035, 0.90, f"r = {r:+.2f}", transform=ax.transAxes,
            fontsize=6.6, color=INK, fontweight="bold")
    panel(ax, "a", "Validity tracks the disease signature")

    # (b) where the published rescue experiments sit
    ax = tidy(fig.add_subplot(gs[0, 1]), ygrid=False, xgrid=True)
    lab = {"fxs_ra": "FXS / retinoic acid",
           "dravet_cx": "Dravet / Scn1a (ctx)",
           "dravet_hip": "Dravet / Scn1a (hip)",
           "sma_nusinersen": "SMA / nusinersen",
           "sma_ms023": "SMA / MS023",
           "sma_cdna": "SMA / Smn1 cDNA",
           "sma_hiti": "SMA / HITI editing",
           "sma_harmine": "SMA / harmine",
           "top1_topotecan": "Top1 / topotecan"}
    rows = [(lab.get(s, s), int(d)) for s, d in
            zip(coh["study"], coh["n_DE_fdr05"])]
    rows.append(("SMA / r6-MO (human)", 10))
    rows.sort(key=lambda t: t[1])
    y = np.arange(len(rows))
    vals = [max(v, 0.6) for _, v in rows]
    cols = [S1 if v >= 500 else S2 for _, v in rows]
    ax.barh(y, vals, 0.66, color=cols)
    ax.axvline(500, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(640, 1.1, "validated\nregime", fontsize=5.6,
            color=INK, va="center")
    for yy, (_, v) in zip(y, rows):
        ax.text(max(v, 0.6) * 1.45, yy, f"{v:,}", va="center",
                fontsize=5.4, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(0.6, 2.2e5)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rows], fontsize=5.6)
    ax.set_xlabel("disease genes at FDR < 0.05")
    panel(ax, "b", "Half the cohort falls short")

    fig.savefig(FIGDIR / "figure8_validity.png")
    fig.savefig(FIGDIR / "figure8_validity.pdf")
    plt.close(fig)
    print("figure8 written")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
    figure7()
    figure8()
    print(f"\nall figures -> {FIGDIR}")
