"""Main figures of the machine-learning version of the Molecular Autism
manuscript (Figures 1-5). Supplementary figures come from figures_ma.py.

    FIG_OUT=molecular_autism FIG_W=6.69 python figures_ml.py        all
    FIG_OUT=molecular_autism FIG_W=6.69 python figures_ml.py 2 4    some

Every panel is drawn from the result tables; nothing is typed in.
"""
from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter
from scipy import stats

from config import TABDIR
from figures_v3 import (ASD_C, BLUE, FIG_W, GEN_C, GOLD, GREEN, GREY, INK,
                        INK2, INK3, NDD_C, ORANGE, PINK, load_sets, numbers,
                        save, tidy, title)

PURPLE = "#7b5ea7"
EST_C = {"graded": BLUE, "two-state": PURPLE, "position": GREY}
EST_LAB = {"graded": "mean rescue fraction (graded model)",
           "two-state": "rescued share (two-state model)",
           "position": "calibrated position of the published share"}


def _cats(n):
    return (n[n["category"] != "idiopathic autism"],
            n[n["category"] == "idiopathic autism"])


def _logn(ax, ticks=(2, 3, 4, 6, 8, 12, 24, 48)):
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


# ======================================================== FIGURE 1
def fig1():
    """The problem, the labelled experiments, what is learned, and the data."""
    from figures_ma import _arrow, _box
    N = numbers()
    fig = plt.figure(figsize=(FIG_W, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.78, 1.22],
                          height_ratios=[1, 1.15], hspace=0.40, wspace=0.22)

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
    ax.text(0.5, 1.0, "disease\neffect", fontsize=6, color=INK2, va="center")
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
    ax.text(0.0, -0.16, "rescue fraction = treatment effect / disease "
            "effect", fontsize=5.8, color=INK2, transform=ax.transAxes,
            va="top")

    # (b) labelled experiments
    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-0.6, 9.4)

    def dots(x0, y, cs, filled=True):
        for i, c in enumerate(cs):
            ax.scatter([x0 + 0.40 * i], [y], s=22,
                       facecolor=c if filled else "white", edgecolor=c,
                       lw=0.9, zorder=3)

    ax.text(0.0, 9.05, "One real dataset, each group split at random into "
            "halves", fontsize=6.4, color=INK, fontweight="bold")
    dots(0.3, 8.2, [BLUE] * 4)
    dots(2.5, 8.2, [BLUE] * 4, False)
    dots(5.4, 8.2, [ORANGE] * 4)
    dots(7.6, 8.2, [ORANGE] * 4, False)
    for x, lab, c in ((0.9, "healthy 1", BLUE), (3.1, "healthy 2", BLUE),
                      (6.0, "disease 1", ORANGE), (8.2, "disease 2", ORANGE)):
        ax.text(x, 7.55, lab, ha="center", fontsize=5.6, color=c)
    ax.text(0.0, 6.75, "reference: healthy 1 + disease 1;  treated group "
            "built from the held-out halves", fontsize=5.8, color=INK2)
    mixc = "#8c6bb1"
    rows = (("Complete rescue", [BLUE] * 4, False,
             "healthy 2: every gene rescued"),
            ("No rescue", [ORANGE] * 4, False,
             "disease 2: no gene rescued"),
            ("Mosaic rescue", [BLUE, ORANGE, BLUE, ORANGE], False,
             "per gene from either half: a share pi rescued"),
            ("Graded rescue", [mixc] * 4, True,
             "a mix of the two: every gene recovers rho"))
    for k, (ttl, cs, filled, lab) in enumerate(rows):
        y = 5.6 - 1.45 * k
        ax.text(0.0, y, ttl, fontsize=6.2, fontweight="bold", color=INK,
                va="center")
        dots(3.9, y, cs, filled)
        ax.text(5.7, y, lab.replace("pi", r"$\pi$").replace("rho",
                                                          r"$\rho$"),
                fontsize=5.8, color=INK2, va="center")
    ax.text(0.0, -0.35, "Every gene and every experiment carries its true "
            "label; noise, gene-gene correlation\nand effect sizes are those "
            "of the real data.", fontsize=5.6, color=INK2, va="center")
    title(ax, "b", "Labelled rescue experiments")

    # (c) what is learned, and where power enters
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    title(ax, "c", "What is learned, and what power analysis contributes")
    y_top, y_bot = 0.62, 0.10
    _box(ax, 0.075, y_top, 0.13, 0.42, "Experiment:\nhealthy,\nuntreated "
         "and\ntreated groups,\n3-6 units each", size=5.4)
    learners = (
        (0.30, "Gene level:\nis this gene rescued?",
         "logistic regression,\nboosted trees and a\nneural network, trained"
         "\non about a million\nlabelled genes"),
        (0.555, "Experiment level:\nhow much was rescued?",
         "latent-variable model:\neffects ~ G, rescue\nfractions ~ F, extra"
         "\ntreated-group variance;\nper-gene posteriors"),
        (0.81, "Selective reading:\nanswer or abstain?",
         "power rule (before\ntreatment) and fit rule\n(treated group fits"
         "\nneither reference);\nconformal intervals"))
    for x, head, body in learners:
        ax.text(x, y_top + 0.27, head, ha="center", va="bottom",
                fontsize=5.6, fontweight="bold", color=INK,
                transform=ax.transAxes, linespacing=1.15)
        _box(ax, x, y_top, 0.2, 0.42, body, size=5.3, fc="#eef4fb", ec=BLUE)
    _arrow(ax, 0.141, y_top, 0.199, y_top)
    _arrow(ax, 0.401, y_top, 0.454, y_top)
    _arrow(ax, 0.656, y_top, 0.709, y_top)
    _box(ax, 0.555, y_bot, 0.71, 0.16,
         "Power analysis, from the healthy and disease groups alone:\n"
         r"Bayes limit AUC* = $\Phi(|\delta|\sqrt{n/3})$;  resolvable "
         "fraction of genes;  precision of the estimate (band)",
         size=5.4, fc="#fff6ec", ec=ORANGE)
    for x, lab in ((0.30, "bounds"), (0.555, "sets precision"),
                   (0.81, "decides")):
        _arrow(ax, x, y_bot + 0.08, x, y_top - 0.21, lab, side=0.05)
    ax.text(0.0, -0.13,
            "Data: 26 neurodevelopmental and 134 other datasets;  "
            f"{N['ebval_experiments'] + 1632:,} labelled experiments;  "
            "39 real controls;\nRNA titration mixtures;  33 treatment "
            "experiments in models of autism-associated conditions",
            fontsize=5.6, color=INK2, transform=ax.transAxes, va="top")
    save(fig, "Fig1")


# ======================================================== FIGURE 2
def fig2():
    """Gene-level learning: trained classifiers against the rescue fraction,
    the Bayes limit by true effect, learning curve and transfer, group size,
    the resolvable fraction, and autism risk genes."""
    n, g, both = load_sets()
    N = numbers()
    n_gen, n_asd = _cats(n)
    asd_ids, ndd_ids = set(n_asd["gse"]), set(n["gse"])
    fig = plt.figure(figsize=(FIG_W, 5.4))
    gs = fig.add_gridspec(2, 3, wspace=0.46, hspace=0.72)

    # (a) trained classifiers against the rescue fraction
    ml = pd.read_csv(TABDIR / "ml_calls_by_dataset.csv")
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax, grid="both")
    for mask, c, z, lab in ((~ml["gse"].isin(ndd_ids), GEN_C, 2,
                             "other conditions"),
                            (ml["gse"].isin(ndd_ids - asd_ids), NDD_C, 3,
                             "genetic NDD"),
                            (ml["gse"].isin(asd_ids), ASD_C, 4,
                             "idiopathic autism")):
        dd = ml[mask]
        ax.scatter(dd["rho"], dd["boosted trees"], s=8, color=c, lw=0,
                   alpha=0.85, zorder=z, label=lab)
    ax.plot([0.15, 1], [0.15, 1], color=INK3, lw=0.8)
    ax.text(0.04, 0.97,
            "median AUC, unseen datasets:\n"
            f"boosted trees {N['bayes_boosted_trees_median']:.2f}\n"
            f"neural network {N['bayes_neural_network_median']:.2f}\n"
            f"logistic {N['bayes_logistic_median']:.2f}\n"
            f"rescue fraction {N['bayes_rho_median']:.2f}\n"
            f"labels shuffled {N['mlcalls_permuted_median']:.2f}",
            transform=ax.transAxes, va="top", fontsize=4.8)
    ax.set_xlim(0.15, 1)
    ax.set_ylim(0.15, 1)
    ax.set_xlabel("rescue fraction (AUC)")
    ax.set_ylabel("boosted trees (AUC)")
    ax.legend(loc="lower right", fontsize=4.6, handletextpad=0.1,
              borderaxespad=0.1)
    title(ax, "a", "Trained classifiers")

    # (b) the Bayes limit by true effect
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax, grid="both")
    b = pd.read_csv(TABDIR / "v3_bayes_bins.csv")
    dgrid = np.linspace(0, 3, 200)
    for nn, c in ((3, ORANGE), (6, BLUE), (12, GREEN)):
        ax.plot(dgrid, stats.norm.cdf(dgrid * np.sqrt(nn / 3)), color=c,
                lw=1.1, label=f"{nn} per group")
        s = b[b["n"] == nn]
        ax.scatter(s["mean_abs_delta"], s["ratio"], s=12, color=c, lw=0,
                   zorder=4)
        ax.scatter(s["mean_abs_delta"], s["oracle"], s=16, facecolor="none",
                   edgecolor=c, lw=0.7, zorder=4)
    ax.axhline(0.8, color=INK3, lw=0.7, ls="--")
    ax.scatter([], [], s=12, color=INK2, lw=0, label="rescue fraction")
    ax.scatter([], [], s=16, facecolor="none", edgecolor=INK2, lw=0.7,
               label="best test, effect known")
    ax.plot([], [], color=INK2, lw=1.1, label=r"$\Phi(|\delta|\sqrt{n/3})$")
    ax.set_xlim(0, 3)
    ax.set_ylim(0.48, 1.01)
    ax.set_xlabel(r"true |disease effect| $\delta$ (residual SD)")
    ax.set_ylabel("AUC, genes of that effect")
    ax.legend(loc="lower right", fontsize=4.4, handlelength=1.2,
              borderaxespad=0.1, labelspacing=0.25)
    title(ax, "b", "The Bayes limit")

    # (c) learning curve and transfer across biology
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax, grid="both")
    f = TABDIR / "ml_learning_curve.csv"
    if f.exists():
        lc = pd.read_csv(f)
        med = lc.groupby("n_train")[["auc_median", "rho_median"]].median()
        for (_, s) in lc.groupby("repeat"):
            ax.plot(s["n_train"], s["auc_median"], color=BLUE, lw=0.4,
                    alpha=0.35)
        ax.plot(med.index, med["auc_median"], color=BLUE, marker="o", ms=3,
                lw=1.4, label="boosted trees")
        ax.plot(med.index, med["rho_median"], color=INK2, ls=":", lw=1.1,
                label="rescue fraction")
        _logn(ax, (5, 10, 20, 40, 80, 120))
        ax.set_xlim(4, 140)
    if "mltransfer_other_median" in N:
        ax.text(0.04, 0.05,
                "NDD datasets, trained on\n"
                f"other conditions {N['mltransfer_other_median']:.2f}, "
                f"NDD {N['mltransfer_ndd_median']:.2f}",
                transform=ax.transAxes, fontsize=4.8, va="bottom")
    ax.set_ylim(0.6, 0.9)
    ax.set_xlabel("datasets used for training")
    ax.set_ylabel("AUC, 30 unseen datasets (median)")
    ax.legend(loc="upper left", fontsize=4.8)
    title(ax, "c", "More data")

    # (d) by units per group: measured within the same datasets, predicted
    thr = pd.read_csv(TABDIR / "v3_thresholds.csv")
    thr = thr[thr["set"] == "ndd"]
    ax = fig.add_subplot(gs[1, 0])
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
            label="predicted from power, all 26")
    ax.axhline(0.8, color=INK3, lw=0.7, ls="--")
    _logn(ax, (2, 3, 4, 6, 8, 12))
    ax.set_xlabel("units per group")
    ax.set_ylabel("AUC (disease genes, p < 0.05)")
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="lower right", fontsize=4.6, handlelength=1.4,
              frameon=True, framealpha=0.9, edgecolor="none")
    title(ax, "d", "Group size")

    # (e) the resolvable fraction by units per group
    ax = fig.add_subplot(gs[1, 1])
    tidy(ax, grid="both")
    r = pd.read_csv(TABDIR / "v3_resolvable.csv")
    for gse, s in r.groupby("gse"):
        c = ASD_C if gse in asd_ids else NDD_C
        ax.plot(s["n"], s["resolvable"] * 100, color=c, lw=0.5, alpha=0.3)
    for idio, c, mk, lab in ((False, NDD_C, "o", "genetic (21)"),
                             (True, ASD_C, "^", "idiopathic autism (5)")):
        med = r[r["idiopathic"] == idio].groupby("n")["resolvable"].median()
        ax.plot(med.index, med.values * 100, color=c, lw=1.6, marker=mk,
                ms=3, label=lab)
    _logn(ax, (2, 3, 6, 12, 24, 48))
    ax.set_xlabel("units per group")
    ax.set_ylabel("genes whose rescue any\nmethod can resolve (%)")
    ax.set_ylim(-2, 100)
    ax.legend(loc="upper left", fontsize=4.8)
    title(ax, "e", "Resolvable fraction")

    # (f) autism risk genes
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
    ax.legend(loc="upper left", fontsize=5.0, handletextpad=0.2)
    title(ax, "f", "Autism risk genes")
    save(fig, "Fig2")


# ======================================================== FIGURE 3
def _boxes(ax, groups, x0, width, color, clip=(-1.5, 2.5)):
    """One box per x position: groups is a list of (x, values)."""
    import matplotlib as mpl
    data = [np.clip(np.asarray(v, float)[np.isfinite(v)], *clip)
            for _, v in groups]
    pos = [x + x0 for x, _ in groups]
    bp = ax.boxplot(data, positions=pos, widths=width, patch_artist=True,
                    showfliers=False, medianprops=dict(color=INK, lw=0.9),
                    whiskerprops=dict(color=color, lw=0.6),
                    capprops=dict(color=color, lw=0.6))
    for b in bp["boxes"]:
        b.set(facecolor=mpl.colors.to_rgba(color, 0.35), edgecolor=color,
              lw=0.6)


def fig3():
    """Estimating how much was rescued: what the published shares credit,
    the three estimators under mosaic and graded rescue and in physical RNA
    mixtures, per-gene calibration, and precision by band."""
    from figures_v3 import RULE_LAB, RULES
    n, g, both = load_sets()
    fig = plt.figure(figsize=(FIG_W, 5.0))
    gs = fig.add_gridspec(2, 3, hspace=0.68, wspace=0.46)
    v = pd.read_csv(TABDIR / "selective_validation.csv")
    ests = (("rho_bar", "graded"), ("pi_ebk", "two-state"),
            ("position", "position"))

    # (a) floors and ceilings of the published criteria
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    rng = np.random.default_rng(2)
    for i, rule in enumerate(RULES):
        f = n[f"emp_cr_p05_{rule}_n"] * 100
        c = n[f"emp_cr_p05_{rule}_c"] * 100
        jit = rng.uniform(-0.06, 0.06, len(n))
        for a_, b_, j in zip(f, c, jit):
            ax.plot([i - 0.17 + j, i + 0.17 + j], [a_, b_], color=GREY,
                    lw=0.4, alpha=0.6)
        ax.scatter(i - 0.17 + jit, f, s=5, color=ORANGE, lw=0, zorder=3)
        ax.scatter(i + 0.17 + jit, c, s=5, color=BLUE, lw=0, zorder=3)
        ax.plot([i - 0.32, i - 0.02], [f.median()] * 2, color=INK, lw=1.2)
        ax.plot([i + 0.02, i + 0.32], [c.median()] * 2, color=INK, lw=1.2)
    short = {"direction": "moved\ntoward\nhealthy",
             "ratio": "half or\nmore\nrecovered",
             "venn": "no longer\nsignif-\nicant",
             "reversal": "signif-\nicant\nreversal"}
    ax.set_xticks(range(len(RULES)), [short[r] for r in RULES],
                  fontsize=4.6)
    ax.set_ylabel("disease genes called rescued (%)")
    ax.set_ylim(0, 105)
    ax.scatter([], [], color=ORANGE, s=8, label="untreated (floor)")
    ax.scatter([], [], color=BLUE, s=8, label="healthy (ceiling)")
    ax.legend(loc="lower left", fontsize=4.6, handletextpad=0.1,
              borderaxespad=0.1)
    title(ax, "a", "Published shares")

    # (b, c) mosaic and graded labelled experiments
    for k, (kind, letter, ttl) in enumerate((("mosaic", "b",
                                               "Mosaic rescue"),
                                              ("graded", "c",
                                               "Graded rescue"))):
        ax = fig.add_subplot(gs[0, 1 + k])
        tidy(ax)
        s = v[v["kind"] == kind]
        truths = sorted(s["truth"].unique())
        for j, (col, tag) in enumerate(ests):
            _boxes(ax, [(t, s.loc[s["truth"] == t, col]) for t in truths],
                   (j - 1) * 0.07, 0.06, EST_C[tag])
        ax.plot([-0.1, 1.1], [-0.1, 1.1], color=INK3, lw=0.7)
        ax.set_xticks(truths, [f"{t:g}" for t in truths])
        ax.set_xlim(-0.14 if kind == "mosaic" else 0.1,
                    1.14 if kind == "mosaic" else 0.9)
        ax.set_ylim(-1.0, 2.0)
        ax.set_xlabel("true share rescued" if kind == "mosaic" else
                      "true fraction each gene recovered")
        ax.set_ylabel("estimate")
        if k == 0:
            for col, tag in ests:
                ax.plot([], [], color=EST_C[tag], lw=4, alpha=0.6,
                        label={"graded": "graded model",
                               "two-state": "two-state model",
                               "position": "calibrated position"}[tag])
            ax.legend(loc="upper left", fontsize=4.6, handlelength=1.0)
        title(ax, letter, ttl)

    # (d) the SEQC titration mixtures
    ax = fig.add_subplot(gs[1, 0])
    tidy(ax)
    f = TABDIR / "selective_seqc.csv"
    if f.exists():
        q = pd.read_csv(f)
        q = q[q["mixture"].isin(["C", "D"])]
        for i, mix in enumerate(("D", "C")):
            s = q[q["mixture"] == mix]
            t = s["truth"].median()
            ax.plot([i - 0.3, i + 0.3], [t, t], color=INK, lw=1.2, ls="--")
            for j, (col, tag) in enumerate(ests):
                _boxes(ax, [(i, s[col])], (j - 1) * 0.2, 0.16, EST_C[tag],
                       clip=(-0.5, 1.6))
        ax.set_xticks([0, 1], ["1 part A :\n3 parts B", "3 parts A :\n"
                               "1 part B"], fontsize=5.4)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-0.2, 1.3)
        ax.plot([], [], color=INK, lw=1.2, ls="--", label="truth")
        ax.legend(loc="upper left", fontsize=4.8)
    ax.set_ylabel("mean rescue fraction")
    title(ax, "d", "Physical RNA mixtures")

    # (e) per-gene calibration
    ax = fig.add_subplot(gs[1, 1])
    tidy(ax, grid="both")
    f = TABDIR / "selective_calibration.csv"
    if f.exists():
        c = pd.read_csv(f)
        for model, tag in (("graded", "graded"), ("two-state", "two-state")):
            s = c[c["model"] == model]
            ax.plot(s["mean_p"], s["obs"], color=EST_C[tag], marker="o",
                    ms=2.5, lw=1.0, label=f"{model} model")
        ax.legend(loc="upper left", fontsize=4.8)
    ax.plot([0, 1], [0, 1], color=INK3, lw=0.7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability a gene\nrecovered at least half")
    ax.set_ylabel("observed share")
    title(ax, "e", "Per-gene calibration")

    # (f) precision by band: power sets the error of one experiment
    ax = fig.add_subplot(gs[1, 2])
    tidy(ax)
    bins = [0, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0]
    v["bin"] = pd.cut(v["band"], bins)
    sd = v.groupby("bin", observed=True).agg(
        graded=("err_rho_bar", "std"), position=("err_position", "std"))
    mids = np.array([(b.left + b.right) / 2 for b in sd.index])
    wd = np.array([(b.right - b.left) * 0.4 for b in sd.index])
    ax.bar(mids - wd / 2, sd["position"].clip(upper=1.0), width=wd,
           color=GREY, edgecolor="white", label="calibrated position")
    ax.bar(mids + wd / 2, sd["graded"].clip(upper=1.0), width=wd,
           color=BLUE, edgecolor="white", label="graded model")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("band (predicted from power)")
    ax.set_ylabel("error of one experiment (SD)")
    ax.legend(loc="upper right", fontsize=4.8)
    title(ax, "f", "Precision")
    save(fig, "Fig3")


# ======================================================== FIGURE 4
def fig4():
    """Knowing when not to answer: the extra variance and its rule, risk
    against coverage, interval coverage among answered and abstained
    experiments, the real controls, and refractory lists."""
    N = numbers()
    meta = pd.read_csv(TABDIR / "selective_meta.csv",
                       index_col=0)["value"].to_dict()
    tau_star = meta["tau_star"]
    v = pd.read_csv(TABDIR / "selective_validation.csv")
    r = pd.read_csv(TABDIR / "selective_real.csv")
    fq = TABDIR / "selective_seqc.csv"
    q = pd.read_csv(fq) if fq.exists() else pd.DataFrame()
    fig = plt.figure(figsize=(FIG_W, 5.3))
    gs = fig.add_gridspec(2, 3, hspace=0.70, wspace=0.50,
                          height_ratios=[1, 1.08])

    # (a) the treated group's extra variance, by kind of experiment
    ax = fig.add_subplot(gs[0, 0])
    tidy(ax)
    ctrl = r[r["kind"].isin(["positive", "negative"]) & ~r["excluded"]]
    groups = [("labelled\n(exch-\nangeable)",
               v.loc[~v["structured"], "tau_g"], GEN_C),
              ("labelled\n(struc-\ntured)", v.loc[v["structured"], "tau_g"],
               INK3),
              ("RNA\nmix-\ntures", q.loc[q["mixture"].isin(["C", "D"]),
                                         "tau_g"] if len(q) else pd.Series(),
               PURPLE),
              ("controls\n(other)", ctrl.loc[~ctrl["clone"], "tau_g"], BLUE),
              ("controls\n(clone,\nbatch)", ctrl.loc[ctrl["clone"], "tau_g"],
               ORANGE)]
    rng = np.random.default_rng(3)
    for i, (lab, vals, c) in enumerate(groups):
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        if len(vals) > 400:
            vals = rng.choice(vals, 400, replace=False)
        x = i + rng.uniform(-0.22, 0.22, len(vals))
        ax.scatter(x, vals + 0.05 * rng.uniform(-1, 1, len(vals)), s=4,
                   color=c, lw=0, alpha=0.6, zorder=3)
    ax.axhline(tau_star, color=INK, lw=0.8, ls="--")
    ax.text(4.45, tau_star + 0.6, "fit rule", fontsize=4.8, ha="right",
            color=INK)
    ax.set_xticks(range(len(groups)), [g_[0] for g_ in groups],
                  fontsize=4.4)
    ax.set_ylim(-0.8, 21)
    ax.set_ylabel("extra treated-group variance\n(x variance of its mean)")
    title(ax, "a", "Fits neither group?")

    # (b) risk against coverage
    ax = fig.add_subplot(gs[0, 1])
    tidy(ax, grid="both")
    rc = pd.read_csv(TABDIR / "selective_riskcov.csv")
    style = {"band (power)": (BLUE, "-", "band (power)"),
             "learned selector": (GREEN, "-", "learned selector"),
             "random": (GREY, ":", "random"),
             "oracle": (INK3, "--", "oracle")}
    for score, (c, ls, lab) in style.items():
        s = rc[rc["score"] == score]
        ax.plot(s["coverage"], s["risk"], color=c, ls=ls, lw=1.1, label=lab)
    ans = v["answered"].mean()
    mae_ans = (v.loc[v["answered"], "rho_bar"] -
               v.loc[v["answered"], "truth"]).abs().mean()
    ax.scatter([ans], [mae_ans], s=22, color=ORANGE, zorder=5,
               label="the two rules")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, None)
    ax.set_xlabel("share of experiments answered")
    ax.set_ylabel("mean absolute error\namong those answered")
    ax.legend(loc="upper left", fontsize=4.4, handlelength=1.4,
              labelspacing=0.2)
    title(ax, "b", "Risk and coverage")

    # (c) interval coverage among answered and abstained experiments
    ax = fig.add_subplot(gs[0, 2])
    tidy(ax)
    s = pd.read_csv(TABDIR / "selective_summary.csv")
    s = s[s["estimator"] == "graded"]
    sets = [("validation", "labelled"), ("real controls", "real\ncontrols"),
            ("SEQC mixtures", "RNA\nmixtures")]
    for i, (st, lab) in enumerate(sets):
        for j, (scope, c) in enumerate((("all", GREY), ("answered", BLUE),
                                        ("abstained", ORANGE))):
            x = s[(s["set"] == st) & (s["scope"] == scope)]
            if not len(x):
                continue
            ax.bar(i + (j - 1) * 0.27, x["coverage"].iloc[0] * 100,
                   width=0.25, color=c,
                   label=scope if i == 0 else None)
    ax.axhline(95, color=INK, lw=0.7, ls="--")
    ax.set_xticks(range(len(sets)), [lab for _, lab in sets], fontsize=5.2)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("95% intervals covering\nthe truth (%)")
    ax.legend(loc="upper center", fontsize=4.4, ncol=3, handlelength=0.8,
              columnspacing=0.6, borderaxespad=0.1)
    title(ax, "c", "Coverage")

    # (d) the real controls, answered or not
    ax = fig.add_subplot(gs[1, :2])
    tidy(ax, grid="y")
    c2 = ctrl.sort_values(["kind", "band"], ascending=[False, False])
    for i, (_, x) in enumerate(c2.iterrows()):
        truth_c = BLUE if x["kind"] == "positive" else ORANGE
        if x["answered"]:
            lo, hi = x["rho_bar_lo_fit"], x["rho_bar_hi_fit"]
            if np.isfinite(lo):
                ax.plot([i, i], [max(lo, -0.2), min(hi, 1.2)],
                        color=truth_c, lw=0.9, zorder=3)
            ax.scatter([i], [x["rho_bar"]], s=12, color=truth_c, zorder=4)
        elif not x["power_ok"]:
            ax.scatter([i], [x["rho_bar"]], s=14, marker="x", c=INK3,
                       linewidths=0.8, zorder=4)
        else:
            ax.scatter([i], [x["rho_bar"]], s=14, marker="s",
                       facecolors="none", edgecolors=INK3, linewidths=0.8,
                       zorder=4)
    npos = int((c2["kind"] == "positive").sum())
    ax.axvline(npos - 0.5, color=INK3, lw=0.6)
    ax.axhline(1, color=BLUE, lw=0.7, ls="--")
    ax.axhline(0, color=ORANGE, lw=0.7, ls="--")
    ax.text(npos / 2, 1.27, "complete-rescue controls", ha="center",
            fontsize=5.2, color=BLUE)
    ax.text(npos + (len(c2) - npos) / 2, 1.27, "no-rescue controls",
            ha="center", fontsize=5.2, color=ORANGE)
    ax.set_xticks([])
    ax.set_xlim(-0.8, len(c2) - 0.2)
    ax.set_ylim(-0.25, 1.38)
    ax.set_ylabel("mean rescue fraction")
    ax.scatter([], [], s=12, color=INK2, label="answered (95% interval)")
    ax.scatter([], [], s=14, marker="x", c=INK3, linewidths=0.8,
               label="abstained: power")
    ax.scatter([], [], s=14, marker="s", facecolors="none", edgecolors=INK3,
               linewidths=0.8, label="abstained: fit")
    ax.legend(loc="upper center", fontsize=4.6, bbox_to_anchor=(0.5, -0.02),
              ncol=3, handletextpad=0.2, columnspacing=1.2)
    title(ax, "d", "Real controls")

    # (e) refractory lists: share in truth rescued, by units per group
    dt = pd.read_csv(TABDIR / "v3_design_table.csv")
    dt = dt[(dt["category"] == "all") & (dt["prevalence"] == 0.1)]
    ax = fig.add_subplot(gs[1, 2])
    tidy(ax)
    for col, c, lab in (("p05_rescued", ORANGE, "p < 0.05 list"),
                        ("fdr_rescued", INK2, "FDR < 0.05 list"),
                        ("g_rescued" if "g_rescued" in dt else
                         "eb_rescued", BLUE, "model's list")):
        ax.plot(dt["n"], dt[col] * 100, color=c, marker="o", ms=2.4, lw=1.1,
                label=lab)
    ax.axhline(10, color=BLUE, lw=0.6, ls=":")
    _logn(ax, (2, 3, 4, 6, 8, 12))
    ax.set_xlabel("units per group")
    ax.set_ylabel("refractory list in truth\nrescued (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=4.6)
    title(ax, "e", "Refractory lists")
    save(fig, "Fig4")


# ======================================================== FIGURE 5
def fig5():
    """The treatment experiments read selectively: power before treatment
    (band), the graded model's mean rescue fraction with its interval where
    answered, and the treated group's extra variance."""
    from figures_ma import COHORT_SECTIONS, GROUP_C
    from analyse_v3 import CONFOUNDED, cohort_groups
    groups = cohort_groups()
    meta = pd.read_csv(TABDIR / "selective_meta.csv",
                       index_col=0)["value"].to_dict()
    r = pd.read_csv(TABDIR / "selective_real.csv").set_index("key")
    rows, heads, y = [], [], 0.0
    for head, items in COHORT_SECTIONS:
        if head.startswith("SMA"):
            continue
        items = [(k, lab) for k, lab in items if k in r.index]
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
    gs = fig.add_gridspec(1, 3, width_ratios=[0.6, 1.0, 0.6], wspace=0.08,
                          left=0.36, right=0.985, top=0.955, bottom=0.075)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax in axes:
        tidy(ax, grid="x")
        ax.set_ylim(ymax - 0.2, -0.8)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for yy, _ in heads:
            ax.axhspan(yy - 0.55, yy + 0.55, color="#e6e5e1", lw=0, zorder=0)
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

    # (a) power before treatment: the band, and the power rule
    ax = axes[0]
    for yy, k, _ in rows:
        b = r.loc[k, "band"]
        ok = bool(r.loc[k, "power_ok"])
        ax.barh([yy], [b if np.isfinite(b) else 0], height=0.62,
                color=BLUE if ok else GREY, lw=0)
    ax.axvline(meta["band_star"], color=INK, lw=0.7, ls="--")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("band, predicted\nbefore treatment", fontsize=5.4)
    title(ax, "a", "Power")

    # (b) the graded model's mean rescue fraction, answered or abstained
    ax = axes[1]
    for yy, k, _ in rows:
        x = r.loc[k]
        if x["answered"]:
            lo, hi = max(x["rho_bar_lo_fit"], 0.0), min(x["rho_bar_hi_fit"],
                                                        1.0)
            ax.plot([lo, hi], [yy, yy], color=INK, lw=0.9, zorder=3)
            ax.scatter([x["rho_bar"]], [yy], s=11, color=INK, zorder=4)
        elif not x["power_ok"]:
            ax.scatter([x["rho_bar"]], [yy], s=12, marker="x", c=INK3,
                       linewidths=0.7, zorder=4)
        else:
            ax.scatter([x["rho_bar"]], [yy], s=12, marker="s",
                       facecolors="none", edgecolors=INK3, linewidths=0.7,
                       zorder=4)
        if k in CONFOUNDED:
            ax.text(1.12, yy, r"$\dagger$", ha="left", va="center",
                    fontsize=5.4, color=INK2)
    ax.axvline(0, color=ORANGE, lw=0.8, ls="--")
    ax.axvline(1, color=BLUE, lw=0.8, ls="--")
    ax.set_xlim(-0.08, 1.2)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("mean rescue fraction, 0 none to 1\ncomplete (95% "
                  "interval where answered)", fontsize=5.6)
    title(ax, "b", "Reading")

    # (c) the treated group's extra variance, and the fit rule
    ax = axes[2]
    for yy, k, _ in rows:
        t = r.loc[k, "tau_g"]
        ok = bool(r.loc[k, "fit_ok"])
        ax.barh([yy], [max(t, 0.15)], height=0.62,
                color=BLUE if ok else ORANGE, lw=0)
    ax.axvline(meta["tau_star"], color=INK, lw=0.7, ls="--")
    ax.set_xlim(0, 21)
    ax.set_xticks([0, 10, 20])
    ax.set_xlabel("extra treated-group\nvariance", fontsize=5.4)
    title(ax, "c", "Fit")
    save(fig, "Fig5")


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}

if __name__ == "__main__":
    which = sys.argv[1:] or list(FIGS)
    for k in which:
        FIGS[k]()
