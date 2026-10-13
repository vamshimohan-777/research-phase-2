"""Real-data controls: treated groups whose outcome is known without
simulation.

The null experiments build complete and absent rescue by drawing the treated
group from held-out healthy or disease samples of the same batch. Real
treatments add effects of their own, and real treated groups are handled,
processed or derived separately. The deposited series contain groups that
reproduce both while the answer is still known:

  positive  the condition is absent from the treated group, so every disease
            gene is completely corrected, but everything else about a real
            treated group is kept:
              * healthy animals or lines given the same treatment
                ("treated healthy": the treatment's own effects are kept)
              * healthy units of another differentiation batch, clone,
                cohort or vehicle (batch, clone or handling kept)
  negative  the condition is untouched, so nothing is rescued:
              * vehicle or carrier only; tamoxifen without Cre; a drug whose
                target is absent
              * untreated disease units of another batch, clone or cohort

Each control experiment keeps the healthy and disease groups of its series
and replaces only the treated group, so floors and ceilings are predicted
from the same two groups exactly as for the treatment experiments
(run_cohort_calls.py), and the calibrated position and its interval are
those of analyse_v3.py. Where a positive and a negative control share the
same reference groups, the rescue fraction of each disease gene is also
compared between them (AUC among genes at p < 0.05), the real-data
counterpart of the null experiments.

    python run_real_controls.py  ->  results/tables/real_controls.csv
                                     results/tables/real_controls_auc.csv
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from analyse_v3 import _validation_frame, position_interval
from calls import RULES, simulate_rates
from config import DATA_RAW, TABDIR
from deconv import predicted_error_rates
from ndd_datasets import (LOADERS, SZTAINBERG_ASO, _by_prefix, _gsm_files,
                          _star_counts, build_frame, load_gse307181,
                          load_sztainberg)
from run_cohort_calls import observed
from run_cohort_predict import deconvolve

LEVELS = (0.90, 0.95, 0.99)


# ------------------------------------------------------------- loaders
def x_as_treated(key):
    """The series of a cohort experiment with its treated-healthy group
    (arm X) as the treated group, and the real treated group dropped."""
    def f():
        df, arm = LOADERS[key]()
        return df, {c: ("T" if a == "X" else a) for c, a in arm.items()
                    if a in ("H", "D", "X")}
    return f


def ds_wt_lamivudine(tissue):
    def f():
        from inspect_asd_files import sample_table
        df, arm = LOADERS["ds_lam_cx" if tissue == "Cortex"
                          else "ds_lam_hip"]()
        st = sample_table("GSE252135")
        new = {c: a for c, a in arm.items() if a in ("H", "D")}
        for r in st.itertuples():
            sid = r.title.split()[0]
            if (sid in df.columns and r.tissue == tissue
                    and r.genotype == "WT" and r.treatment == "Lamivudine"):
                new[sid] = "T"
        return df, new
    return f


def mia_saline_plx(tissue, sex):
    def f():
        df, arm = load_gse307181(tissue, sex)
        new = {c: a for c, a in arm.items() if a in ("H", "D")}
        new.update(_by_prefix(df.columns, {f"{tissue}_Sal_PLX_{sex}_": "T"}))
        return df, new
    return f


def prefixes(key, mapping, strict_suffix=None):
    """A cohort series relabelled by column prefix."""
    def f():
        df, _ = LOADERS[key]()
        cols = [c for c in df.columns
                if strict_suffix is None or str(c).endswith(strict_suffix)]
        return df, _by_prefix(cols, mapping)
    return f


def syngap1(t_suffix):
    """Syngap1 hippocampus (TPM): healthy and untreated groups receive the
    carrier (CSP); t_suffix picks the group used as treated."""
    def f():
        df = pd.read_csv(DATA_RAW / "GSE252400_Complte_Data_TPM.csv.gz",
                         index_col=0, usecols=range(19))
        arm = {}
        for c in df.columns:
            if c.endswith("_WT_CSP"):
                arm[c] = "H"
            elif c.endswith("_Het_CSP"):
                arm[c] = "D"
            elif c.endswith(t_suffix):
                arm[c] = "T"
        return df, arm
    return f


def cbd_wt(model):
    def f():
        df, arm = LOADERS["fxs_cbd" if model == "FMR" else "shank3_cbd"]()
        meta = pd.read_excel(DATA_RAW / "GSE295664_Counts.xlsx",
                             "MetaData").dropna(subset=["ID"])
        new = {c: a for c, a in arm.items() if a in ("H", "D")}
        for r in meta.itertuples():
            if r.ID in df.columns and r.Strain == "WT" and r.Treatment == "CBD":
                new[r.ID] = "T"
        return df, new
    return f


def dup_no_cre():
    """MECP2 duplication with the transgene floxed but no Cre: excision
    cannot happen, so nothing is rescued."""
    return load_sztainberg("GSE71229", {"Flox": "H", "F/TG/Cre veh": "D",
                                        "F/TG": "T"})


def sztainberg_cross(ref, other, t_genotype):
    """Healthy and untreated groups from one antisense series, treated
    group from the untreated (TG ctrl) or healthy (WT) mice of the
    independent series, sequenced separately at another age."""
    def f():
        a, arm_a = load_sztainberg(ref, SZTAINBERG_ASO)
        b, arm_b = load_sztainberg(other, SZTAINBERG_ASO)
        from inspect_asd_files import sample_table
        gb = sample_table(other).set_index("gsm")["genotype"]
        df = a.join(b, how="inner", lsuffix="", rsuffix="_b")
        arm = {c: x for c, x in arm_a.items() if x in ("H", "D")}
        for c in b.columns:
            if gb.get(c) == t_genotype:
                arm[c] = "T"
        return df, arm
    return f


def cdkl5_cross(ref, other, t_line):
    """CDKL5 neurons: healthy (W) and mutant (R) lines of one
    differentiation batch, treated group the mutant or healthy line of the
    other batch."""
    def f():
        df, _ = LOADERS["cdkl5_abe1"]()
        return df, _by_prefix(df.columns, {f"W{ref}_": "H", f"R{ref}_": "D",
                                           f"{t_line}{other}_": "T"})
    return f


def g118e_clones(cell_type, month, t_kind):
    """MECP2 G118E human neurons (GSE268177), two clones per genotype:
    healthy clone 32 and mutant clone 15 as reference groups, treated group
    the other healthy clone (42) or the other mutant clone (20). Replicates
    are cultures of one clone, as in the human treatment experiments."""
    def f():
        from inspect_asd_files import sample_table
        st = sample_table("GSE268177").set_index("gsm")
        df = _star_counts(_gsm_files("GSE268177_raw",
                                     "_ReadsPerGene.out.tab.gz"))
        want = {"H": ("+/y", "32"), "D": ("G118E/y", "15"),
                "T": (("+/y", "42") if t_kind == "positive"
                      else ("G118E/y", "20"))}
        arm = {}
        for gsm in df.columns:
            r = st.loc[gsm]
            if r["cell type"] != cell_type:
                continue
            t = r["title"]
            if month and f"{month}month" not in t.replace(" ", ""):
                continue
            clone = re.search(r"Clone#(\d+)", t)
            if not clone:
                continue
            for a, (g, cl) in want.items():
                if r["genotype"] == f"MECP2{g}" and clone.group(1) == cl:
                    arm[gsm] = a
        return df, arm
    return f


def load_mds_ineurons():
    """MECP2 duplication syndrome iPSC neurons (Bajikar et al. 2024):
    raw STAR counts and sample sheet from Zenodo 10.5281/zenodo.11637510.
    Four control and four MDS lines, each given no ASO, a scramble ASO and
    two MECP2 ASOs at two doses."""
    d = DATA_RAW / "zenodo_11637510"
    info = pd.read_csv(d / "MDS_iNeurons_sample_information.txt", sep="\t",
                       dtype=str)
    with open(d / "MDS_iNeurons_rawcounts_STAR.txt") as fh:
        head = fh.readline().rstrip("\n").split("\t")
    df = pd.read_csv(d / "MDS_iNeurons_rawcounts_STAR.txt", sep="\t",
                     skiprows=1, header=None, index_col=0)
    df.columns = head[-df.shape[1]:]
    df.index = df.index.astype(str).str.split(".").str[0]
    info = info.set_index("Sample_ID")
    return df, info


def mds(t_genotype, t_treatment, t_dose=None):
    """Healthy group: control lines with scramble ASO; untreated group: MDS
    lines with scramble ASO; treated group as given."""
    def f():
        df, info = load_mds_ineurons()
        arm = {}
        for sid, r in info.iterrows():
            if sid not in df.columns:
                continue
            if r.Treatment == "Ctrl_ASO" and r.Genotype == "Control":
                arm[sid] = "H"
            elif r.Treatment == "Ctrl_ASO" and r.Genotype == "MDS":
                arm[sid] = "D"
            elif (r.Genotype == t_genotype and r.Treatment == t_treatment
                  and (t_dose is None or r.ASO_dose_uM == t_dose)):
                arm[sid] = "T"
        return df, arm
    return f


# ------------------------------------------------------------- the panel
# (key, series, kind, source, loader, normalised, species, reference
#  experiment whose H and D groups are shared, description)
P, N = "positive", "negative"
TH, OB = "treated healthy", "untreated, other batch, clone or vehicle"
CONTROLS = [
    # treated healthy: the condition is absent, the treatment is not
    ("pc_fxs_ra", "GSE201672", P, TH, x_as_treated("fxs_ra"), False,
     "mouse", "fxs_ra", "wild type + retinoic acid"),
    ("pc_rtt_ngf", "GSE260963", P, TH, x_as_treated("rtt_ngf"), True,
     "mouse", "rtt_ngf", "wild type + NGF"),
    ("pc_fxs_nutlin", "GSE198403", P, TH, x_as_treated("fxs_nutlin"), False,
     "mouse", "fxs_nutlin", "wild type + Nutlin-3"),
    ("pc_fxs_rimonabant", "GSE285032", P, TH, x_as_treated("fxs_rimonabant"),
     False, "mouse", "fxs_rimonabant", "wild type + rimonabant"),
    ("pc_arid1b_fluox", "GSE189653", P, TH, x_as_treated("arid1b_fluox"),
     True, "mouse", "arid1b_fluox", "wild type + fluoxetine"),
    ("pc_btbr_asiv", "GSE271821", P, TH, x_as_treated("btbr_asiv"), True,
     "mouse", "btbr_asiv", "C57BL/6 + astragaloside IV"),
    ("pc_vpa_notch", "GSE293296", P, TH, x_as_treated("vpa_notch"), False,
     "mouse", "vpa_notch", "unexposed + Notch1/2 deletion"),
    ("pc_ds_lam_cx", "GSE252135", P, TH, ds_wt_lamivudine("Cortex"), False,
     "mouse", "ds_lam_cx", "wild type + lamivudine, cortex"),
    ("pc_ds_lam_hip", "GSE252135", P, TH, ds_wt_lamivudine("Hippocampus"),
     False, "mouse", "ds_lam_hip", "wild type + lamivudine, hippocampus"),
    ("pc_mia_hpc_f", "GSE307181", P, TH, mia_saline_plx("HPC", "F"), True,
     "mouse", "mia_plx_hpc_f", "saline offspring + PLX5622, HPC female"),
    ("pc_mia_hpc_m", "GSE307181", P, TH, mia_saline_plx("HPC", "M"), True,
     "mouse", "mia_plx_hpc_m", "saline offspring + PLX5622, HPC male"),
    ("pc_mia_pfc_f", "GSE307181", P, TH, mia_saline_plx("PFC", "F"), True,
     "mouse", "mia_plx_pfc_f", "saline offspring + PLX5622, PFC female"),
    ("pc_mia_pfc_m", "GSE307181", P, TH, mia_saline_plx("PFC", "M"), True,
     "mouse", "mia_plx_pfc_m", "saline offspring + PLX5622, PFC male"),
    ("pc_syngap1_ttk21", "GSE252400", P, TH, syngap1("_WT_CSP_TTK21"), True,
     "mouse", "syngap1_ttk21", "wild type + CSP-TTK21"),
    ("pc_fxs_cbd", "GSE295664", P, TH, cbd_wt("FMR"), False, "mouse",
     "fxs_cbd", "wild type + cannabidiol (Fmr1 reference groups)"),
    ("pc_shank3_cbd", "GSE295664", P, TH, cbd_wt("SKO"), False, "mouse",
     "shank3_cbd", "wild type + cannabidiol (Shank3 reference groups)"),
    ("pc_sma_harmine", "GSE150510", P, TH, x_as_treated("sma_harmine"),
     False, "mouse", "sma_harmine", "wild type + harmine"),
    ("pc_top1", "GSE79951", P, TH, x_as_treated("top1_topotecan"), False,
     "mouse", "top1_topotecan", "wild type + topotecan"),
    ("pc_tsc2_eft508", "GSE277844", P, TH,
     prefixes("tsc2_eft508", {"WT_DMSO_Total": "H",
                              "TSC2null_DMSO_Total": "D",
                              "WT_eFT508_Total": "T"}), False, "human",
     "tsc2_eft508", "wild-type line + eFT-508"),
    ("pc_tsc1_rapa", "GSE239412", P, TH,
     prefixes("tsc1_rapa", {"WT_DMSO": "H", "TSC1null_DMSO": "D",
                            "WT_Rapamycin": "T"}, "_Total"), False, "human",
     "tsc1_rapa", "wild-type line + rapamycin"),
    # untreated healthy units from another batch, clone, cohort or vehicle
    ("pc_syngap1_saline", "GSE252400", P, OB, syngap1("_WT_Saline"), True,
     "mouse", "syngap1_ttk21", "wild type, saline instead of carrier"),
    ("pc_dup_cross4", "GSE71233+GSE71234", P, OB,
     sztainberg_cross("GSE71233", "GSE71234", "WT"), False, "mouse",
     "dup_aso4", "wild type of the independent 8-week cohort"),
    ("pc_dup_cross8", "GSE71234+GSE71233", P, OB,
     sztainberg_cross("GSE71234", "GSE71233", "WT"), False, "mouse",
     "dup_aso8", "wild type of the independent 4-week cohort"),
    ("pc_cdkl5_b1", "GSE325168", P, OB, cdkl5_cross("1", "2", "W"), False,
     "human", "cdkl5_abe1", "control line, other differentiation batch"),
    ("pc_cdkl5_b2", "GSE325168", P, OB, cdkl5_cross("2", "1", "W"), False,
     "human", "cdkl5_abe2", "control line, other differentiation batch"),
    ("pc_g118e_npc", "GSE268177", P, OB,
     g118e_clones("iPSC-derived NPC-iNeurons", None, P), False, "human",
     "", "other healthy clone, NPC-derived neurons"),
    ("pc_g118e_1m", "GSE268177", P, OB,
     g118e_clones("iPSC-derived NGN2-iNeurons", "1", P), False, "human",
     "", "other healthy clone, NGN2 neurons 1 month"),
    ("pc_g118e_2m", "GSE268177", P, OB,
     g118e_clones("iPSC-derived NGN2-iNeurons", "2", P), False, "human",
     "", "other healthy clone, NGN2 neurons 2 months"),
    ("pc_mds_noaso", "Zenodo 11637510", P, OB, mds("Control", "No_ASO"),
     False, "human", "", "control lines without ASO"),
    # negative controls
    ("nc_syngap1_saline", "GSE252400", N, OB, syngap1("_Het_Saline"), True,
     "mouse", "syngap1_ttk21", "Syngap1+/-, saline instead of carrier"),
    ("nc_dup_nocre", "GSE71229", N, OB, dup_no_cre, False, "mouse",
     "dup_rescue", "duplication, floxed transgene without Cre"),
    ("nc_dup_cross4", "GSE71233+GSE71234", N, OB,
     sztainberg_cross("GSE71233", "GSE71234", "TG ctrl"), False, "mouse",
     "dup_aso4", "untreated duplication mice of the 8-week cohort"),
    ("nc_dup_cross8", "GSE71234+GSE71233", N, OB,
     sztainberg_cross("GSE71234", "GSE71233", "TG ctrl"), False, "mouse",
     "dup_aso8", "untreated duplication mice of the 4-week cohort"),
    ("nc_cdkl5_b1", "GSE325168", N, OB, cdkl5_cross("1", "2", "R"), False,
     "human", "cdkl5_abe1", "mutant line, other differentiation batch"),
    ("nc_cdkl5_b2", "GSE325168", N, OB, cdkl5_cross("2", "1", "R"), False,
     "human", "cdkl5_abe2", "mutant line, other differentiation batch"),
    ("nc_g118e_npc", "GSE268177", N, OB,
     g118e_clones("iPSC-derived NPC-iNeurons", None, N), False, "human",
     "", "other mutant clone, NPC-derived neurons"),
    ("nc_g118e_1m", "GSE268177", N, OB,
     g118e_clones("iPSC-derived NGN2-iNeurons", "1", N), False, "human",
     "", "other mutant clone, NGN2 neurons 1 month"),
    ("nc_g118e_2m", "GSE268177", N, OB,
     g118e_clones("iPSC-derived NGN2-iNeurons", "2", N), False, "human",
     "", "other mutant clone, NGN2 neurons 2 months"),
    ("nc_mds_noaso", "Zenodo 11637510", N, OB, mds("MDS", "No_ASO"), False,
     "human", "", "MDS lines without ASO (scramble-treated reference)"),
    ("nc_top1", "GSE79951", N, "inactive treatment",
     LOADERS["top1_topotecan"], False, "mouse", "top1_topotecan",
     "Top1 knockout + topotecan, whose target is absent"),
]
# positive and negative controls that share reference groups
PAIRS = [("pc_syngap1_saline", "nc_syngap1_saline"),
         ("pc_dup_cross4", "nc_dup_cross4"),
         ("pc_dup_cross8", "nc_dup_cross8"),
         ("pc_cdkl5_b1", "nc_cdkl5_b1"), ("pc_cdkl5_b2", "nc_cdkl5_b2"),
         ("pc_g118e_npc", "nc_g118e_npc"), ("pc_g118e_1m", "nc_g118e_1m"),
         ("pc_g118e_2m", "nc_g118e_2m"), ("pc_mds_noaso", "nc_mds_noaso"),
         ("pc_top1", "nc_top1")]


def gene_table(lx, st):
    """Per-gene disease p value and rescue fraction, with the moderated
    variance of run_cohort_calls.observed."""
    from scipy import stats
    from ebayes import fit_prior
    X = lx.to_numpy(float)
    A = {a: X[:, (st["arm"] == a).to_numpy()] for a in ("H", "D", "T")}
    nH, nD = A["H"].shape[1], A["D"].shape[1]
    df = nH + nD - 2
    s2 = (((A["H"] - A["H"].mean(1, keepdims=True)) ** 2).sum(1) +
          ((A["D"] - A["D"].mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        s2, dft = (d0 * s02 + df * s2) / (d0 + df), df + d0
    else:
        s2, dft = np.full_like(s2, s02), 1e6
    h, d, t = (A[a].mean(1) for a in ("H", "D", "T"))
    p = 2 * stats.t.sf(np.abs(d - h) / np.sqrt(s2 * (1 / nH + 1 / nD)), dft)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (d - t) / (d - h)
    return pd.DataFrame({"p": p, "rho": rho}, index=lx.index)


def auc(pos, neg):
    from scipy.stats import mannwhitneyu
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) < 30 or len(neg) < 30:
        return np.nan
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def one(spec, v):
    key, series, kind, source, loader, normalised, species, ref, desc = spec
    df, arm = loader()
    lx, st = build_frame(df, arm, normalised, name=key)
    (grid, w), nH, nD, d0, _ = deconvolve(lx, st)
    nT = int((st["arm"] == "T").sum())
    pred = simulate_rates(grid, w, nH, nD, nT, d0, n_genes=60000, seed=7)
    err = predicted_error_rates(grid, w, nH, nD, nT, seed=1, d0=d0)
    obs = observed(lx, st)
    row = dict(key=key, series=series, kind=kind, source=source,
               species=species, reference=ref, description=desc,
               n_H=nH, n_D=nD, n_T=nT, n_genes=len(lx),
               n_p05=obs["n_p05"], n_fdr05=obs["n_fdr05"],
               pred_auc_p05=err["auc_ratio_p05"],
               pred_auc_fdr=err["auc_ratio_gated"])
    pos = []
    for rule in RULES:
        fl, ce, ob = (pred[f"p05_{rule}_n"], pred[f"p05_{rule}_c"],
                      obs[f"p05_{rule}"])
        row.update({f"floor_{rule}": fl, f"ceil_{rule}": ce,
                    f"obs_{rule}": ob})
        if np.isfinite(ob) and (ce - fl) > 0.05:
            pos.append(((ob - fl) / (ce - fl), ce - fl))
    if pos:
        p = float(np.mean([x for x, _ in pos]))
        band = float(np.mean([pred[f"p05_{r}_c"] - pred[f"p05_{r}_n"]
                              for r in RULES]))
        row.update(position=p, band=band)
        for lev in LEVELS:
            lo, hi, n_near = position_interval(p, band, lev, v)
            row[f"lo{int(lev * 100)}"], row[f"hi{int(lev * 100)}"] = lo, hi
        row["n_validation"] = n_near
    return row, gene_table(lx, st)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    v = _validation_frame()
    v = v[v["m"] <= 4]
    only = set(sys.argv[1:])
    rows, genes = [], {}
    for spec in CONTROLS:
        if only and spec[0] not in only:
            continue
        try:
            row, g = one(spec, v)
        except Exception as e:          # noqa: BLE001 - report and go on
            print(f"{spec[0]}: FAILED {e!r}")
            continue
        rows.append(row)
        genes[spec[0]] = g
        print(f"{row['key']:<20} {row['kind']:<9} n={row['n_H']}/"
              f"{row['n_D']}/{row['n_T']} p05={row['n_p05']:>5} "
              f"pos={row.get('position', np.nan):+.2f} "
              f"[{row.get('lo95', np.nan):+.2f}, "
              f"{row.get('hi95', np.nan):+.2f}] band="
              f"{row.get('band', np.nan):.2f}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(TABDIR / "real_controls.csv", index=False)
    arows = []
    for a, b in PAIRS:
        if a not in genes or b not in genes:
            continue
        ga, gb = genes[a], genes[b]
        common = ga.index.intersection(gb.index)
        ga, gb = ga.loc[common], gb.loc[common]
        sel = (ga["p"] < 0.05).to_numpy()
        arows.append(dict(positive=a, negative=b, n_p05=int(sel.sum()),
                          auc_p05=auc(ga["rho"].to_numpy()[sel],
                                      gb["rho"].to_numpy()[sel]),
                          auc_all=auc(ga["rho"].to_numpy(),
                                      gb["rho"].to_numpy()),
                          pred_auc_p05=float(t.set_index("key").loc[
                              a, "pred_auc_p05"])))
    pd.DataFrame(arows).to_csv(TABDIR / "real_controls_auc.csv", index=False)
    print(pd.DataFrame(arows).to_string(index=False))
    print(f"written -> {TABDIR / 'real_controls.csv'}")
