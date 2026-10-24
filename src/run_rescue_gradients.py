"""Rescue gradients per experiment and the MECP2 long-gene test (amendment 1,
N1).

For each experiment used in H1 and each of 12 pre-specified gene properties,
rho_g = a_e + b_e z_g is fitted by maximum likelihood on the experiment's
tabulated per-gene log-likelihoods (gene_model.interp), over its
disease-affected protein-coding genes with the property present, z_g being
the property standardised over those genes; the standard error of b_e comes
from the observed information. Experiments with fewer than 200 such genes are
skipped for that property.

b_e is the change in rescue fraction per SD of the property. Experiments of
one series are combined by inverse-variance weighting, and series are pooled
by random-effects meta-analysis (REML):
- overall, with BH across the 12 properties (exploratory);
- by treatment class, disease group and species.

The confirmatory secondary test: in MECP2-model experiments with causal-gene
restoration, the pooled b(log_span) > 0 (one-sided, alpha = 0.05). The
exploratory directional tests (glia vs neuron specificity; the posterior
disease-effect size under causal restoration) are reported alongside.

    python run_rescue_gradients.py <tables dir> <meta csv> [all]
        -> results/tables/v10_gradients_experiments.csv
           results/tables/v10_gradients_pooled.csv
           results/tables/v10_gradients_mecp2.csv
"all" uses every experiment read, including those the fit rule abstains on
(sensitivity), with "_all" added to the file names.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

import gene_model as gm
from config import TABDIR
from ebayes import bh_fdr

FEATURES = ["log_span", "loeuf", "sfari_score", "fmrp_target",
            "mecp2_repressed", "chd8_target", "syngo_any", "spec_exc",
            "spec_inh", "spec_astro", "spec_oligo", "spec_micro"]
EXTRA = ["abs_delta"]                    # from the experiment itself (G7)
# amendment 2, R3 (post hoc): the architecture features carrying H2
POSTHOC = ["gc", "log_tx_len"]
MIN_GENES = 200
GLIA = ["spec_astro", "spec_oligo", "spec_micro"]
NEURON = ["spec_exc", "spec_inh"]


def fit_gradient(logL, z, a0):
    """MLE of (a, b) in rho = a + b z, with the covariance from the observed
    information (numerical Hessian of the summed log-likelihood)."""
    def nll(p):
        v, _, _ = gm.interp(logL, p[0] + p[1] * z)
        return -float(v.sum())

    def grad(p):
        _, d1, _ = gm.interp(logL, p[0] + p[1] * z)
        return -np.array([d1.sum(), (d1 * z).sum()])

    res = optimize.minimize(nll, x0=[a0, 0.0], jac=grad, method="L-BFGS-B",
                            bounds=[(gm.LO + 0.05, gm.HI - 0.05), (-1.0, 1.0)])
    a, b = res.x
    _, _, d2 = gm.interp(logL, a + b * z)
    H = -np.array([[d2.sum(), (d2 * z).sum()],
                   [(d2 * z).sum(), (d2 * z * z).sum()]])
    try:
        cov = np.linalg.inv(H)
        se = float(np.sqrt(cov[1, 1])) if cov[1, 1] > 0 else np.nan
    except np.linalg.LinAlgError:
        se = np.nan
    at_bound = abs(b) >= 0.999
    return float(a), float(b), se, bool(res.success and not at_bound)


def experiment_gradients(tab_dir, meta):
    feats = {sp: pd.read_csv(TABDIR / f"v10_gene_features_{sp}.csv.gz",
                             index_col=0, low_memory=False)
             for sp in ("human", "mouse")}
    rows = []
    for _, e in meta.iterrows():
        z = np.load(Path(tab_dir) / f"{e['key']}.npz", allow_pickle=False)
        sp = e["species"] if e["species"] in feats else "human"
        F = feats[sp]
        fr = z["feat_row"]
        coding = (fr >= 0) & (F["gene_type"].to_numpy()[np.maximum(fr, 0)]
                              == "protein_coding")
        aff = coding & (z["p_aff"] >= 0.5)
        L = z["logL"].astype(np.float32)
        L -= L.max(axis=1, keepdims=True)
        for f in FEATURES + POSTHOC + EXTRA:
            v = (z[f] if f in EXTRA else
                 np.where(fr >= 0, F[f].to_numpy(float)[np.maximum(fr, 0)],
                          np.nan))
            m = aff & np.isfinite(v)
            if m.sum() < MIN_GENES or np.nanstd(v[m]) == 0:
                continue
            zz = (v[m] - v[m].mean()) / v[m].std()
            a, b, se, ok = fit_gradient(L[m], zz, float(e["rho0"]))
            rows.append(dict(key=e["key"], series=e["series"],
                             disorder=e["disorder"],
                             treatment_class=e["treatment_class"],
                             disease_group=e["disease_group"],
                             species=e["species"],
                             confounded=bool(e.get("confounded", False)),
                             feature=f, genes=int(m.sum()), a=a, b=b, se=se,
                             ok=ok))
    return pd.DataFrame(rows)


def reml(y, v):
    """Random-effects meta-analysis by REML: pooled mean, its SE, tau^2."""
    y, v = np.asarray(y, float), np.asarray(v, float)
    if len(y) == 1:
        return float(y[0]), float(np.sqrt(v[0])), 0.0

    def nll(t2):
        w = 1 / (v + t2)
        mu = (w * y).sum() / w.sum()
        return 0.5 * (np.log(v + t2).sum() + np.log(w.sum()) +
                      (w * (y - mu) ** 2).sum())
    t2 = optimize.minimize_scalar(nll, bounds=(0, max(10 * y.var(), 1e-6)),
                                  method="bounded").x
    w = 1 / (v + t2)
    mu = (w * y).sum() / w.sum()
    return float(mu), float(np.sqrt(1 / w.sum())), float(t2)


def by_series(d):
    """Experiments of one series combined by inverse-variance weighting."""
    out = []
    for (s, f), g in d.groupby(["series", "feature"]):
        w = 1 / g["se"] ** 2
        out.append(dict(series=s, feature=f, b=float((w * g["b"]).sum() /
                                                     w.sum()),
                        v=float(1 / w.sum()), experiments=len(g),
                        treatment_class=g["treatment_class"].mode()[0],
                        disease_group=g["disease_group"].mode()[0],
                        species=g["species"].mode()[0]))
    return pd.DataFrame(out)


def pool(s, label):
    mu, se, t2 = reml(s["b"], s["v"])
    k = len(s)
    q = float((((s["b"] - mu) ** 2) / s["v"]).sum()) if k > 1 else 0.0
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return dict(scope=label, series=k, b=mu, se=se,
                ci_lo=mu - 1.96 * se, ci_hi=mu + 1.96 * se,
                z=mu / se, p=float(2 * stats.norm.sf(abs(mu / se))),
                p_greater=float(stats.norm.sf(mu / se)), tau2=t2, i2=i2)


def main():
    tab_dir, meta_csv = sys.argv[1], sys.argv[2]
    use_all = len(sys.argv) > 3 and sys.argv[3] == "all"
    sfx = "_all" if use_all else ""
    meta = pd.read_csv(meta_csv)
    from treatment_classes import EXCLUDED_FROM_MODEL
    meta = meta[~meta["key"].isin(EXCLUDED_FROM_MODEL)]
    if not use_all:
        meta = meta[meta["fit_ok"].astype(bool)]
    d = experiment_gradients(tab_dir, meta)
    d.to_csv(TABDIR / f"v10_gradients_experiments{sfx}.csv", index=False)
    d = d[d["ok"] & np.isfinite(d["se"]) & (d["se"] > 0)]
    s = by_series(d)
    pooled = []
    for f, g in s.groupby("feature"):
        pooled.append(dict(feature=f, **pool(g, "overall")))
        for col in ("treatment_class", "disease_group", "species"):
            for lv, h in g.groupby(col):
                pooled.append(dict(feature=f, **pool(h, f"{col}={lv}")))
    P = pd.DataFrame(pooled)
    ov = P["scope"] == "overall"
    fam = ov & P["feature"].isin(FEATURES)
    P["q_bh"] = np.nan
    P.loc[fam, "q_bh"] = bh_fdr(P.loc[fam, "p"].to_numpy())
    post = ov & P["feature"].isin(POSTHOC)
    P.loc[post, "q_bh"] = bh_fdr(P.loc[post, "p"].to_numpy())
    P["family"] = np.where(P["feature"].isin(FEATURES), "registered",
                           np.where(P["feature"].isin(POSTHOC),
                                    "post hoc (amendment 2)", "G7"))
    P.to_csv(TABDIR / f"v10_gradients_pooled{sfx}.csv", index=False)
    # confirmatory secondary: long genes under MECP2 restoration
    mec = d[d["disorder"].str.upper().str.contains("MECP2|RETT")]
    rows = []
    for scope, x in (("MECP2 models, causal restoration",
                      mec[(mec["treatment_class"] == "causal") &
                          ~mec["confounded"]]),
                     ("MECP2 models, other treatments",
                      mec[mec["treatment_class"] != "causal"])):
        g = by_series(x[x["feature"] == "log_span"])
        if len(g):
            rows.append(dict(test=scope, experiments=int(g["experiments"]
                                                         .sum()),
                             **pool(g, scope)))
        for f in POSTHOC:                       # amendment 2, R3
            g = by_series(x[x["feature"] == f])
            if len(g):
                rows.append(dict(test=f"{scope}, {f} (post hoc)",
                                 experiments=int(g["experiments"].sum()),
                                 **pool(g, scope)))
    # exploratory directional tests
    ov_s = s[s["feature"].isin(GLIA + NEURON)]
    glia = ov_s[ov_s["feature"].isin(GLIA)].groupby("series")["b"].mean()
    neur = ov_s[ov_s["feature"].isin(NEURON)].groupby("series")["b"].mean()
    both = pd.concat([glia, neur], axis=1, keys=["glia", "neuron"]).dropna()
    if len(both) >= 3:
        diff = both["glia"] - both["neuron"]
        w = stats.wilcoxon(diff)
        rows.append(dict(test="glia minus neuron specificity gradient "
                              "(series, Wilcoxon)", series=len(both),
                         b=float(diff.median()), p=float(w.pvalue)))
    cz = s[(s["feature"] == "abs_delta") & (s["treatment_class"] == "causal")]
    if len(cz):
        rows.append(dict(test="disease-effect size gradient, causal "
                              "restoration", experiments=int(cz["experiments"]
                                                             .sum()),
                         **pool(cz, "causal")))
    M = pd.DataFrame(rows)
    M.to_csv(TABDIR / f"v10_gradients_mecp2{sfx}.csv", index=False)
    pd.set_option("display.width", 200)
    print(P[ov].round(4).to_string(index=False))
    print(M.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
