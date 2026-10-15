"""Build the installable package `rescuefloor` from the analysis modules.

The package answers, for a planned or published rescue experiment, the four
questions the paper says should accompany any reported share of rescued genes:

    floor    what an untreated group would be credited with
    ceiling  what a completely effective treatment would be credited with
    AUC      whether gene-level calls can be made at all at this design
    n        how many units per group a target resolution would need

It must not drift from the code that produced the paper, so its numerical
core is copied here from the analysis modules rather than rewritten, and
`test_tool.py` checks that the package reproduces the floors in
results/tables/v3_numbers.json.

    python make_tool.py   ->  tool/
"""
from __future__ import annotations

import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "tool"
PKG = OUT / "rescuefloor"

# the numerical core, copied verbatim
CORE = ["ebayes.py", "deconv.py", "calls.py"]

PYPROJECT = '''\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "rescuefloor"
version = "1.0.0"
description = "Floors, ceilings and resolution for transcriptomic rescue experiments"
readme = "README.md"
requires-python = ">=3.10"
license = {text = "MIT"}
authors = [{name = "Sireesha Puppala"}, {name = "Kasi Vamshi Mohan"},
           {name = "Tanuku V. V. S. Sai Tejesh"}, {name = "Preetham Kota"},
           {name = "Annabathula Yuva Dhanvanth"}]
dependencies = ["numpy>=1.24", "scipy>=1.10"]

[project.scripts]
rescuefloor = "rescuefloor.cli:main"

[tool.setuptools.packages.find]
include = ["rescuefloor*"]
'''

INIT = '''\
"""Floors, ceilings and resolution for transcriptomic rescue experiments.

A rescue experiment compares a treated group with a healthy and an untreated
disease group, selects the genes the condition altered, and reports the share
that moved back toward healthy. That share has a floor: the share an untreated
group would be credited with at the same design and signature. This package
computes the floor, the ceiling, the separation attainable between completely
rescued and unrescued genes, and the group size a target separation needs,
from the healthy and disease groups alone --- before any treated group exists.

    >>> from rescuefloor import plan
    >>> r = plan(healthy, disease, n_treated=4)      # genes x samples
    >>> r.floor["venn"], r.ceiling["venn"], r.auc_p05

See `rescuefloor --help` for the command line.
"""
from .api import Design, Reading, plan, read_experiment, required_n

__all__ = ["Design", "Reading", "plan", "read_experiment", "required_n"]
__version__ = "1.0.0"
'''

API = '''\
"""The public interface: plan an experiment, or read a reported share."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .calls import RULES, calls, rates, simulate_rates
from .deconv import npmle, predicted_error_rates
from .ebayes import fit_prior

GATES = ("p05", "fdr05")


def _moderated(H, D):
    """Pooled residual variance, moderated across genes, with its degrees of
    freedom and the prior degrees of freedom."""
    H, D = np.asarray(H, float), np.asarray(D, float)
    df = H.shape[1] + D.shape[1] - 2
    s2 = (((H - H.mean(1, keepdims=True)) ** 2).sum(1) +
          ((D - D.mean(1, keepdims=True)) ** 2).sum(1)) / df
    d0, s02 = fit_prior(s2, df)
    if np.isfinite(d0):
        return (d0 * s02 + df * s2) / (d0 + df), df + d0, d0
    return np.full_like(s2, s02), 1e6, np.inf


def _effects(H, D):
    """Deconvolved distribution of true standardised disease effects."""
    s2, _, d0 = _moderated(H, D)
    x = (np.asarray(D, float).mean(1) - np.asarray(H, float).mean(1)) \\
        / np.sqrt(s2)
    nH, nD = np.shape(H)[1], np.shape(D)[1]
    grid, w = npmle(x, 1 / nH + 1 / nD)
    return grid, w, (0.0 if not np.isfinite(d0) else d0)


@dataclass
class Design:
    """What a design can do, before any treated group exists."""
    n_healthy: int
    n_disease: int
    n_treated: int
    floor: dict = field(default_factory=dict)
    ceiling: dict = field(default_factory=dict)
    auc_p05: float = float("nan")
    auc_fdr: float = float("nan")
    auc_all: float = float("nan")
    frac_fdr: float = float("nan")
    gate: str = "p05"

    @property
    def band(self):
        """Mean distance between floor and ceiling over the four criteria."""
        return float(np.mean([self.ceiling[r] - self.floor[r]
                              for r in RULES]))

    @property
    def informative(self):
        """Whether a reported share can be placed at all. Validation showed
        the error standard deviation exceeds 0.6 below a band of 0.25."""
        return self.band >= 0.25

    def __str__(self):
        g = self.gate
        lines = [f"design: {self.n_healthy} healthy, {self.n_disease} "
                 f"untreated, {self.n_treated} treated; disease genes at "
                 f"{'FDR < 0.05' if g == 'fdr05' else 'p < 0.05'}",
                 f"  separation (AUC) among disease genes: {self.auc_p05:.2f}"
                 f"   over all genes: {self.auc_all:.2f}",
                 f"  genes passing FDR < 0.05: {100 * self.frac_fdr:.1f}%",
                 "  criterion                               floor  ceiling"]
        for r in RULES:
            lines.append(f"  {LABEL[r]:<38}  {self.floor[r]:5.2f}   "
                         f"{self.ceiling[r]:5.2f}")
        lines.append(f"  band {self.band:.2f}"
                     + ("" if self.informative else
                        "  -- too narrow to read a share against"))
        return "\\n".join(lines)


LABEL = {"direction": "moved toward healthy (any amount)",
         "ratio": "half or more of the effect recovered",
         "venn": "no longer significantly different",
         "reversal": "significantly reversed"}


def plan(healthy, disease, n_treated=None, gate="p05", n_genes=60000, seed=7):
    """Floors, ceilings and resolution for an experiment with these healthy
    and disease groups and `n_treated` treated units.

    healthy, disease : arrays of log2 expression, genes x samples, already
                       filtered and normalised.
    """
    H = np.asarray(healthy, float)
    D = np.asarray(disease, float)
    nH, nD = H.shape[1], D.shape[1]
    nT = int(n_treated or nD)
    grid, w, d0 = _effects(H, D)
    pred = simulate_rates(grid, w, nH, nD, nT, d0, n_genes=n_genes, seed=seed)
    err = predicted_error_rates(grid, w, nH, nD, nT, seed=seed, d0=d0)
    return Design(nH, nD, nT, gate=gate,
                  floor={r: pred[f"{gate}_{r}_n"] for r in RULES},
                  ceiling={r: pred[f"{gate}_{r}_c"] for r in RULES},
                  auc_p05=err["auc_ratio_p05"], auc_fdr=err["auc_ratio_gated"],
                  auc_all=err["auc_ratio"], frac_fdr=err["frac_gated"])


@dataclass
class Reading:
    """A reported share placed between its floor and ceiling."""
    design: Design
    observed: dict
    position: float
    informative: bool

    def __str__(self):
        out = [str(self.design), "  reported share and position:"]
        for r in RULES:
            o = self.observed.get(r, float("nan"))
            if np.isfinite(o):
                f, c = self.design.floor[r], self.design.ceiling[r]
                p = (o - f) / (c - f) if (c - f) > 0.05 else float("nan")
                out.append(f"  {LABEL[r]:<38}  {o:5.2f}   position "
                           + (f"{p:5.2f}" if np.isfinite(p) else "   --"))
        if self.informative:
            out.append(f"  mean position {self.position:.2f} "
                       "(0 = no rescue, 1 = complete rescue)")
        else:
            out.append("  the band is too narrow: this experiment cannot "
                       "distinguish an effective treatment from none")
        return "\\n".join(out)


def read_experiment(healthy, disease, treated, gate="p05", **kw):
    """Read a real experiment: its observed shares, floors, ceilings and
    calibrated position. Arrays are genes x samples, on a log2 scale."""
    H, D, T = (np.asarray(a, float) for a in (healthy, disease, treated))
    design = plan(H, D, T.shape[1], gate=gate, **kw)
    s2, dft, _ = _moderated(H, D)
    g, r = calls(H.mean(1), D.mean(1), T.mean(1), s2, dft,
                 H.shape[1], D.shape[1], T.shape[1])
    obs = {k: v for k, v in rates(g, r).items()}
    observed = {rule: obs.get(f"{gate}_{rule}", float("nan"))
                for rule in RULES}
    pos = []
    for rule in RULES:
        f, c = design.floor[rule], design.ceiling[rule]
        o = observed[rule]
        if np.isfinite(o) and (c - f) > 0.05:
            pos.append((o - f) / (c - f))
    return Reading(design, observed,
                   float(np.mean(pos)) if pos else float("nan"),
                   design.informative)


def required_n(healthy, disease, target=0.8, gate="p05", among="p05",
               candidates=(3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40),
               seed=7):
    """Smallest group size, among `candidates`, whose predicted separation
    among the selected genes reaches `target`. Returns (n, auc) or
    (None, best auc) if no candidate reaches it."""
    H, D = np.asarray(healthy, float), np.asarray(disease, float)
    grid, w, d0 = _effects(H, D)
    key = {"p05": "auc_ratio_p05", "fdr05": "auc_ratio_gated",
           "all": "auc_ratio"}[among]
    best = (None, 0.0)
    for n in candidates:
        a = predicted_error_rates(grid, w, n, n, n, seed=seed, d0=d0)[key]
        if np.isfinite(a) and a > best[1]:
            best = (n, float(a))
        if np.isfinite(a) and a >= target:
            return n, float(a)
    return None, best[1]
'''

CLI = '''\
"""Command line: floors and ceilings from a counts table."""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .api import plan, read_experiment, required_n


def _read_matrix(path, sep=None):
    """Genes x samples, first column gene identifiers, first row sample
    names. Accepts tab- or comma-separated text, optionally gzipped."""
    import csv
    import gzip
    import io
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", newline="", errors="replace") as fh:
        text = fh.read()
    if sep is None:
        sep = "\\t" if text.count("\\t") >= text.count(",") else ","
    rows = list(csv.reader(io.StringIO(text), delimiter=sep))
    header = rows[0]
    names = header[1:]
    genes, vals = [], []
    for r in rows[1:]:
        if not r or len(r) < 2:
            continue
        genes.append(r[0])
        vals.append([float(v) if v not in ("", "NA", "NaN") else np.nan
                     for v in r[1:1 + len(names)]])
    return np.array(vals, float), names, genes


def _normalise(counts, log=True, min_cpm=1.0, n_min=2):
    """Median-of-ratios size factors and a log2 transform, as in the paper.
    Pass --already-log to skip."""
    if not log:
        return counts
    x = np.clip(counts, 0, None)
    lib = x.sum(axis=0)
    cpm = x / np.where(lib > 0, lib, 1) * 1e6
    keep = (cpm >= min_cpm).sum(axis=1) >= n_min
    x = x[keep]
    ok = (x > 0).all(axis=1)
    if ok.sum() > 100:
        lg = np.log(x[ok])
        sf = np.exp(np.median(lg - lg.mean(axis=1, keepdims=True), axis=0))
        sf = sf / np.exp(np.mean(np.log(sf)))
    else:
        sf = lib / lib.mean() if lib.mean() else np.ones(x.shape[1])
    return np.log2(x / sf + 1.0)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="rescuefloor",
        description="Floors, ceilings and resolution for a transcriptomic "
                    "rescue experiment.")
    p.add_argument("counts", help="counts table, genes x samples "
                                  "(.csv/.tsv, optionally .gz)")
    p.add_argument("--healthy", required=True,
                   help="comma-separated sample names of the healthy group")
    p.add_argument("--disease", required=True,
                   help="comma-separated sample names of the untreated group")
    p.add_argument("--treated", default=None,
                   help="sample names of the treated group; if given, the "
                        "reported shares are read against their floors")
    p.add_argument("-n", "--n-treated", type=int, default=None,
                   help="planned treated group size (default: as disease)")
    p.add_argument("--gate", choices=("p05", "fdr05"), default="p05",
                   help="how disease genes are selected (default p05)")
    p.add_argument("--already-log", action="store_true",
                   help="the table is already normalised and log2")
    p.add_argument("--target", type=float, default=0.8,
                   help="target separation for the required group size")
    a = p.parse_args(argv)

    X, names, _ = _read_matrix(a.counts)
    idx = {s: i for i, s in enumerate(names)}

    def cols(spec):
        want = [s.strip() for s in spec.split(",") if s.strip()]
        missing = [s for s in want if s not in idx]
        if missing:
            p.error(f"sample(s) not in the table: {', '.join(missing)}")
        return [idx[s] for s in want]

    h, d = cols(a.healthy), cols(a.disease)
    t = cols(a.treated) if a.treated else []
    use = h + d + t
    Y = _normalise(X[:, use], log=not a.already_log,
                   n_min=min(len(h), len(d)))
    H = Y[:, :len(h)]
    D = Y[:, len(h):len(h) + len(d)]
    if t:
        T = Y[:, len(h) + len(d):]
        print(read_experiment(H, D, T, gate=a.gate))
    else:
        print(plan(H, D, a.n_treated, gate=a.gate))
    n, auc = required_n(H, D, target=a.target, gate=a.gate)
    if n:
        print(f"  to reach AUC {a.target:.2f} among disease genes: "
              f"{n} units per group (predicted {auc:.2f})")
    else:
        print(f"  no group size up to 40 reaches AUC {a.target:.2f} "
              f"(best {auc:.2f}): treat this signature at the signature "
              f"level, not gene by gene")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

README = '''\
# rescuefloor

Floors, ceilings and resolution for transcriptomic rescue experiments.

A rescue experiment compares a treated group with a healthy and an untreated
disease group, selects the genes the condition altered, and reports the share
that moved back toward healthy. That share has a **floor**: the share an
untreated group would be credited with at the same design and signature. In
26 human neurodevelopmental datasets the floor ran from 16% to 75% of disease
genes depending on the criterion, so a reported share means little until it is
set against it.

This package computes, from the healthy and disease groups alone and before
any treated group exists:

* the **floor** and **ceiling** of each of the four published criteria;
* the **separation** (AUC) attainable between completely rescued and
  unrescued genes, among the genes a study would classify;
* the **group size** a target separation would need;
* and, if a treated group is supplied, the **calibrated position** of the
  reported share between its floor and ceiling.

It is the tool behind Puppala et al., *How many genes can a transcriptomic
rescue experiment resolve? Experiments with known outcomes in autism and
related neurodevelopmental conditions*. A static planning page for the 26
neurodevelopmental signatures of the paper is in `planner.html`. MIT
licensed.

## Install

    pip install rescuefloor

## Command line

    rescuefloor counts.tsv --healthy WT1,WT2,WT3 --disease KO1,KO2,KO3
    rescuefloor counts.tsv --healthy WT1,WT2,WT3 --disease KO1,KO2,KO3 \\
                --treated TR1,TR2,TR3

The table is genes by samples, with gene identifiers in the first column and
sample names in the first row; raw counts are normalised and log-transformed
the same way as in the paper unless `--already-log` is given.

## Python

    import numpy as np
    from rescuefloor import plan, read_experiment, required_n

    d = plan(healthy, disease, n_treated=4)      # arrays, genes x samples
    d.floor["venn"], d.ceiling["venn"], d.auc_p05, d.informative

    r = read_experiment(healthy, disease, treated)
    r.position            # 0 = no rescue, 1 = complete rescue

    required_n(healthy, disease, target=0.8)     # (n per group, predicted AUC)

## Reporting checklist

Report, for every share of rescued genes:

1. the criterion, and how disease genes were selected;
2. units per group in each of the three groups;
3. the **floor** and **ceiling** at that design and signature;
4. the **calibrated position** with an interval, or a statement that the band
   is too narrow to place the share;
5. whether gene-level claims rest on genes passing a false discovery rate
   filter --- and if not, that they are not gene-level claims.
'''

TEST = '''\
"""The package must reproduce the paper's numbers.

Checks the floors and ceilings computed by `rescuefloor.plan` against the
record written by the analysis (results/tables/v3_numbers.json) for the
treatment experiments, and the internal consistency of the reading.

    python -m pytest test_tool.py        (or: python test_tool.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tool"))
sys.path.insert(0, str(ROOT / "src"))

from rescuefloor import plan, read_experiment, required_n   # noqa: E402

RULES = ("direction", "ratio", "venn", "reversal")
TOL = 0.03          # simulation noise between runs with different seeds


def _numbers():
    f = ROOT / "results" / "tables" / "v3_numbers.json"
    return {k: v["value"] for k, v in json.loads(f.read_text()).items()}


def test_matches_paper():
    from ndd_datasets import STUDIES, build
    N = _numbers()
    checked = 0
    for s in STUDIES:
        key = f"cohort_{s.key}_p05_venn_floor"
        if key not in N or N[key] is None:
            continue
        lx, st = build(s)
        arm = st["arm"].to_numpy()
        X = lx.to_numpy(float)
        H, D, T = (X[:, arm == a] for a in ("H", "D", "T"))
        r = read_experiment(H, D, T)
        for rule in RULES:
            want = N.get(f"cohort_{s.key}_p05_{rule}_floor")
            if want is None:
                continue
            got = r.design.floor[rule]
            assert abs(got - want) < TOL, (s.key, rule, got, want)
            want_c = N[f"cohort_{s.key}_p05_{rule}_ceil"]
            assert abs(r.design.ceiling[rule] - want_c) < TOL, (s.key, rule)
            want_o = N[f"cohort_{s.key}_p05_{rule}_obs"]
            if want_o is not None:
                assert abs(r.observed[rule] - want_o) < 1e-9, (s.key, rule)
        checked += 1
    assert checked >= 5, f"only {checked} experiments checked"
    print(f"floors, ceilings and shares match the paper in {checked} "
          "experiments")


def test_plan_and_required_n():
    rng = np.random.default_rng(0)
    g = 8000
    mu = rng.normal(0, 1.2, g) * (rng.random(g) < 0.2)
    H = rng.normal(0, 1, (g, 6))
    D = mu[:, None] + rng.normal(0, 1, (g, 6))
    d = plan(H, D, n_treated=6)
    assert 0 <= d.floor["venn"] <= d.ceiling["venn"] <= 1
    assert 0.5 <= d.auc_p05 <= 1.0
    n, auc = required_n(H, D, target=0.9)
    assert n is None or n >= 3
    print(f"planning works: AUC {d.auc_p05:.2f}, band {d.band:.2f}, "
          f"n for 0.9 = {n}")


if __name__ == "__main__":
    test_plan_and_required_n()
    test_matches_paper()
    print("ok")
'''


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    PKG.mkdir(parents=True)
    for name in CORE:
        src = (HERE / name).read_text(encoding="utf-8")
        # the copies are self-contained: imports between them become relative
        for other in CORE:
            stem = other[:-3]
            src = src.replace(f"from {stem} import", f"from .{stem} import")
            src = src.replace(f"import {stem}\n", f"from . import {stem}\n")
        # a comment, not a docstring: `from __future__` must stay first
        header = (f"# Copied verbatim from src/{name} by make_tool.py.\n"
                  f"# Do not edit here: edit src/{name} and rebuild.\n")
        (PKG / name).write_text(header + src, encoding="utf-8")
    (PKG / "__init__.py").write_text(INIT, encoding="utf-8")
    (PKG / "api.py").write_text(API, encoding="utf-8")
    (PKG / "cli.py").write_text(CLI, encoding="utf-8")
    (OUT / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    shutil.copy(ROOT / "LICENSE", OUT / "LICENSE")
    (HERE / "test_tool.py").write_text(TEST, encoding="utf-8")
    print(f"written -> {OUT}")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(OUT)}")


if __name__ == "__main__":
    main()
