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
