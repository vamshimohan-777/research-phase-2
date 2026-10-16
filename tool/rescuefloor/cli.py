"""Command line: floors and ceilings from a counts table."""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .api import plan, read_experiment, read_graded, required_n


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
        sep = "\t" if text.count("\t") >= text.count(",") else ","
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
        g = read_graded(H, D, T, gate=a.gate)
        print("  graded reading:")
        print("\n".join(str(g).split("\n")[-2:] if g.answered
                        else str(g).split("\n")[-1:]))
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
