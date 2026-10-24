"""Freeze the fit rule on the refined extra-variance grid.

Analysis plan v10, section 3.1(c): the profile of the treated group's extra
variance was refined (ebrescue.TAU_FINE), so the fit rule's threshold --- the
99th percentile of the graded model's extra variance in labelled experiments
of exchangeable datasets, the version-9 rule --- is recomputed from the
labelled experiments alone and written down, with a time stamp and the
checksum of the table it came from, before any real experiment is read on the
refined grid. The 97.5th and 99.5th percentiles are kept for the sensitivity
analysis the plan asks for.

    python freeze_fit_rule.py  ->  results/tables/v10_fit_rule.json
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np

from config import TABDIR
from run_selective import TAU_Q, tau_threshold, validation_frame


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    src = TABDIR / "graded_validation_raw.csv"
    d = validation_frame()
    thr, n_ex = tau_threshold(d)
    ex = d.loc[~d["structured"], "tau_g"].dropna()
    real = TABDIR / "eb_readings.csv"
    rec = dict(
        rule="abstain when the extra variance exceeds the threshold",
        quantile=TAU_Q,
        threshold=thr,
        threshold_q975=float(np.quantile(ex, 0.975)),
        threshold_q995=float(np.quantile(ex, 0.995)),
        n_exchangeable_experiments=int(n_ex),
        n_labelled_experiments=int(len(d)),
        frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        source=src.name,
        source_sha256=sha256(src),
        # the real readings at freezing time are the version-9 ones: their
        # modification time must predate the freeze
        real_readings_mtime_at_freeze=(
            dt.datetime.fromtimestamp(real.stat().st_mtime, dt.timezone.utc)
            .isoformat(timespec="seconds") if real.exists() else None),
    )
    out = TABDIR / "v10_fit_rule.json"
    out.write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    print(f"written -> {out}")
