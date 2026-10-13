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
