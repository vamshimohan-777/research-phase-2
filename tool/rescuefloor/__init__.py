"""Floors, ceilings and resolution for transcriptomic rescue experiments.

A rescue experiment compares a treated group with a healthy and an untreated
disease group, selects the genes the condition altered, and reports the share
that moved back toward healthy. That share has a floor: the share an untreated
group would be credited with at the same design and signature. This package
computes the floor, the ceiling, the separation attainable between completely
rescued and unrescued genes, and the group size a target separation needs,
from the healthy and disease groups alone --- before any treated group exists.

    >>> from rescuefloor import plan, read_graded, resolvable
    >>> r = plan(healthy, disease, n_treated=4)      # genes x samples
    >>> r.floor["venn"], r.ceiling["venn"], r.auc_p05
    >>> resolvable(healthy, disease, n=4)            # share of genes
    >>> g = read_graded(healthy, disease, treated)
    >>> g.answered, g.mean_rescue, g.interval

See `rescuefloor --help` for the command line.
"""
from .api import (Design, GradedReading, Reading, bayes_limit, plan,
                  read_experiment, read_graded, required_n, resolvable)

__all__ = ["Design", "GradedReading", "Reading", "bayes_limit", "plan",
           "read_experiment", "read_graded", "required_n", "resolvable"]
__version__ = "2.0.0"
