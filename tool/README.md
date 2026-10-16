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
* the **Bayes limit** of a gene-level call and the **resolvable fraction**
  of genes at a planned group size;
* and, if a treated group is supplied, the **calibrated position** of the
  reported share between its floor and ceiling, and the graded
  latent-variable model's **mean rescue fraction** with a validated 95%
  interval, each gene's posterior rescue fraction and a refractory list
  with a controlled false discovery proportion --- or an **abstention**,
  when the design cannot tell no rescue from complete rescue (power rule) or
  the treated group fits neither reference group (fit rule).

It is the tool behind Puppala et al., *Machine learning from experiments
with known outcomes for reading transcriptomic rescue in autism and related
neurodevelopmental conditions*. A static planning page for the 26
neurodevelopmental signatures of the paper is in `planner.html`. MIT
licensed.

## Install

    pip install rescuefloor

## Command line

    rescuefloor counts.tsv --healthy WT1,WT2,WT3 --disease KO1,KO2,KO3
    rescuefloor counts.tsv --healthy WT1,WT2,WT3 --disease KO1,KO2,KO3 \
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

    resolvable(healthy, disease, n=4)            # share of resolvable genes
    g = read_graded(healthy, disease, treated)
    g.answered, g.mean_rescue, g.interval, g.gene_rescue

## Reporting checklist

Report, for every share of rescued genes:

1. the criterion, and how disease genes were selected;
2. units per group in each of the three groups;
3. the **floor** and **ceiling** at that design and signature;
4. the **mean rescue fraction** or **calibrated position** with a validated
   interval, or the abstention and its reason;
5. whether gene-level claims rest on genes passing a false discovery rate
   filter --- and if not, that they are not gene-level claims.
