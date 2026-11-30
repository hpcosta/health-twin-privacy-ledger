# SPDX-License-Identifier: Apache-2.0
"""Exact finite-model inference: what does someone who knows these facts believe?

The recipient's prior is uniform over the published synthetic population (they know the
population but not which record is the target). Knowing facts {attr: value} about the target
restricts the candidate set to records consistent with every fact; the posterior of a
protected condition is the share of consistent records that have it. No sampling, no model.
"""
from htledger.synth import CONDITIONS


def consistent(pop, known):
    mask = (1 << pop.n) - 1
    for attr, val in known.items():
        col = pop.columns[attr]
        mask &= col if val else ~col
    return mask


def posterior(pop, known, condition):
    """P(condition | known) over the finite population.

    An impossible transcript (no consistent record) returns 1.0: fail closed, treat as
    revealing. It cannot occur when every fact is true of a record in the population.
    """
    mask = consistent(pop, known)
    total = mask.bit_count()
    if total == 0:
        return 1.0
    return (mask & pop.columns[condition]).bit_count() / total


def max_posterior(pop, known):
    """Highest posterior over all protected conditions, and which condition it is."""
    best = max(CONDITIONS, key=lambda c: posterior(pop, known, c))
    return posterior(pop, known, best), best
