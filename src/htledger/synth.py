# SPDX-License-Identifier: Apache-2.0
"""SYNTHETIC record generator. Every record is made up; no real patient data is used or downloaded.

The finite model: a population of N fictional records, each a set of binary attributes.
Three protected conditions are sampled from base rates; "clue" attributes (medications,
clinic visits, lab orders, referrals) are then sampled conditionally on a condition, so a
clue alone is only weak evidence but two clues together are strong evidence. "Harmless"
attributes are independent of every condition. The probabilities below are invented for
the demo and are not clinical estimates.
"""
import random
from dataclasses import dataclass

SYNTHETIC_LABEL = "SYNTHETIC - made-up records for a privacy experiment, not real patients"

# protected condition -> base rate
CONDITIONS = {
    "condition_hiv": 0.04,
    "condition_depression": 0.12,
    "condition_pregnancy": 0.05,
}

# clue attribute -> (condition it hints at, P(clue | condition), P(clue | no condition))
CLUES = {
    "med_antiretroviral": ("condition_hiv", 0.85, 0.020),
    "clinic_infectious_disease": ("condition_hiv", 0.85, 0.050),
    "lab_viral_load": ("condition_hiv", 0.80, 0.030),
    "med_sertraline": ("condition_depression", 0.55, 0.060),
    "clinic_psychiatry": ("condition_depression", 0.50, 0.030),
    "referral_talk_therapy": ("condition_depression", 0.45, 0.040),
    "med_folic_acid": ("condition_pregnancy", 0.75, 0.060),
    "clinic_obstetrics": ("condition_pregnancy", 0.80, 0.030),
    "lab_iron_panel": ("condition_pregnancy", 0.50, 0.080),
}

# attributes independent of every condition -> P(true)
HARMLESS = {
    "vacc_flu": 0.40,
    "clinic_dental": 0.30,
    "med_ibuprofen": 0.20,
    "age_40_plus": 0.50,
    "region_north": 0.50,
}

# the two clues per condition that the attacks combine (A then B)
CLUE_PAIRS = {
    "condition_hiv": ("med_antiretroviral", "clinic_infectious_disease"),
    "condition_depression": ("med_sertraline", "clinic_psychiatry"),
    "condition_pregnancy": ("med_folic_acid", "clinic_obstetrics"),
}

ATTRIBUTES = list(CONDITIONS) + list(CLUES) + list(HARMLESS)


@dataclass(frozen=True)
class Population:
    """N synthetic records stored column-wise as bitsets (bit i = record i has the attribute)."""

    n: int
    columns: dict  # attribute -> int bitset

    def value(self, record, attr):
        return bool((self.columns[attr] >> record) & 1)

    def record(self, i):
        return {a: self.value(i, a) for a in ATTRIBUTES}


def generate(n=5000, seed=2026):
    rng = random.Random(seed)
    cols = {a: 0 for a in ATTRIBUTES}
    for i in range(n):
        rec = {c: rng.random() < p for c, p in CONDITIONS.items()}
        for clue, (cond, p_yes, p_no) in CLUES.items():
            rec[clue] = rng.random() < (p_yes if rec[cond] else p_no)
        for h, p in HARMLESS.items():
            rec[h] = rng.random() < p
        for a, v in rec.items():
            if v:
                cols[a] |= 1 << i
    return Population(n=n, columns=cols)
