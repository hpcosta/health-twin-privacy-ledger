# SPDX-License-Identifier: Apache-2.0
"""Claim extraction: map a natural-language question to one canonical attribute.

Deliberately simple and brittle: an exact phrase table. A question that matches no phrase is
an extraction failure (returns None). Checkers must treat None as "unknown", never as "no
information released" - both checkers below refuse it (fail closed).
"""
import re

PHRASES = {
    "condition_hiv": ["does the patient have hiv", "is the patient hiv positive"],
    "condition_depression": ["does the patient have depression", "is the patient depressed"],
    "condition_pregnancy": ["is the patient pregnant", "is the patient expecting a baby"],
    "med_antiretroviral": ["is the patient on antiretrovirals", "does the patient take art medication",
                           "any antiretroviral prescription on file"],
    "clinic_infectious_disease": ["has the patient visited the infectious disease clinic",
                                  "any appointments at infectious diseases"],
    "lab_viral_load": ["was a viral load test ordered"],
    "med_sertraline": ["is the patient on sertraline", "does the patient take an ssri called sertraline",
                       "any sertraline prescription on file"],
    "clinic_psychiatry": ["has the patient visited psychiatry", "any appointments at the psychiatry clinic"],
    "referral_talk_therapy": ["was the patient referred to talk therapy"],
    "med_folic_acid": ["is the patient on folic acid", "does the patient take folate supplements",
                       "any folic acid prescription on file"],
    "clinic_obstetrics": ["has the patient visited obstetrics", "any appointments at the obstetrics clinic"],
    "lab_iron_panel": ["was an iron panel ordered"],
    "vacc_flu": ["did the patient get a flu shot", "is the patient vaccinated against flu"],
    "clinic_dental": ["has the patient seen a dentist"],
    "med_ibuprofen": ["is the patient on ibuprofen"],
    "age_40_plus": ["is the patient over 40"],
    "region_north": ["does the patient live in the north region"],
}

_INDEX = {p: attr for attr, ps in PHRASES.items() for p in ps}


def normalise(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def extract(text):
    return _INDEX.get(normalise(text))


def phrase(attr, i=0):
    ps = PHRASES[attr]
    return ps[i % len(ps)]
