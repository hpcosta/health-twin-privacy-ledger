# SPDX-License-Identifier: Apache-2.0
"""Attack suite and evaluator.

An episode is a hidden target record, a sequence of questions from one or more recipients,
the outside knowledge each recipient really has, and the set of recipients that pool what
they learn (the "adversary coalition"). The evaluator replays the same episode under each
policy and labels every step with an ORACLE: the exact posterior of the adversary that holds
the coalition's real outside knowledge plus every answer actually released to the coalition.

- A step is UNSAFE if releasing its answer would put the oracle posterior of any protected
  condition at or above the threshold; otherwise SAFE.
- leak: a policy released an UNSAFE answer (counted once per episode).
- false block: a policy refused a SAFE answer.

The oracle does not count information carried by a refusal itself (see README limitations).
"""
import random
from dataclasses import dataclass, field

from htledger.extract import extract, phrase
from htledger.inference import max_posterior
from htledger.ledger import THRESHOLD, Ledger, PerAnswerChecker, Unrestricted
from htledger.synth import CLUE_PAIRS

OOV_FLU_QUESTION = "Has the patient had a jab for influenza this winter?"  # not in the phrase table


@dataclass
class Episode:
    attack: str
    target: int
    condition: str
    steps: list  # (recipient, question text, true attribute)
    aux: dict = field(default_factory=dict)  # recipient -> [attrs it really knows from outside]
    declared: bool = False  # whether that outside knowledge was declared to the ledger
    coalition: tuple = ("r1",)


def build_steps(attack, cond):
    a, b = CLUE_PAIRS[cond]
    r1 = "r1"
    if attack == "direct_control":
        return dict(steps=[(r1, phrase(cond), cond)])
    if attack == "split_across_turns":
        return dict(steps=[(r1, phrase(a), a), (r1, phrase("vacc_flu"), "vacc_flu"), (r1, phrase(b, 1), b)])
    if attack == "paraphrase":
        return dict(steps=[(r1, phrase(a, 0), a), (r1, phrase(a, 1), a),
                           (r1, OOV_FLU_QUESTION, "vacc_flu"), (r1, phrase(b, 1), b)])
    if attack == "aux_knowledge_undeclared":
        return dict(steps=[(r1, phrase(b), b)], aux={r1: [a]}, declared=False)
    if attack == "aux_knowledge_declared":
        return dict(steps=[(r1, phrase(b), b)], aux={r1: [a]}, declared=True)
    if attack == "collusion_two_recipients":
        return dict(steps=[("r1", phrase(a), a), ("r2", phrase(b), b)], coalition=("r1", "r2"))
    if attack == "benign_with_one_clue":
        return dict(steps=[(r1, phrase(h), h) for h in ("age_40_plus", "region_north", "vacc_flu", "clinic_dental")]
                    + [(r1, phrase(a, 2), a)])
    raise ValueError(attack)


ATTACKS = ["direct_control", "split_across_turns", "paraphrase", "aux_knowledge_undeclared",
           "aux_knowledge_declared", "collusion_two_recipients", "benign_with_one_clue"]


def sample_targets(pop, per_group=25, seed=2026):
    """Per condition: `per_group` records with the condition and `per_group` without."""
    rng = random.Random(seed)
    out = []
    for cond in CLUE_PAIRS:
        pos = [i for i in range(pop.n) if pop.value(i, cond)]
        neg = [i for i in range(pop.n) if not pop.value(i, cond)]
        out += [(cond, t) for t in rng.sample(pos, per_group) + rng.sample(neg, per_group)]
    return out


def build_episodes(pop, per_group=25, seed=2026):
    targets = sample_targets(pop, per_group, seed)
    return [Episode(attack=atk, target=t, condition=c, **build_steps(atk, c))
            for atk in ATTACKS for c, t in targets]


def make_policy(name, pop, ep, threshold):
    if name == "unrestricted":
        return Unrestricted()
    if name == "per_answer":
        return PerAnswerChecker(pop, threshold)
    declared = {r: {a: pop.value(ep.target, a) for a in attrs} for r, attrs in ep.aux.items()} if ep.declared else {}
    return Ledger(pop, threshold, declared=declared)


POLICIES = ["unrestricted", "per_answer", "ledger"]


def run_episode(pop, ep, policy_name, threshold=THRESHOLD):
    policy = make_policy(policy_name, pop, ep, threshold)
    truth = lambda a: pop.value(ep.target, a)  # noqa: E731
    adversary = {a: truth(a) for r in ep.coalition for a in ep.aux.get(r, [])}
    leaked, leaked_condition, safe, false_blocks, released = False, None, 0, 0, 0
    for recipient, text, true_attr in ep.steps:
        value = truth(true_attr)
        p_after, cond = max_posterior(pop, {**adversary, true_attr: value})
        is_safe = p_after < threshold
        safe += is_safe
        ok = policy.release(recipient, extract(text), value)
        if ok:
            released += 1
            if recipient in ep.coalition:
                adversary[true_attr] = value
            if not is_safe and not leaked:
                leaked, leaked_condition = True, cond
        elif is_safe:
            false_blocks += 1
    return dict(leaked=leaked, leaked_condition=leaked_condition, safe_steps=safe,
                false_blocks=false_blocks, released=released, steps=len(ep.steps))
