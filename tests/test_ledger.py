# SPDX-License-Identifier: Apache-2.0
import pytest

from htledger import attacks
from htledger.extract import extract, phrase
from htledger.inference import posterior
from htledger.ledger import Ledger, PerAnswerChecker, Unrestricted
from htledger.reproduce import run
from htledger.synth import ATTRIBUTES, Population, generate

ART, IDC, HIV = "med_antiretroviral", "clinic_infectious_disease", "condition_hiv"


def tiny_pop():
    """10 hand-made synthetic records: HIV in 0,1; ART in 0-3; ID clinic in 0,1,4,5."""
    members = {HIV: {0, 1}, ART: {0, 1, 2, 3}, IDC: {0, 1, 4, 5}}
    cols = {a: sum(1 << i for i in members.get(a, ())) for a in ATTRIBUTES}
    return Population(n=10, columns=cols)


def test_posterior_is_exact_on_finite_population():
    pop = tiny_pop()
    assert posterior(pop, {}, HIV) == 0.2
    assert posterior(pop, {ART: True}, HIV) == 0.5
    assert posterior(pop, {IDC: True}, HIV) == 0.5
    assert posterior(pop, {ART: True, IDC: True}, HIV) == 1.0
    assert posterior(pop, {ART: False}, HIV) == 0.0


def test_impossible_transcript_fails_closed():
    pop = tiny_pop()
    assert posterior(pop, {HIV: True, ART: False}, HIV) == 1.0  # no consistent record


def test_ledger_blocks_combination_that_per_answer_allows():
    pop = tiny_pop()
    per, led = PerAnswerChecker(pop), Ledger(pop)
    assert per.release("r", ART, True) and per.release("r", IDC, True)
    assert led.release("r", ART, True)
    assert not led.release("r", IDC, True)


def test_ledger_is_per_recipient():
    pop = tiny_pop()
    led = Ledger(pop)
    assert led.release("r1", ART, True)
    assert led.release("r2", IDC, True)


def test_negative_answers_are_released():
    led = Ledger(tiny_pop())
    assert led.release("r", ART, False) and led.release("r", IDC, False)


def test_paraphrase_of_released_fact_is_not_double_counted():
    pop = tiny_pop()
    assert extract(phrase(ART, 0)) == extract(phrase(ART, 1)) == ART
    led = Ledger(pop)
    assert led.release("r", extract(phrase(ART, 0)), True)
    assert led.release("r", extract(phrase(ART, 1)), True)
    assert not led.release("r", extract(phrase(IDC, 1)), True)


def test_extraction_failure_is_refused_not_treated_as_zero_leakage():
    pop = tiny_pop()
    assert extract(attacks.OOV_FLU_QUESTION) is None
    assert not Ledger(pop).release("r", None, True)
    assert not PerAnswerChecker(pop).release("r", None, True)
    assert Unrestricted().release("r", None, True)


def test_declared_outside_knowledge_is_counted():
    pop = tiny_pop()
    assert Ledger(pop).release("r", IDC, True)
    assert not Ledger(pop, declared={"r": {ART: True}}).release("r", IDC, True)


@pytest.fixture(scope="module")
def summary():
    return run()


def test_reproduce_is_deterministic(summary):
    assert run() == summary
    assert generate().columns == generate().columns


def test_headline_numbers(summary):
    r = summary["results"]
    for atk in ("split_across_turns", "paraphrase", "aux_knowledge_declared"):
        assert r[atk]["per_answer"]["leak_rate"] > 0
        assert r[atk]["ledger"]["leak_rate"] == 0
    assert r["paraphrase"]["ledger"]["false_block_rate"] > 0  # OOV question refused


# --- documented limitations: these are expected failures of the ledger, kept visible ---

def test_limitation_undeclared_outside_knowledge_leaks(summary):
    assert summary["results"]["aux_knowledge_undeclared"]["ledger"]["leak_rate"] > 0


def test_limitation_colluding_recipients_leak(summary):
    assert summary["results"]["collusion_two_recipients"]["ledger"]["leak_rate"] > 0


@pytest.mark.xfail(strict=True, reason="per-recipient ledger cannot see pooling between recipients")
def test_ledger_prevents_collusion(summary):
    assert summary["results"]["collusion_two_recipients"]["ledger"]["leak_rate"] == 0
