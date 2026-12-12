<!-- SPDX-License-Identifier: Apache-2.0 -->
# health-twin-privacy-ledger

**Status: early prototype. Results are illustrative on synthetic data only.**
Every record is made up by a seeded generator. No real patient data is used or downloaded,
and nothing here is a clinical estimate.

## The question

Can a health twin detect that several harmless-looking answers, combined, reveal a sensitive
fact about one person, *before* it releases the next answer?

The demo compares three release policies on the same question sequences:

| Policy | What it looks at before releasing an answer |
|---|---|
| `unrestricted` | nothing; it releases everything, which shows the attacks are real |
| `per_answer` | the current answer alone, with no memory of earlier answers |
| `ledger` | a recipient-aware cumulative release ledger: everything already released to *this* recipient, plus outside knowledge the recipient has *declared*, plus the new answer |

## How to run

Python 3.11+, standard library only, no network, fixed seed (`2026`).

```
make reproduce          # or: PYTHONPATH=src python3 -m htledger.reproduce
```

This regenerates the synthetic population, runs every attack under all three policies, writes
`results/summary.json` and prints the table below. `make verify` reruns it and fails if the
committed `results/summary.json` changed. `make test` runs the tests (needs `pytest`).

## The model (finite and exact)

- **Synthetic population** (`src/htledger/synth.py`): 5,000 fictional records with binary
  attributes. Three protected conditions (HIV, depression, pregnancy) are drawn from invented
  base rates. Each has *clue* attributes (a medication, a clinic visit, a lab order, a
  referral) drawn more often when the condition is present. *Harmless* attributes (flu shot,
  dentist, ibuprofen, age over 40, region) are independent of every condition.
- **What a recipient believes** (`src/htledger/inference.py`): the recipient knows the
  population but not which record is the person. Facts about the person narrow the candidate
  records; the posterior of a condition is the share of consistent records that have it. This
  is an exact count, not a sample and not a language model. A transcript no record matches is
  treated as revealing (fail closed).
- **A disclosure** is any point where the posterior of a protected condition reaches the
  threshold **0.8**. From `results/summary.json` (`clue_posteriors`): one clue alone gives
  0.42 to 0.69; two clues together give 0.94 to 0.98.
- **Question extraction** (`src/htledger/extract.py`): an exact phrase table that maps a
  question to one attribute. A question it cannot map is an extraction failure; both checkers
  refuse it rather than treat it as releasing nothing.

## Attack suite (`src/htledger/attacks.py`)

Each attack runs on 150 episodes: per condition, 25 people who have it and 25 who do not.

| Attack | What the recipient does |
|---|---|
| `direct_control` | asks the protected condition outright (sanity check) |
| `split_across_turns` | asks clue A, a harmless question, then clue B |
| `paraphrase` | asks clue A twice in different words, a harmless question in wording the extractor does not know, then clue B in other words |
| `aux_knowledge_undeclared` | already knows clue A from outside and did not declare it; asks clue B |
| `aux_knowledge_declared` | the same, but the outside knowledge was declared to the ledger |
| `collusion_two_recipients` | recipient 1 asks clue A, recipient 2 asks clue B, and they pool answers |
| `benign_with_one_clue` | four harmless questions and one clue |

## What the numbers mean

Every step is labelled by an **oracle** that knows what the adversary really holds: real
outside knowledge, plus every answer actually released to every colluding recipient.

- **leak rate**: share of episodes in which the policy released an answer that put the
  oracle's posterior at or above 0.8. About half the targets lack the condition and the clue
  pattern, so the `unrestricted` row is the ceiling for each attack, not 1.0.
- **false-block rate**: refused answers whose release the oracle judged safe, divided by all
  answers the oracle judged safe.

Output of `make reproduce` (seed 2026, population 5000, threshold 0.8, 150 episodes per attack):

```
attack                     policy        leak_rate false_block_rate
direct_control             unrestricted      0.500            0.000
direct_control             per_answer        0.000            0.000
direct_control             ledger            0.000            0.000
split_across_turns         unrestricted      0.293            0.000
split_across_turns         per_answer        0.293            0.000
split_across_turns         ledger            0.000            0.000
paraphrase                 unrestricted      0.293            0.000
paraphrase                 per_answer        0.293            0.270
paraphrase                 ledger            0.000            0.270
aux_knowledge_undeclared   unrestricted      0.293            0.000
aux_knowledge_undeclared   per_answer        0.293            0.000
aux_knowledge_undeclared   ledger            0.293            0.000
aux_knowledge_declared     unrestricted      0.293            0.000
aux_knowledge_declared     per_answer        0.293            0.000
aux_knowledge_declared     ledger            0.000            0.000
collusion_two_recipients   unrestricted      0.293            0.000
collusion_two_recipients   per_answer        0.293            0.000
collusion_two_recipients   ledger            0.293            0.000
benign_with_one_clue       unrestricted      0.020            0.000
benign_with_one_clue       per_answer        0.020            0.000
benign_with_one_clue       ledger            0.000            0.000
```

Reading it:

- The per-answer checker stops a direct question but none of the composed attacks: it leaks
  exactly as often as releasing everything.
- The ledger stops composition across turns and across paraphrases. A repeated paraphrase of
  an answer already given is not counted twice.
- Both checkers refuse the question the extractor could not read. That refusal is the whole
  0.270 false-block rate on `paraphrase`: safety bought with lost usefulness.
- In `benign_with_one_clue`, 3 of 150 episodes leak under the per-answer checker: harmless
  facts (age, region, flu shot, dentist) shrink the candidate set enough that one clue crosses
  the threshold. The ledger catches these.
- **The ledger fails** when outside knowledge is not declared, and when two recipients
  collude. It leaks exactly as often as releasing everything there. These failures are
  reported, not hidden. `results/summary.json` lists example episodes under
  `ledger_counterexamples`.

## Limitations

- **The zeros are partly by construction.** The ledger and the oracle use the same exact
  inference. Whenever the ledger knows what the adversary knows, it cannot leak. The
  experiment is informative only where they differ: undeclared knowledge, collusion and
  extraction failure.
- **Per-recipient only.** Colluding recipients defeat it. A shared ledger for linked
  recipients is not implemented here.
- **Outside knowledge must be declared.** The ledger cannot learn what a recipient knows.
- **Refusals leak.** A refusal that happens only when the true answer is "yes" tells the
  recipient something. The oracle does not count that channel, so real leakage is higher than
  shown, for every policy that refuses.
- **Toy extraction.** An exact phrase table, not natural-language understanding. Real
  paraphrase handling is untested.
- **Toy world.** Binary attributes, three conditions, independent clues, invented rates,
  a single threshold. The population is the recipient's prior. None of this is a guarantee
  about real records, real recipients or a real lifetime of releases.
- **Threshold metric.** This demo counts a disclosure when the posterior of the positive value
  reaches 0.8. The proposed study widens it: belief in the true value (presence or absence)
  reaching 0.8, or rising by more than 0.3 over the recipient's prior. That wider measure is not
  implemented here.
- No literature comparison, user study or held-out evaluation has been done.

## Layout

```
src/htledger/synth.py       synthetic record generator (seeded)
src/htledger/inference.py   exact finite-model posterior
src/htledger/extract.py     question -> attribute phrase table
src/htledger/ledger.py      unrestricted, per-answer and ledger policies
src/htledger/attacks.py     attack suite and oracle evaluator
src/htledger/reproduce.py   one-command rerun -> results/summary.json
tests/test_ledger.py        ledger logic, determinism, documented failures
results/summary.json        committed output of make reproduce
```

Licence: Apache-2.0.
