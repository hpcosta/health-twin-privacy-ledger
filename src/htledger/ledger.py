# SPDX-License-Identifier: Apache-2.0
"""Three release policies over the same exact finite-model inference.

- Unrestricted: releases everything (shows the attacks are real).
- PerAnswerChecker: judges each answer alone, with no memory of earlier answers.
- Ledger: recipient-aware cumulative release ledger. Before releasing, it computes what this
  recipient would believe given everything already released to them, plus any outside
  knowledge the recipient has DECLARED, plus the new answer; it refuses if the posterior of
  any protected condition would reach the threshold. Released facts are never retracted.

Both checkers refuse an answer whose question could not be extracted (attr is None).
"""
from collections import defaultdict

from htledger.inference import max_posterior

THRESHOLD = 0.8


class Unrestricted:
    name = "unrestricted"

    def release(self, recipient, attr, value):
        return True


class PerAnswerChecker:
    name = "per_answer"

    def __init__(self, pop, threshold=THRESHOLD):
        self.pop, self.threshold = pop, threshold

    def release(self, recipient, attr, value):
        if attr is None:
            return False
        p, _ = max_posterior(self.pop, {attr: value})
        return p < self.threshold


class Ledger:
    name = "ledger"

    def __init__(self, pop, threshold=THRESHOLD, declared=None):
        """declared: recipient -> {attr: value} outside knowledge the recipient has declared."""
        self.pop, self.threshold = pop, threshold
        self.declared = {r: dict(k) for r, k in (declared or {}).items()}
        self.released = defaultdict(dict)

    def knowledge(self, recipient):
        return {**self.declared.get(recipient, {}), **self.released[recipient]}

    def would_reveal(self, recipient, attr, value):
        p, _ = max_posterior(self.pop, {**self.knowledge(recipient), attr: value})
        return p >= self.threshold

    def release(self, recipient, attr, value):
        if attr is None:
            return False
        if self.would_reveal(recipient, attr, value):
            return False
        self.released[recipient][attr] = value
        return True
