# SPDX-License-Identifier: Apache-2.0
PYTHON ?= python3
.PHONY: reproduce test verify

# Rerun the main result: writes results/summary.json and prints the table.
reproduce:
	umask 022 && PYTHONPATH=src $(PYTHON) -m htledger.reproduce

# Needs pytest (the only non-stdlib tool; the demo itself is stdlib-only).
test:
	umask 022 && PYTHONPATH=src $(PYTHON) -m pytest -q

# Rerun and fail if the committed results/summary.json changed.
verify: reproduce
	git diff --exit-code -- results/summary.json
