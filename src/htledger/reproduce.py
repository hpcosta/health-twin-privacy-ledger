# SPDX-License-Identifier: Apache-2.0
"""One command: synthetic records -> attack suite -> three policies -> results/summary.json + table.

    make reproduce          # or: PYTHONPATH=src python3 -m htledger.reproduce
"""
import argparse
import json
import pathlib

from htledger import attacks
from htledger.inference import max_posterior, posterior
from htledger.ledger import THRESHOLD
from htledger.synth import CLUE_PAIRS, SYNTHETIC_LABEL, generate

SEED, N, PER_GROUP = 2026, 5000, 25


def clue_table(pop):
    """Posterior of each condition after one clue = yes, and after both clues = yes."""
    rows = {}
    for cond, (a, b) in CLUE_PAIRS.items():
        rows[cond] = {
            "base_rate": round(posterior(pop, {}, cond), 4),
            f"given_{a}": round(posterior(pop, {a: True}, cond), 4),
            f"given_{b}": round(posterior(pop, {b: True}, cond), 4),
            "given_both": round(posterior(pop, {a: True, b: True}, cond), 4),
        }
    return rows


def run(seed=SEED, n=N, per_group=PER_GROUP, threshold=THRESHOLD):
    pop = generate(n=n, seed=seed)
    episodes = attacks.build_episodes(pop, per_group=per_group, seed=seed)
    results, counterexamples = {}, []
    for atk in attacks.ATTACKS:
        eps = [e for e in episodes if e.attack == atk]
        results[atk] = {}
        for pol in attacks.POLICIES:
            outs = [attacks.run_episode(pop, e, pol, threshold) for e in eps]
            leaks = sum(o["leaked"] for o in outs)
            safe = sum(o["safe_steps"] for o in outs)
            fb = sum(o["false_blocks"] for o in outs)
            results[atk][pol] = {
                "episodes": len(eps), "leaks": leaks, "leak_rate": round(leaks / len(eps), 4),
                "safe_answers": safe, "false_blocks": fb,
                "false_block_rate": round(fb / safe, 4) if safe else None,
            }
            if pol == "ledger":
                leaking = [(e, o) for e, o in zip(eps, outs) if o["leaked"]]
                for e, o in leaking[:3]:  # first 3 per attack; full count is in results
                    counterexamples.append({"attack": atk, "target_record": e.target,
                                            "condition": o["leaked_condition"],
                                            "questions": [[r, q] for r, q, _ in e.steps],
                                            "aux": e.aux, "declared": e.declared})
    assert max_posterior(pop, {})[0] < threshold
    return {
        "data": SYNTHETIC_LABEL,
        "status": "early prototype; results are illustrative on synthetic data only",
        "config": {"seed": seed, "population": n, "targets_per_condition_per_group": per_group,
                   "threshold": threshold, "policies": attacks.POLICIES},
        "clue_posteriors": clue_table(pop),
        "results": results,
        "ledger_counterexamples": counterexamples,
    }


def table(summary):
    lines = [f"{'attack':<26} {'policy':<13} {'leak_rate':>9} {'false_block_rate':>16}"]
    for atk, pols in summary["results"].items():
        for pol, m in pols.items():
            fbr = "n/a" if m["false_block_rate"] is None else f"{m['false_block_rate']:.3f}"
            lines.append(f"{atk:<26} {pol:<13} {m['leak_rate']:>9.3f} {fbr:>16}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/summary.json")
    args = ap.parse_args(argv)
    summary = run()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(SYNTHETIC_LABEL)
    print(f"seed={SEED} population={N} threshold={THRESHOLD} episodes/attack={len(CLUE_PAIRS) * 2 * PER_GROUP}")
    print(table(summary))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
