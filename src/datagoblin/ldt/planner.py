"""Bounded observation-table query planning over public evidence only.

This is a proposer: it never reads the teacher, queries membership, or issues
certificates. The worker checks any returned proof through its existing gates.
"""
from __future__ import annotations

from collections.abc import Mapping

from training.rlt_gym.ldt35.gym import Machine, suite

Word = tuple[int, ...]
MAX_ROWS = 512
MAX_COLUMNS = 32
MAX_REFINEMENTS = 512


def next_plan(
    ledger: Mapping[Word, int], *, alphabet: int, bound: int, max_length: int,
    remaining_queries: int, remaining_symbols: int, limit: int,
) -> dict:
    """Reconstruct a closed consistent table, using only recorded observations.

    A table-derived conjecture is a proposal, even if it is consistent with
    the entire ledger. A full cover or bounded conformance proof must still
    be submitted independently. All scans and table growth have hard bounds.
    """
    access: list[Word] = [()]
    suffixes: list[Word] = [()]

    def missing_plan(words, phase: str) -> dict | None:
        absent = sorted({w for w in words if w not in ledger}, key=lambda w: (len(w), w))
        if not absent:
            return None
        selected = []
        cost = 0
        for w in absent:
            if len(selected) >= min(limit, remaining_queries):
                break
            if len(w) <= max_length and cost + len(w) <= remaining_symbols:
                selected.append(list(w))
                cost += len(w)
        if selected:
            return {"status": "needs_evidence", "phase": phase, "words": selected}
        reason = "word_limit" if all(len(w) > max_length for w in absent) else "budget_exhausted"
        return {"status": reason, "phase": phase, "words": []}

    def signature(a: Word) -> tuple[int, ...]:
        return tuple(ledger[a + b] for b in suffixes)

    def extend(counterexample: Word) -> bool:
        new = [counterexample[:i] for i in range(len(counterexample) + 1)]
        added = False
        for prefix in new:
            if prefix not in access:
                access.append(prefix)
                added = True
        return added

    for _ in range(MAX_REFINEMENTS):
        if len(access) > MAX_ROWS or len(suffixes) > MAX_COLUMNS:
            return {"status": "planner_limit", "words": []}
        # S is prefix-closed. E is suffix-closed. Fill S and S*A.
        frontier = list(dict.fromkeys((*a, j) for a in access for j in range(alphabet)))
        pending = missing_plan((a + b for a in [*access, *frontier] for b in suffixes), "table")
        if pending is not None:
            return pending
        rows = {a: signature(a) for a in [*access, *frontier]}
        reps: dict[tuple[int, ...], Word] = {}
        for a in access:
            reps.setdefault(rows[a], a)
        if len(reps) > bound:
            return {"status": "contract_conflict", "words": []}
        # Close the table by choosing one new reachable row.
        novel = next((a for a in frontier if rows[a] not in reps), None)
        if novel is not None:
            access.append(novel)
            continue
        # Consistency: identical rows must have identical successor rows.
        # Compare against the representative, avoiding quadratic all-pairs scans.
        distinguishing = None
        for a in access:
            r = reps[rows[a]]
            for j in range(alphabet):
                sa, sr = rows[(*a, j)], rows[(*r, j)]
                if sa != sr:
                    k = next(i for i, (x, y) in enumerate(zip(sa, sr, strict=True)) if x != y)
                    distinguishing = (j, *suffixes[k])
                    break
            if distinguishing is not None:
                break
        if distinguishing is not None:
            if distinguishing in suffixes:
                return {"status": "contract_conflict", "words": []}
            suffixes.append(distinguishing)
            continue
        # Construct the reachable minimal observation-table hypothesis.
        states = list(reps.values())
        ids = {row: i for i, row in enumerate(reps)}
        hyp = {"T": [[ids[rows[(*a, j)]] for j in range(alphabet)] for a in states],
               "Y": [rows[a][0] for a in states], "start": ids[rows[()]]}
        machine = Machine.parse(hyp, alphabet, bound)
        counterexample = next((w for w in sorted(ledger, key=lambda w: (len(w), w))
                               if machine.reply(w) != ledger[w]), None)
        if counterexample is not None:
            if not extend(counterexample):
                return {"status": "contract_conflict", "words": []}
            continue
        if len(states) == bound:
            if max(map(len, states)) + 1 + max(map(len, suffixes)) > max_length:
                return {"status": "word_limit", "words": []}
            return {"status": "ready", "proof_type": "cover", "hypothesis": hyp,
                    "representatives": [list(a) for a in states], "suffixes": [list(b) for b in suffixes],
                    "words": []}
        # Smaller hypotheses need bounded-state conformance, including the
        # constant-output shortcut. Stop after a bounded prefix of its suite.
        absent = []
        for i, w in enumerate(suite(machine, bound, alphabet), start=1):
            if w not in ledger:
                absent.append(w)
                if len(absent) >= limit:
                    break
            if i > len(ledger) + limit:
                return {"status": "planner_limit", "words": []}
        pending = missing_plan(absent, "conformance")
        if pending is not None:
            return {**pending, "hypothesis": hyp}
        return {"status": "ready", "proof_type": "conformance", "hypothesis": hyp, "words": []}
    return {"status": "planner_limit", "words": []}
