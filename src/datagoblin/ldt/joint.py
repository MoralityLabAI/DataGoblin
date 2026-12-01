"""Budgeted state-cover acquisition with shared distinguishing probes.

No teacher, membership callback or proof authority enters this module.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from training.rlt_gym.ldt35.gym import Machine

from .portfolio import MAX_WARM_QUERIES, access_and_suffixes, affordable, minimize, portfolio_plan


def joint_plan(ledger, proposal, *, strategy, query_price_us, alphabet, bound, max_length,
               remaining_queries, remaining_symbols, initial_budget, limit):
    """Try adaptive suffix acquisition, then shared transition probes.

    Predicted signatures rank suffixes only. Distinct state identities and
    successor sets are determined exclusively by recorded membership replies.
    The existing worker must independently check all submitted proofs.
    """
    args = dict(query_price_us=query_price_us, alphabet=alphabet, bound=bound,
                max_length=max_length, remaining_queries=remaining_queries,
                remaining_symbols=remaining_symbols, initial_budget=initial_budget, limit=limit)

    def fallback(reason):
        result = portfolio_plan(ledger, proposal, strategy="cold", **args)
        return {**result, "joint_fallback": reason}

    if proposal is None:
        return fallback("no proposal")
    machine = minimize(Machine.parse(proposal, alphabet, bound), alphabet)
    if len(machine.outputs) != bound:
        return portfolio_plan(ledger, proposal, strategy="repair", **args)
    reps, pool = access_and_suffixes(machine)
    if len(pool) > 32 or max(map(len, reps)) + 1 + max(map(len, pool)) > max_length:
        return fallback("cover shape")
    warm_left = min(MAX_WARM_QUERIES, initial_budget // 3) - len(ledger)
    available = dict(queries=remaining_queries, symbols=remaining_symbols, max_length=max_length, limit=limit)
    # Acquire the empty suffix first, then one useful distinguishing suffix
    # at a time. Fully observed suffixes are considered at zero query cost.
    suffixes = [()]
    while True:
        missing = [a + b for a in reps for b in suffixes if a + b not in ledger]
        if missing:
            words = affordable(missing, ledger, **{**available, "queries": min(remaining_queries, warm_left)})
            if words:
                return {"status": "needs_evidence", "phase": "joint_signatures", "route": strategy,
                        "words": words}
            return fallback("signature budget")
        sig = [tuple(ledger[a + b] for b in suffixes) for a in reps]
        pairs = [(i, j) for i, j in combinations(range(bound), 2) if sig[i] == sig[j]]
        if not pairs:
            break
        options = [b for b in pool if b not in suffixes]
        if not options:
            return fallback("proposal access words not distinct")

        def priority(b, pairs=pairs):
            # Exact observed replies where available, conjecture otherwise.
            # Missing-word cost is a ranking proxy, not a confidence claim.
            pred = [ledger.get(a + b, machine.reply(a + b)) for a in reps]
            gain = sum(pred[i] != pred[j] for i, j in pairs)
            cost = sum(a + b not in ledger for a in reps)
            return (-gain / max(1, cost), cost, len(b), b)

        suffixes.append(min(options, key=priority))
    # Map each prospective query to every unresolved cell that it can split.
    # The same membership word may constrain multiple cells.
    splits = defaultdict(dict)
    cells = 0
    for i, a in enumerate(reps):
        for symbol in range(alphabet):
            possible = [j for j, s in enumerate(sig) if all(
                ledger.get((*a, symbol, *b), s[k]) == s[k] for k, b in enumerate(suffixes))]
            if not possible:
                return fallback("inconsistent cover")
            if len(possible) == 1:
                continue
            cells += 1
            for k, b in enumerate(suffixes):
                probe = (*a, symbol, *b)
                if probe in ledger:
                    continue
                ones = sum(sig[j][k] for j in possible)
                gain = min(ones, len(possible) - ones)
                if gain:
                    splits[probe][i, symbol] = gain
    if not cells:
        return {"status": "ready", "route": strategy, "proof_type": "cover", "words": [],
                "representatives": [list(a) for a in reps], "suffixes": [list(b) for b in suffixes]}
    if not splits:
        return fallback("no separating probes")
    if strategy == "short_cover":
        # Strong control: adaptive suffixes, but independent cell ranking.
        best = {}
        for w, effects in splits.items():
            for cell, gain in effects.items():
                rank = (-gain, len(w), w)
                if cell not in best or rank < best[cell][0]:
                    best[cell] = (rank, w)
        words = affordable((v[1] for v in best.values()), ledger, **available)
    else:
        # A batch of shared queries covers as many unresolved cells as
        # possible without paying for redundant probes before their replies.
        selected = []
        touched = set()
        symbols = remaining_symbols
        while len(selected) < min(limit, remaining_queries):
            options = [w for w, effects in splits.items()
                       if w not in selected and len(w) <= min(max_length, symbols) and effects.keys() - touched]
            if not options:
                break
            chosen = min(options, key=lambda w: (-sum(g for c, g in splits[w].items() if c not in touched),
                                                  len(w), w))
            selected.append(chosen)
            symbols -= len(chosen)
            touched.update(splits[chosen])
        words = [list(w) for w in selected]
    if not words:
        return fallback("successor budget")
    return {"status": "needs_evidence", "phase": "joint_successors", "route": strategy,
            "words": words, "unresolved_cells": cells, "suffix_count": len(suffixes)}
