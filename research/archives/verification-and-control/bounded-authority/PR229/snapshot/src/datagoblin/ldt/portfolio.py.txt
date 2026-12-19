"""Public-evidence proposal verification, state-cover repair and cold fallback.

No oracle or private task table enters this module. Returned plans are claims
until checked by the environment-owned verifier.
"""
from __future__ import annotations

from collections import deque
from itertools import combinations

from training.rlt_gym.ldt35.gym import Machine, distinct_suffix, suite

from .planner import next_plan

MAX_SCAN = 8192
MAX_WARM_QUERIES = 64


def minimize(machine: Machine, alphabet: int) -> Machine:
    """Reachability, partition refinement, then BFS quotient numbering."""
    order = [machine.start]
    seen = {machine.start}
    for i in order:
        for j in machine.transitions[i]:
            if j not in seen:
                seen.add(j)
                order.append(j)
    parts = {i: machine.outputs[i] for i in order}
    while True:
        ids = {}
        new = {}
        for i in order:
            key = (machine.outputs[i], tuple(parts[j] for j in machine.transitions[i]))
            new[i] = ids.setdefault(key, len(ids))
        if new == parts:
            break
        parts = new
    reps = {}
    for i in order:
        reps.setdefault(parts[i], i)
    groups = [parts[machine.start]]
    for g in groups:
        for j in machine.transitions[reps[g]]:
            if parts[j] not in groups:
                groups.append(parts[j])
    numbered = {g: i for i, g in enumerate(groups)}
    return Machine.parse({
        "T": [[numbered[parts[j]] for j in machine.transitions[reps[g]]] for g in groups],
        "Y": [machine.outputs[reps[g]] for g in groups], "start": 0,
    }, alphabet, len(order))


def public_table(m: Machine) -> dict:
    return {"T": [list(row) for row in m.transitions], "Y": list(m.outputs), "start": m.start}


def access_and_suffixes(m: Machine):
    access = {m.start: ()}
    queue = deque([m.start])
    while queue:
        i = queue.popleft()
        for a, j in enumerate(m.transitions[i]):
            if j not in access:
                access[j] = (*access[i], a)
                queue.append(j)
    suffixes = {()}
    for i, j in combinations(access, 2):
        w = distinct_suffix(m, i, j)
        if w is None:
            raise ValueError("proposal not minimal")
        suffixes.add(w)
    return list(access.values()), sorted(suffixes, key=lambda w: (len(w), w))


def affordable(words, ledger, *, queries, symbols, max_length, limit):
    out = []
    for w in dict.fromkeys(words):
        if w in ledger or len(w) > max_length or len(w) > symbols:
            continue
        if len(out) >= min(queries, limit):
            break
        out.append(list(w))
        symbols -= len(w)
    return out


def portfolio_plan(ledger, proposal, *, strategy, query_price_us, alphabet, bound, max_length,
                   remaining_queries, remaining_symbols, initial_budget, limit):
    """A bounded heuristic; all nontrivial recommendations require proof submission."""
    chosen = strategy
    if chosen == "auto":
        chosen = "repair" if query_price_us >= 10 else "proposal"
    available = dict(queries=remaining_queries, symbols=remaining_symbols, max_length=max_length, limit=limit)
    warm_left = min(MAX_WARM_QUERIES, initial_budget // 3) - len(ledger)

    def cold(reason):
        out = next_plan(ledger, alphabet=alphabet, bound=bound, max_length=max_length,
                        remaining_queries=remaining_queries, remaining_symbols=remaining_symbols, limit=limit)
        return {**out, "route": "cold", "requested_strategy": strategy, "fallback_reason": reason}

    if chosen == "cold" or proposal is None:
        return cold("no_warm_start" if proposal is None else "cold_requested")
    m = minimize(Machine.parse(proposal, alphabet, bound), alphabet)
    hyp = public_table(m)
    if chosen == "repair" and len(m.outputs) == bound:
        reps, suffixes = access_and_suffixes(m)
        if len(suffixes) > 32 or max(map(len, reps)) + 1 + max(map(len, suffixes)) > max_length:
            return cold("cover_shape_limit")
        signatures = [a + b for a in reps for b in suffixes]
        missing = [w for w in signatures if w not in ledger]
        if missing:
            words = affordable(missing, ledger, **{**available, "queries": min(remaining_queries, warm_left)})
            if words:
                return {"status": "needs_evidence", "phase": "proposal_cover", "route": "repair", "words": words}
            return cold("warm_budget_or_word_limit")
        sig = [tuple(ledger[a + b] for b in suffixes) for a in reps]
        if len(set(sig)) != bound:
            return cold("proposal_access_words_not_distinct")
        # Once the bound is exhausted, these are true state identities. Select
        # one discriminating suffix per unresolved transition, without using
        # the proposal's transitions as evidence. Continue beyond warm cap.
        probes = []
        for a in reps:
            for symbol in range(alphabet):
                possible = [i for i, s in enumerate(sig) if all(
                    ledger.get((*a, symbol, *b), s[k]) == s[k] for k, b in enumerate(suffixes))]
                if not possible:
                    return cold("inconsistent_cover")
                if len(possible) > 1:
                    choices = [(min(sum(sig[i][k] for i in possible), sum(1 - sig[i][k] for i in possible)),
                                -len(b), k) for k, b in enumerate(suffixes) if (*a, symbol, *b) not in ledger]
                    if not choices:
                        return cold("inconsistent_cover")
                    k = max(choices)[2]
                    probes.append((*a, symbol, *suffixes[k]))
        if not probes:
            return {"status": "ready", "route": "repair", "proof_type": "cover",
                    "representatives": [list(a) for a in reps], "suffixes": [list(b) for b in suffixes],
                    "words": []}
        words = affordable(probes, ledger, **available)
        if words:
            return {"status": "needs_evidence", "route": "repair", "phase": "repair_successors", "words": words}
        return cold("successor_budget")
    # A smaller or loose-bound hypothesis requires a conformance suite. Look
    # for any observed counterexample before paying for more candidate queries.
    if any(m.reply(w) != y for w, y in ledger.items()):
        return cold("observed_counterexample")
    missing = []
    for i, w in enumerate(suite(m, bound, alphabet), start=1):
        if i > MAX_SCAN:
            return cold("conformance_scan_limit")
        if w not in ledger:
            missing.append(w)
            if len(missing) > min(remaining_queries, warm_left):
                return cold("warm_budget")
    if not missing:
        return {"status": "ready", "route": "proposal", "proof_type": "conformance", "hypothesis": hyp,
                "words": []}
    # A full suite must fit before investing in a warm verification path.
    if sum(map(len, missing)) > remaining_symbols or any(len(w) > max_length for w in missing):
        return cold("conformance_budget")
    words = affordable(missing, ledger, **available)
    return {"status": "needs_evidence", "route": "proposal", "phase": "conformance", "words": words}
