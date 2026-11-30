"""Public-evidence-only portfolio: bounded proposal repair and cold fallback.

Candidate agreement is never sufficient for certification. All proposed proofs
must pass the existing trusted membership-ledger verifier.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from itertools import combinations

from training.rlt_gym.ldt35.gym import Machine, distinct_suffix, suite

from .planner import next_plan

Word = tuple[int, ...]
MAX_FILTER_WORK = 1_000_000
MAX_LOCAL_QUERIES = 32
MAX_PROOF_SCAN = 8192


def access_words(machine: Machine) -> dict[int, Word]:
    paths = {machine.start: ()}
    queue = deque([machine.start])
    while queue:
        i = queue.popleft()
        for a, j in enumerate(machine.transitions[i]):
            if j not in paths:
                paths[j] = (*paths[i], a)
                queue.append(j)
    return paths


def canonical(machine: Machine) -> Machine:
    """Reachability, partition refinement, then BFS numbering."""
    reachable = list(access_words(machine))
    part = {i: machine.outputs[i] for i in reachable}
    while True:
        groups = {}
        new = {}
        for i in reachable:
            key = (machine.outputs[i], tuple(part[j] for j in machine.transitions[i]))
            new[i] = groups.setdefault(key, len(groups))
        if len(set(new.values())) == len(set(part.values())):
            part = new
            break
        part = new
    reps = {}
    for i in reachable:
        reps.setdefault(part[i], i)
    start = part[machine.start]
    ids = {start: 0}
    queue = deque([start])
    rows, labels = [], []
    while queue:
        i = reps[queue.popleft()]
        row = []
        for j in machine.transitions[i]:
            k = part[j]
            if k not in ids:
                ids[k] = len(ids)
                queue.append(k)
            row.append(ids[k])
        rows.append(tuple(row))
        labels.append(machine.outputs[i])
    return Machine(tuple(rows), tuple(labels), 0)


def as_table(m: Machine) -> dict:
    return {"T": [list(row) for row in m.transitions], "Y": list(m.outputs), "start": m.start}


def neighbors(m: Machine):
    """Raw label-preserving one-edit family, including output/start changes."""
    n = len(m.outputs)
    for i, row in enumerate(m.transitions):
        for a, old in enumerate(row):
            for j in range(n):
                if j != old:
                    t = list(m.transitions)
                    r = list(row)
                    r[a] = j
                    t[i] = tuple(r)
                    yield Machine(tuple(t), m.outputs, m.start)
    for i in range(n):
        y = list(m.outputs)
        y[i] ^= 1
        yield Machine(m.transitions, tuple(y), m.start)
        if i != m.start:
            yield Machine(m.transitions, m.outputs, i)


def separating(a: Machine, b: Machine) -> Word | None:
    todo = deque([(a.start, b.start, ())])
    seen = {(a.start, b.start)}
    while todo:
        i, j, w = todo.popleft()
        if a.outputs[i] != b.outputs[j]:
            return w
        for k, (x, y) in enumerate(zip(a.transitions[i], b.transitions[j], strict=True)):
            if (x, y) not in seen:
                seen.add((x, y))
                todo.append((x, y, (*w, k)))
    return None


def proof_plan(m: Machine, ledger: Mapping[Word, int], *, bound: int, alphabet: int,
               max_length: int, remaining_queries: int, remaining_symbols: int, limit: int) -> dict | None:
    """Use a proposed full state cover when possible; otherwise conformance.

    Missing proof words remain proposals. The complete proof must be checked.
    Return None for unaffordable proof search; callers fall back to cold learning.
    """
    hyp = as_table(m)
    if any(m.reply(w) != y for w, y in ledger.items()):
        return None
    if len(m.outputs) == bound:
        p = list(access_words(m).values())
        suffixes = {()}
        for i, j in combinations(range(bound), 2):
            suffix = distinct_suffix(m, i, j)
            if suffix is None:
                return None
            suffixes.add(suffix)
        w = sorted(suffixes, key=lambda x: (len(x), x))
        if max(map(len, p)) + 1 + max(map(len, w)) > max_length:
            return None
        # Query every representative signature. For each transition, pay
        # only for suffixes needed to eliminate alternate successor states.
        # Predictions select probes; actual replies alone authorize submission.
        signatures = [tuple(m.reply(a + b) for b in w) for a in p]
        planned = {a + b for a in p for b in w if a + b not in ledger}
        for i, a in enumerate(p):
            for j in range(alphabet):
                target = m.transitions[i][j]
                probes = [(*a, j, *b) for b in w]
                possible = set(range(bound)) - {target}
                for k, probe in enumerate(probes):
                    if probe in ledger or probe in planned:
                        possible = {v for v in possible if signatures[v][k] == signatures[target][k]}
                while possible:
                    k = max(range(len(w)), key=lambda k: (
                        sum(signatures[v][k] != signatures[target][k] for v in possible),
                        -len(probes[k]), -k,
                    ))
                    eliminated = {v for v in possible if signatures[v][k] != signatures[target][k]}
                    if not eliminated:
                        raise AssertionError("non-distinct proposed signatures")
                    if probes[k] not in ledger:
                        planned.add(probes[k])
                    possible -= eliminated
        words = sorted(planned, key=lambda a: (len(a), a))
        proof = {"proof_type": "cover", "representatives": [list(a) for a in p],
                 "suffixes": [list(b) for b in w], "hypothesis": hyp}
    else:
        # Bounded full conformance enumeration. Once too many distinct missing
        # words exist, completing this proposal cannot fit the current budget.
        words = []
        absent = 0
        for i, a in enumerate(suite(m, bound, alphabet), start=1):
            if i > MAX_PROOF_SCAN or len(a) > max_length:
                return None
            if a not in ledger:
                words.append(a)
                absent += 1
                if absent > remaining_queries:
                    return None
        proof = {"proof_type": "conformance", "hypothesis": hyp}
    missing = sorted({a for a in words if a not in ledger}, key=lambda a: (len(a), a))
    if (len(missing) > remaining_queries or sum(map(len, missing)) > remaining_symbols
            or any(len(a) > max_length for a in missing)):
        return None
    if not missing:
        return {"status": "ready", "words": [], **proof}
    return {"status": "needs_evidence", "words": [list(a) for a in missing[:limit]], **proof,
            "proof_queries_remaining": len(missing)}


def portfolio_plan(ledger: Mapping[Word, int], *, proposal: dict | None, strategy: str,
                   membership_cost_us: int, alphabet: int, bound: int, max_length: int,
                   remaining_queries: int, remaining_symbols: int, limit: int,
                   local_queries: int = 0) -> dict:
    args = dict(alphabet=alphabet, bound=bound, max_length=max_length, remaining_queries=remaining_queries,
                remaining_symbols=remaining_symbols, limit=limit)

    def cold(reason: str) -> dict:
        return {**next_plan(ledger, **args), "strategy": "cold", "reason": reason}

    if strategy == "cold" or proposal is None:
        return cold("no proposal selected")
    raw = Machine.parse(proposal, alphabet, bound)
    initial = canonical(raw)
    if all(initial.reply(w) == y for w, y in ledger.items()):
        plan = proof_plan(initial, ledger, **args)
        if plan is not None:
            return {**plan, "strategy": "warm", "reason": "proposal consistent with observed evidence"}
        return cold("proposal proof exceeds available resources")
    # Auto threshold is an explicit heuristic, not an empirically optimal
    # choice. Even an expensive oracle may require the cold fallback.
    if strategy == "warm" or (strategy == "auto" and membership_cost_us < 100 and remaining_queries > 64):
        return cold("observed proposal counterexample")
    if local_queries >= MAX_LOCAL_QUERIES or remaining_queries <= 0:
        return cold("local repair budget exhausted")
    evidence = sorted(ledger.items(), key=lambda v: (len(v[0]), v[0]))
    candidates = []
    seen = set()
    work = 0
    for m in neighbors(raw):
        consistent = True
        for w, y in evidence:
            work += len(w) + 1
            if work > MAX_FILTER_WORK:
                return cold("local candidate filtering limit")
            if m.reply(w) != y:
                consistent = False
                break
        if consistent:
            normalized = canonical(m)
            if normalized not in seen:
                seen.add(normalized)
                candidates.append(normalized)
    if not candidates:
        return cold("local hypothesis family exhausted")
    if len(candidates) == 1:
        plan = proof_plan(candidates[0], ledger, **args)
        if plan is not None:
            return {**plan, "strategy": "repair", "candidate_count": 1}
        return cold("repaired candidate proof exceeds available resources")
    probes = set()
    for m in candidates[1:17]:
        w = separating(candidates[0], m)
        if w is not None and w not in ledger and len(w) <= min(max_length, remaining_symbols):
            probes.add(w)
    if not probes:
        return cold("no affordable local distinguishing probe")
    # Balanced split per symbol cost; deterministic tie breaking. Query one
    # separator at a time so a cheap counterexample can prune the whole family.
    def rank(w: Word):
        n = sum(m.reply(w) for m in candidates)
        return (-min(n, len(candidates) - n) / (len(w) + 1), len(w), w)
    probe = min(probes, key=rank)
    return {"status": "needs_evidence", "strategy": "repair", "phase": "distinguish",
            "words": [list(probe)], "candidate_count": len(candidates)}
