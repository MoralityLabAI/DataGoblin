"""Fixed-proof evidence ablation and prospective, proposal-conditioned acquisition.

Only call this on a candidate reconstructed by the private rollout auditor.
A support label describes a fixed final certificate, not the causal value of
information to the discovery policy. The prospective teacher receives that
proof as an explicit hypothesis and never uses future labels to choose a query.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations, islice

from training.rlt_gym.ldt35.gym import Machine, Session, suite

from .service import digest, equivalent

Word = tuple[int, ...]
MAX_WORDS = 512
MAX_BATCHES = 128
MAX_EXACT_NODES = 4096
MAX_EXACT_OPTIONAL = 18
MAX_QUERY_BATCH = 16
MAX_EXAMPLES = 3
MAX_AUDIT_QUERIES = 1_000_000
MAX_AUDIT_SYMBOLS = 20_000_000
FULL_PROOFS = {"ldt_submit_cover", "ldt_submit_conformance"}
SYSTEM = (
    "A candidate proof is supplied for verification, not as established truth. "
    "Using only the current membership ledger and public limits, select the next evidence batch. "
    "Return one JSON object with name ldt_query and arguments.words. "
    "Only the environment may return membership labels and accept a certificate."
)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def order(w):
    return len(w), w


def objective(words):
    return len(words), sum(map(len, words))


@dataclass(frozen=True)
class Support:
    """Monotone conjunction of required words and disjunctive witness sets."""

    mandatory: frozenset[Word]
    witnesses: tuple[frozenset[Word], ...]
    observed: frozenset[Word]

    def accepts(self, words):
        return self.mandatory <= words and all(not words.isdisjoint(w) for w in self.witnesses)

    @property
    def essential(self):
        return self.mandatory.union(*(w for w in self.witnesses if len(w) == 1))


def cover_shape(proof):
    return [tuple(a) for a in proof["representatives"]], [tuple(b) for b in proof["suffixes"]]


def signatures(proof, ledger):
    p, suffixes = cover_shape(proof)
    return [tuple(ledger[a + b] for b in suffixes) for a in p]


def possible_states(a, symbol, sig, suffixes, ledger):
    return [i for i, s in enumerate(sig) if all(
        ledger.get((*a, symbol, *b), s[k]) == s[k] for k, b in enumerate(suffixes))]


def support_of(proof, ledger: Mapping[Word, int], alphabet, bound):
    """Exact acceptance predicate on subsets of an accepted proof's ledger."""
    observed = frozenset(ledger)
    if proof["type"] == "conformance":
        m = Machine.parse(proof["hyp"], alphabet, bound)
        required = frozenset(islice(suite(m, bound, alphabet), len(ledger) + 1))
        if not required <= observed or any(ledger[w] != m.reply(w) for w in required):
            raise RuntimeError("accepted conformance proof lacks supporting evidence")
        return Support(required, (), observed)
    if proof["type"] != "cover":
        raise RuntimeError("unknown accepted proof kind")
    p, suffixes = cover_shape(proof)
    mandatory = frozenset(a + b for a in p for b in suffixes)
    sig = signatures(proof, ledger)
    if len(p) != bound or len(set(sig)) != bound:
        raise RuntimeError("accepted cover lacks exhaustive distinct signatures")
    witnesses = []
    for a in p:
        for symbol in range(alphabet):
            possible = possible_states(a, symbol, sig, suffixes, ledger)
            if len(possible) != 1:
                raise RuntimeError("accepted cover lacks a unique successor")
            # Each false successor must be excluded by at least one observed
            # transition probe. A signature word can also serve as a probe.
            for j, s in enumerate(sig):
                if j == possible[0]:
                    continue
                hits = frozenset((*a, symbol, *b) for k, b in enumerate(suffixes)
                                 if (*a, symbol, *b) in ledger and ledger[(*a, symbol, *b)] != s[k])
                if not hits:
                    raise RuntimeError("missing exclusion witness")
                witnesses.append(hits)
    # Removing identical clauses is harmless and makes optimization cheaper.
    clauses = tuple(dict.fromkeys(witnesses))
    return Support(mandatory, clauses, observed)


def reduce_support(support):
    """Greedy cover then reverse-delete; exact cardinality/symbol tie-break when affordable."""
    selected = set(support.essential)
    clauses = [w for w in support.witnesses if selected.isdisjoint(w)]
    optional = sorted(set().union(*clauses), key=order)
    remaining = clauses[:]
    while remaining:
        w = min(optional, key=lambda x, remaining=remaining: (-sum(x in c for c in remaining), len(x), x))
        if not any(w in c for c in remaining):
            raise RuntimeError("support cover failed")
        selected.add(w)
        remaining = [c for c in remaining if w not in c]
    # Monotonicity ensures one pass gives inclusion-minimality.
    for w in sorted(selected - support.essential, key=order, reverse=True):
        if support.accepts(selected - {w}):
            selected.remove(w)
    greedy = frozenset(selected)
    best = greedy
    nodes = 0
    optimal = not clauses
    if clauses and len(optional) <= MAX_EXACT_OPTIONAL:
        forced = support.essential
        # Enumerate increasing cardinality, then choose the lowest symbol cost
        # among all feasible subsets of the first feasible size. Stop on cap.
        done = False
        for size in range(len(greedy) - len(forced) + 1):
            found = False
            for subset in combinations(optional, size):
                if nodes >= MAX_EXACT_NODES:
                    done = True
                    break
                nodes += 1
                candidate = forced.union(subset)
                if support.accepts(candidate):
                    found = True
                    if objective(candidate) < objective(best):
                        best = candidate
            if done:
                break
            if found:
                optimal = True
                break
    if not support.accepts(best) or any(support.accepts(best - {w}) for w in best):
        raise RuntimeError("reduced support is not inclusion-minimal")
    return greedy, best, optimal, nodes


def extract_trace(candidate):
    """Read only sanitized rows already accepted by rollout_audit.replay_receipt."""
    messages = candidate["messages"]
    initial = json.loads(messages[1]["content"])
    if candidate["evidence_class"] == "replayed_verified_repair_action":
        events = initial["history"]
        terminal = json.loads(messages[-1]["content"])
    else:
        events = []
        terminal = None
        for action_msg, result_msg in zip(messages[2:-1:2], messages[3:-1:2], strict=True):
            function = action_msg["tool_calls"][0]["function"]
            action = {"name": function["name"], "arguments": json.loads(function["arguments"])}
            observation = json.loads(result_msg["content"])
            if action["name"] in FULL_PROOFS and observation.get("verified") is True:
                terminal = action
                break
            events.append({"action": action, "observation": observation})
    if terminal is None or terminal["name"] not in FULL_PROOFS:
        raise RuntimeError("accepted trace lacks terminal proof")
    proof = {"type": "cover" if terminal["name"] == "ldt_submit_cover" else "conformance",
             **terminal["arguments"]}
    ledger = {}
    batches = []
    for event in events:
        if event["action"]["name"] != "ldt_query":
            continue
        rows = event["observation"]["rows"]
        batch = set()
        for row in rows:
            w, y = tuple(row["word"]), row["reply"]
            if w in ledger and ledger[w] != y:
                raise RuntimeError("conflicting replayed evidence")
            ledger[w] = y
            batch.add(w)
        batches.append(frozenset(batch))
    return initial["contract"], proof, ledger, batches


def new_session(config):
    return Session(config["teacher"], config["state_bound"], config.get("alphabet", 4),
                   config.get("query_budget", 512), config.get("max_word_length", 64))


def check_subset(config, proof, ledger, words):
    """Independent worker replay of only already observed words."""
    session = new_session(config)
    for w in sorted(words, key=order):
        if session.query(w) != ledger[w]:
            raise RuntimeError("ablation evidence drift")
    outcome = session.submit(proof)
    if outcome.verified:
        target = Machine.parse(config["teacher"], session.alphabet, session.bound)
        if outcome.compiled is None or not equivalent(outcome.compiled, target):
            raise RuntimeError("ablation proof failed independent equivalence audit")
    return outcome.verified


def analyze(config, proof, ledger, batches):
    """All single-word/batch counterfactuals; full replay of batch drops and sampled word drops."""
    a, n = config.get("alphabet", 4), config["state_bound"]
    support = support_of(proof, ledger, a, n)
    observed = support.observed
    if not support.accepts(observed):
        raise RuntimeError("original proof not supported")
    word_results = [(w, not support.accepts(observed - {w})) for w in sorted(observed, key=order)]
    if {w for w, essential in word_results if essential} != support.essential:
        raise RuntimeError("singleton ablation identity failed")
    uses = Counter(w for batch in batches for w in batch)
    drops = [frozenset(w for w in batch if uses[w] == 1) for batch in batches]
    batch_results = [not support.accepts(observed - gone) for gone in drops]
    greedy, best, optimal, nodes = reduce_support(support)
    # Replay every whole-call deletion. A word queried again in another call
    # remains in evidence. Also replay first/last singleton drops by class.
    checks = [(observed, True), (best, True), (greedy, True)]
    checks.extend((observed - gone, not bad) for gone, bad in zip(drops, batch_results, strict=True))
    for flag in (False, True):
        words = [w for w, bad in word_results if bad == flag]
        checks.extend((observed - {w}, not flag) for w in dict.fromkeys(words[:2] + words[-2:]))
    queries = 0
    symbols = 0
    for words, expected in checks:
        queries += len(words)
        symbols += sum(map(len, words))
        if check_subset(config, proof, ledger, words) != expected:
            raise RuntimeError("ablation predicate disagrees with independent verifier")
    return {"proof_type": proof["type"], "observed_words": len(observed),
            "observed_symbols": sum(map(len, observed)), "batches": len(batches),
            "essential_words": len(support.essential), "essential_batches": sum(batch_results),
            "redundant_word_drops": sum(not bad for _, bad in word_results),
            "redundant_batch_drops": sum(not bad for bad in batch_results),
            "greedy_words": len(greedy), "greedy_symbols": sum(map(len, greedy)),
            "reduced_words": len(best), "reduced_symbols": sum(map(len, best)),
            "exact_minimum_proved": optimal, "exact_nodes": nodes,
            "direct_verifier_checks": len(checks), "audit_membership_calls": queries,
            "audit_membership_symbols": symbols,
            "word_labels": [{"word": list(w), "essential": essential, "retained": w in best}
                            for w, essential in word_results],
            "batch_labels": [{"index": i, "essential": bad, "unique_words_removed": len(drops[i])}
                             for i, bad in enumerate(batch_results)]}


def affordable(words, ledger, contract):
    remaining_q = contract["query_budget"] - len(ledger)
    remaining_s = contract["symbol_budget"] - sum(map(len, ledger))
    selected = []
    for w in dict.fromkeys(words):
        if w in ledger or len(w) > min(remaining_s, contract["max_word_length"]):
            continue
        if len(selected) >= min(remaining_q, MAX_QUERY_BATCH):
            break
        selected.append(w)
        remaining_s -= len(w)
    return selected


def next_batch(proof, ledger, contract):
    """Prospective query rule: no teacher, complete trace or hindsight witness set."""
    alphabet, bound = len(contract["alphabet"]), contract["state_bound"]
    if proof["type"] == "conformance":
        m = Machine.parse(proof["hyp"], alphabet, bound)
        if any(m.reply(w) != y for w, y in ledger.items()):
            return "conflict", []
        required = list(islice(suite(m, bound, alphabet), contract["query_budget"] + 1))
        if len(required) > contract["query_budget"]:
            return "budget", []
        missing = [w for w in required if w not in ledger]
        if not missing:
            return "ready", []
        batch = affordable(sorted(missing, key=order), ledger, contract)
        return ("query" if batch else "budget"), batch
    p, suffixes = cover_shape(proof)
    missing = {a + b for a in p for b in suffixes if a + b not in ledger}
    if missing:
        batch = affordable(sorted(missing, key=order), ledger, contract)
        return ("query" if batch else "budget"), batch
    sig = signatures(proof, ledger)
    if len(set(sig)) != bound:
        return "conflict", []
    scores = defaultdict(dict)
    unresolved = 0
    for i, a in enumerate(p):
        for j in range(alphabet):
            choices = possible_states(a, j, sig, suffixes, ledger)
            if not choices:
                return "conflict", []
            if len(choices) == 1:
                continue
            unresolved += 1
            for k, b in enumerate(suffixes):
                w = (*a, j, *b)
                if w in ledger:
                    continue
                yes = sum(sig[s][k] for s in choices)
                gain = min(yes, len(choices) - yes)
                if gain:
                    scores[w][i, j] = gain
    if not unresolved:
        return "ready", []
    # Avoid probes that only touch already covered cells in this batch. Rank
    # by guaranteed eliminations across untouched cells using current signatures.
    touched = set()
    selected = []
    while len(selected) < MAX_QUERY_BATCH:
        options = [w for w, effects in scores.items() if w not in selected and effects.keys() - touched]
        if not options:
            break
        w = min(options, key=lambda w, touched=touched: (-sum(g for c, g in scores[w].items() if c not in touched),
                                                          len(w), w))
        if w not in affordable([*selected, w], ledger, contract):
            scores.pop(w)
            continue
        selected.append(w)
        touched.update(scores[w])
    return ("query" if selected else "budget"), selected


def teach(config, contract, proof):
    """Supply the accepted proof as a *new* hypothetical proposal; run prospective verification.

    Every next action is determined before observing its replies. New membership
    calls are charged separately from original investigation and ablation audits.
    No examples are returned if this new verification fails its own budget.
    """
    ledger = {}
    steps = []
    batches = 0
    session = new_session(config)
    max_calls = min(config.get("tool_budget", 512), MAX_BATCHES)
    for _ in range(max_calls):
        status, batch = next_batch(proof, ledger, contract)
        if status != "query":
            break
        args = {"words": [list(w) for w in batch]}
        # Only the prefix ledger is copied into each example. No future reply.
        step = {"contract": contract, "proposal": proof, "max_batch": MAX_QUERY_BATCH,
                "observations": [{"word": list(w), "reply": y} for w, y in ledger.items()],
                "action": {"name": "ldt_query", "arguments": args}}
        if len(steps) < MAX_EXAMPLES:
            steps.append(step)
        else:
            steps[-1] = step
        batches += 1
        for w in batch:
            ledger[w] = session.query(w)
    else:
        status = "tool_limit"
    if status == "ready":
        outcome = session.submit(proof)
        target = Machine.parse(config["teacher"], session.alphabet, session.bound)
        if not outcome.verified or outcome.compiled is None or not equivalent(outcome.compiled, target):
            raise RuntimeError("prospective proof-directed teacher rejected")
    report = {"prospective_status": status, "prospective_words": len(ledger),
              "prospective_symbols": sum(map(len, ledger)), "prospective_batches": batches,
              "prospective_query_budget": contract["query_budget"]}
    if status != "ready" or not steps:
        return report, []
    return report, steps


def audit_candidate(candidate, config, *, remaining_queries=MAX_AUDIT_QUERIES,
                    remaining_symbols=MAX_AUDIT_SYMBOLS):
    contract, proof, ledger, batches = extract_trace(candidate)
    if len(ledger) > MAX_WORDS or len(batches) > MAX_BATCHES:
        return {"status": "analysis_limit"}, []
    # The new verification gets only a fixed public budget and supplied proof,
    # not the original ledger, initial private IDs, or teacher state labels.
    public_contract = {k: contract[k] for k in ("alphabet", "state_bound", "query_budget",
                                              "symbol_budget", "max_word_length")}
    public_contract["query_budget"] = min(public_contract["query_budget"], MAX_WORDS)
    # Bound the full independent recheck workload before starting. A call
    # deletion replays at most the original words; 11 accounts for the full,
    # two reduced and eight sampled singleton checks. Reserve new teacher work.
    checks = len(batches) + 11
    prospective_q = public_contract["query_budget"]
    prospective_s = min(public_contract["symbol_budget"], prospective_q * public_contract["max_word_length"])
    if (checks * len(ledger) + prospective_q > remaining_queries
            or checks * sum(map(len, ledger)) + prospective_s > remaining_symbols):
        return {"status": "work_limit"}, []
    report = analyze(config, proof, ledger, batches)
    prospective, steps = teach(config, public_contract, proof)
    rows = []
    for step in steps:
        action = step.pop("action")
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": canonical({"task": "acquire_proof_evidence", **step})},
                    {"role": "assistant", "content": canonical(action)}]
        rows.append({"id": digest({"root": candidate["root"], "messages": messages}),
                     "root": candidate["root"], "split": "train", "family_id": "ldt.proof-acquisition",
                     "source": "ldt.proof-directed-replay", "evidence_class": "proposal_conditioned_acquisition_action",
                     "custody_sha256": candidate["custody_sha256"], "training_ready": False,
                     "action_format": "single_json_tool_call", "proposal_scope": "offline_supplied_unverified_proof",
                     "messages": messages})
    return {"status": "audited", **report, **prospective}, rows
