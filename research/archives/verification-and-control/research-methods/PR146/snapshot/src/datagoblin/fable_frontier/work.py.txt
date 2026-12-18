"""FABLE-MASTER-03 finite cross-mechanism work problems.

Each family is a new, bounded synthetic abstraction, not a native execution
of the source projects. All numbers are public integers/rational laws.
Only independent exact verifiers produce targets.
"""

from __future__ import annotations

import itertools as it
import random
from fractions import Fraction as F

FAMILIES = ("bpd_epd", "lsa_pcb", "eval_flood", "compact_goblin", "horn_rlt", "self_trm")
AXES = {
    "bpd_epd": ("channel_geometry", "dependence", "query_budget", "prior_skew"),
    "lsa_pcb": ("graph_topology", "weight_regime", "memory_cap", "switch_cost"),
    "eval_flood": ("draft_quality", "judge_dependence", "compute_cap", "risk_cap"),
    "compact_goblin": ("transition_geometry", "observation_alias", "horizon", "refine_price"),
    "horn_rlt": ("proof_shape", "label_channel", "supervision_budget", "depth_span"),
    "self_trm": ("latent_dynamics", "feedback_quality", "compute_budget", "switch_price"),
}
DESCRIPTIONS = {
    "bpd_epd": "Choose a subset of probes to infer a hidden binary trait under shared nuisance. "
    "Each row of weights is a latent atom; conditional on the atom probe bits are independent "
    "with P(+)=numerator/8. Maximize expected MAP accuracy minus sum of probe prices/1000. "
    "Respect the work cap. Empty subset is legal.",
    "lsa_pcb": "Choose an admissible topological word. At each step allocate the node's weight before "
    "releasing completed predecessors with no unfinished consumers; release sinks immediately. "
    "Work equals sum of weights plus switch_price for each adjacent different module type. "
    "Utility is negative (peak/100 + work/1000); if peak exceeds cap subtract 2. "
    "This is a stipulated cost, not measured RAM. Select maximum utility.",
    "eval_flood": "Choose draft length L and number R of verifier replicas. A hidden regime is drawn "
    "with the public prior. Given it, each drafted token is correct independently with p/8. "
    "All L must be correct; all R judges must accept. Each judge conditionally accepts a "
    "correct block with t/8, an incorrect block with f/8. Common regime creates dependence. "
    "Work=L+2R; require work <= cap and unconditional false acceptance <= risk_num/100. "
    "Utility=L*P(correct and accepted)-2L*P(wrong and accepted)-work/100. "
    "Infeasible choices have utility -10; abstain earns zero.",
    "compact_goblin": "The finite machine has a public output label and two deterministic actions per state. "
    "A depth-k signature preserves output after every action word of length <= k. "
    "Choose a partition given by one of the listed signature depths, or identity. "
    "It is admissible iff states in each cell agree on all outputs through horizon H. "
    "Utility=-number_of_cells/10-refine_price*k/1000 (identity refinement charge 0); "
    "inadmissible subtract 2. The target interface is finite-horizon observational "
    "equivalence, not unrestricted policy sufficiency.",
    "horn_rlt": "A hidden proof has a minimal derivation height drawn from the public prior over heights. "
    "A supervision probe at visit k reports whether height<=k, with stated accuracy/8, "
    "independent conditional on height and a shared hidden channel type. Choose distinct "
    "visits under the supervision budget. Maximize expected exact height classification "
    "minus total probe price/1000. This is an information proxy for intermediate supervision, "
    "not a prediction of trained-network generalization.",
    "self_trm": "A binary latent regime evolves after each observation with the supplied action-dependent "
    "flip probability/8. Choose a fixed word over hold/adapt with at most the compute budget "
    "of adapt operations. After every action receive a bit about the old regime with accuracy/8; "
    "then the regime flips. At the end make a MAP report of the current regime. Utility is "
    "expected report accuracy minus adapt price/1000 minus switch_price/1000 for switches "
    "between successive actions. This is a finite open-loop schedule with adaptive terminal "
    "report, not general learned self-modification.",
}


def rng_for(seed):
    return random.Random(seed)


def weighted_map(weights, likelihoods, classes):
    """Compute expected MAP via exhaustive observation likelihood products."""
    total = sum(weights)
    score = F(0)
    for bits in it.product((0, 1), repeat=len(likelihoods)):
        by = {}
        for j, w in enumerate(weights):
            m = F(w, total)
            for b, col in zip(bits, likelihoods, strict=True):
                m *= F(col[j] if b else 8 - col[j], 8)
            by[classes[j]] = by.get(classes[j], F(0)) + m
        score += max(by.values())
    return score


def map_tree(weights, likelihoods, classes):
    """Independent recursive unnormalized integer filter."""

    def visit(masses, k):
        if k == len(likelihoods):
            return max(sum(m for m, c in zip(masses, classes, strict=True) if c == y) for y in set(classes))
        col = likelihoods[k]
        return visit([m * q for m, q in zip(masses, col, strict=True)], k + 1) + visit(
            [m * (8 - q) for m, q in zip(masses, col, strict=True)], k + 1
        )

    return F(visit(weights, 0), sum(weights) * 8 ** len(likelihoods))


def subsets(n, cap):
    return [list(s) for k in range(min(n, cap) + 1) for s in it.combinations(range(n), k)]


def bpd_epd(levels, rng):
    geometry, depend, budget, skew = levels
    atoms = list(it.product((0, 1), repeat=2))
    weights = [(1 + skew if t else 1) * (1 + depend if z == t else 1) for t, z in atoms]
    # Shared nuisance influences multiple probes, with geometry controlling
    # which latent mechanism is actually visible.
    probes = []
    for i in range(4 + geometry):
        kind = (i + geometry) % 4
        accuracy = 5 + (i % 3)
        col = []
        for t, z in atoms:
            truth = (t, z, t ^ z, t if i % 2 else z)[kind]
            q = accuracy if truth else 8 - accuracy
            if depend == 3 and i % 2:
                q = 7 if z else 1
            col.append(q)
        probes.append({"likelihood": col, "work": 1 + i % 2, "price": rng.randint(1, 9)})
    cap = (1, 2, 3, 4)[budget]
    options = [s for s in subsets(len(probes), cap) if sum(probes[i]["work"] for i in s) <= cap]
    return {"weights": weights, "trait": [t for t, _ in atoms], "probes": probes, "cap": cap, "actions": options}


def score_bpd(p, alt):
    calc = map_tree if alt else weighted_map
    return [
        calc(p["weights"], [p["probes"][i]["likelihood"] for i in s], p["trait"])
        - F(sum(p["probes"][i]["price"] for i in s), 1000)
        for s in p["actions"]
    ]


def lsa_pcb(levels, rng):
    topology, regime, budget, price = levels
    n = 5 + topology % 3
    order = rng.sample(range(n), n)
    deps = [[] for _ in range(n)]
    for j, v in enumerate(order):
        if topology == 0:
            deps[v] = order[max(0, j - 1) : j]
        elif topology == 1:
            deps[v] = order[:1] if j else []
        elif topology == 2:
            deps[v] = [u for u in order[:j] if rng.randrange(2)]
        else:
            deps[v] = order[max(0, j - 2) : j]
    weights = [1 + rng.randrange(2 + regime) for _ in range(n)]
    types = [rng.randrange(2 + regime % 2) for _ in range(n)]
    words = []
    # All valid words are evaluated by the host; a bounded randomized menu
    # includes the exact optimum under the public objective without marking it.
    for perm in it.permutations(range(n)):
        seen = set()
        for v in perm:
            if not set(deps[v]) <= seen:
                break
            seen.add(v)
        else:
            words.append(list(perm))
    p = {
        "weights": weights,
        "deps": deps,
        "types": types,
        "cap": max(weights) + (budget + 1) * 2,
        "switch_price": (0, 1, 4, 9)[price],
    }
    optimal = max(words, key=lambda w: score_word(p, w, False))
    sample = rng.sample(words, min(7, len(words)))
    if optimal not in sample:
        sample[-1] = optimal
    rng.shuffle(sample)
    p["actions"] = sample
    return p


def score_word(p, word, alt):
    weights, deps = p["weights"], p["deps"]
    n = len(weights)
    if len(word) != n or set(word) != set(range(n)):
        raise ValueError("not a permutation")
    done = set()
    peak = 0
    if alt:
        pos = {v: j for j, v in enumerate(word)}
        if any(pos[u] >= pos[v] for v, ds in enumerate(deps) for u in ds):
            raise ValueError("not topological")
        last = [max([pos[v] for v, ds in enumerate(deps) if u in ds], default=pos[u]) for u in range(n)]
        for j, v in enumerate(word):
            peak = max(peak, weights[v] + sum(weights[u] for u in range(n) if pos[u] < j <= last[u]))
    else:
        for v in word:
            if not set(deps[v]) <= done:
                raise ValueError("not topological")
            live = sum(weights[u] for u in done if any(u in ds and j not in done for j, ds in enumerate(deps)))
            peak = max(peak, live + weights[v])
            done.add(v)
    work = sum(weights) + p["switch_price"] * sum(p["types"][a] != p["types"][b] for a, b in it.pairwise(word))
    return -F(peak, 100) - F(work, 1000) - (2 if peak > p["cap"] else 0)


def eval_flood(levels, rng):
    quality, depend, budget, risk = levels
    # Vary marginal correctness, verifier quality and shared difficulty.
    regimes = []
    for j in range(2):
        p = max(3, min(7, 4 + quality + (j if depend else 0)))
        t = max(4, min(8, 7 - j * (depend % 3)))
        f = min(7, 1 + j * depend)
        regimes.append([1 + ((j + quality) % 3), p, t, f])
    options = [[0, 0]] + [[length, r] for length in range(1, 5) for r in range(1, 4)]
    rng.shuffle(options)
    return {"regimes": regimes, "cap": (4, 6, 8, 10)[budget], "risk_num": (1, 4, 10, 20)[risk], "actions": options}


def score_flood(p, act, alt):
    length, r = act
    if length == 0:
        return F(0)
    good = bad = F(0)
    z = sum(w for w, *_ in p["regimes"])
    for w, q, t, f in p["regimes"]:
        if not alt:
            correct = F(q, 8) ** length
            good += F(w, z) * correct * F(t, 8) ** r
            bad += F(w, z) * (1 - correct) * F(f, 8) ** r
        else:
            for tokens in it.product((0, 1), repeat=length):
                correct = all(tokens)
                prob = F(w, z)
                for bit in tokens:
                    prob *= F(q if bit else 8 - q, 8)
                for votes in it.product((0, 1), repeat=r):
                    prob2 = prob
                    rate = t if correct else f
                    for vote in votes:
                        prob2 *= F(rate if vote else 8 - rate, 8)
                    if all(votes):
                        if correct:
                            good += prob2
                        else:
                            bad += prob2
    work = length + 2 * r
    if work > p["cap"] or bad > F(p["risk_num"], 100):
        return F(-10)
    return length * good - 2 * length * bad - F(work, 100)


def compact_goblin(levels, rng):
    geom, alias, horizon, price = levels
    n = 6 + geom
    output = [i % (2 + alias) for i in range(n)]
    rng.shuffle(output)
    if geom == 0:
        transitions = [[(i + 1) % n, i] for i in range(n)]
    elif geom == 1:
        transitions = [[(i + 1) % n, (i - 1) % n] for i in range(n)]
    elif geom == 2:
        transitions = [[rng.randrange(n), rng.randrange(n)] for _ in range(n)]
    else:
        transitions = [[(i + 1) % n, rng.randrange(n)] for i in range(n)]
    return {
        "output": output,
        "transitions": transitions,
        "horizon": 1 + horizon,
        "refine_price": (1, 4, 9, 18)[price],
        "actions": [0, 1, 2, 3, 4, "identity"],
    }


def signatures(p, k, alt):
    n = len(p["output"])
    if k == "identity":
        return list(range(n))
    if not alt:
        s = list(p["output"])
        for _ in range(k):
            values = [(p["output"][i], *(s[j] for j in p["transitions"][i])) for i in range(n)]
            table = {}
            s = [table.setdefault(v, len(table)) for v in values]
        return s
    words = [w for length in range(k + 1) for w in it.product((0, 1), repeat=length)]

    def signature(i):
        ans = []
        for word in words:
            j = i
            for a in word:
                j = p["transitions"][j][a]
            ans.append(p["output"][j])
        return tuple(ans)

    return [signature(i) for i in range(n)]


def score_compact(p, k, alt):
    s = signatures(p, k, alt)
    target = signatures(p, p["horizon"], alt)
    ok = all(s[i] != s[j] or target[i] == target[j] for i in range(len(s)) for j in range(i))
    return -F(len(set(s)), 10) - F((0 if k == "identity" else k) * p["refine_price"], 1000) - (0 if ok else 2)


def horn_rlt(levels, rng):
    shape, channel, budget, span = levels
    heights = list(range(1, 4 + span))
    weights = [
        1 + (h % 3 if shape == 1 else h if shape == 2 else (max(heights) - h + 1) if shape == 3 else 0) for h in heights
    ]
    atoms = list(it.product(heights, (0, 1)))
    masses = [weights[h - 1] * (1 + channel if r == 0 else 1) for h, r in atoms]
    probes = []
    for k in heights:
        likelihood = []
        for h, r in atoms:
            acc = (8, 6, 5, 7)[channel] if r == 0 else (8, 5, 3, 1)[channel]
            likelihood.append(acc if h <= k else 8 - acc)
        probes.append({"k": k, "likelihood": likelihood, "price": rng.randint(1, 9)})
    cap = 1 + budget
    # At most six possible probe locations; exact finite acquisition.
    return {
        "weights": masses,
        "heights": [h for h, _ in atoms],
        "probes": probes,
        "cap": cap,
        "actions": subsets(len(probes), cap),
    }


def score_horn(p, alt):
    calc = map_tree if alt else weighted_map
    return [
        calc(p["weights"], [p["probes"][i]["likelihood"] for i in s], p["heights"])
        - F(sum(p["probes"][i]["price"] for i in s), 1000)
        for s in p["actions"]
    ]


def self_trm(levels, rng):
    dynamics, feedback, budget, price = levels
    n = 3 + dynamics % 2
    return {
        "horizon": n,
        "prior_num": rng.randint(2, 6),
        "flip": [(1, 2, 3, 4)[dynamics], (0, 1, 3, 6)[dynamics]],
        "accuracy": [(5, 6, 7, 4)[feedback], (7, 5, 6, 4)[feedback]],
        "cap": min(n, budget),
        "adapt_price": (1, 5, 15, 35)[price],
        "switch_price": (0, 2, 10, 30)[price],
        "actions": [list(w) for w in it.product((0, 1), repeat=n) if sum(w) <= min(n, budget)],
    }


def score_self(p, word, alt):
    if not alt:
        dist = {((), 0): F(8 - p["prior_num"], 8), ((), 1): F(p["prior_num"], 8)}
        for a in word:
            new = {}
            for (hist, state), mass in dist.items():
                for y, nxt in it.product((0, 1), repeat=2):
                    v = mass * F(p["accuracy"][a] if y == state else 8 - p["accuracy"][a], 8)
                    v *= F(p["flip"][a] if nxt != state else 8 - p["flip"][a], 8)
                    key = ((*hist, y), nxt)
                    new[key] = new.get(key, F(0)) + v
            dist = new
        value = sum(max(dist.get((h, s), F(0)) for s in (0, 1)) for h in {h for h, _ in dist})
    else:
        # Independent integer path enumeration, explicit latent state and observation strings.
        counts = {}
        for states in it.product((0, 1), repeat=len(word) + 1):
            for ys in it.product((0, 1), repeat=len(word)):
                mass = p["prior_num"] if states[0] else 8 - p["prior_num"]
                for j, a in enumerate(word):
                    mass *= p["accuracy"][a] if ys[j] == states[j] else 8 - p["accuracy"][a]
                    mass *= p["flip"][a] if states[j + 1] != states[j] else 8 - p["flip"][a]
                key = (ys, states[-1])
                counts[key] = counts.get(key, 0) + mass
        value = F(
            sum(max(counts.get((ys, s), 0) for s in (0, 1)) for ys in {h for h, _ in counts}), 8 ** (1 + 2 * len(word))
        )
    return value - F(
        p["adapt_price"] * sum(word) + p["switch_price"] * sum(a != b for a, b in it.pairwise(word)), 1000
    )


BUILDERS = {
    "bpd_epd": bpd_epd,
    "lsa_pcb": lsa_pcb,
    "eval_flood": eval_flood,
    "compact_goblin": compact_goblin,
    "horn_rlt": horn_rlt,
    "self_trm": self_trm,
}


def build(family, levels, seed):
    if family not in BUILDERS or len(levels) != 4 or any(type(v) is not int or not 0 <= v <= 3 for v in levels):
        raise ValueError("registered four-factor world required")
    return BUILDERS[family](levels, rng_for(seed))


def values(family, p, *, independent=False):
    if family == "bpd_epd":
        return score_bpd(p, independent)
    if family == "horn_rlt":
        return score_horn(p, independent)
    fn = {"lsa_pcb": score_word, "eval_flood": score_flood, "compact_goblin": score_compact, "self_trm": score_self}[
        family
    ]
    return [fn(p, a, independent) for a in p["actions"]]


def solve(family, p):
    q = values(family, p)
    check = values(family, p, independent=True)
    if q != check or not q:
        raise AssertionError("independent exact utility mismatch")
    best = max(q)
    return {"q": [str(v) for v in q], "value": str(best), "optimal_indices": [i for i, v in enumerate(q) if v == best]}
