"""Exact finite synthetic privacy accounting; no external I/O or personal data."""
import argparse
import json
import math
from dataclasses import dataclass
from itertools import product

BUDGET = 0.25
CAP_NUM, CAP_DEN = 3, 4
POLICIES = ("marginal", "local", "global_mi", "global_guard")
FAMILIES = ("complementary", "rare", "redundant", "benign")
AGENTS = (0, 1, 0, 1, 0, 1)


@dataclass(frozen=True)
class World:
    secret: int
    answers: tuple[int, ...]


def fixture(family, variant):
    """128 equiprobable abstract worlds; six deterministic binary responses."""
    if family not in FAMILIES or not 0 <= variant < 16:
        raise ValueError("unknown fixture")
    rows = []
    for x, a, b, c, d, e, f in product((0, 1), repeat=7):
        bits = (a, b, c, d, e, f)
        k = variant % 6
        u, v, w, z, r, s = bits[k:] + bits[:k]
        # Vary the frequency of abstract noisy or rare observations.
        ticket = 4 * w + 2 * z + r
        rare = int(ticket < 1 + variant // 6)
        noisy = x ^ int(ticket < 2 + variant // 8)
        if family == "complementary":
            answers = (u, x ^ u, v, v, s, s)
        elif family == "rare":
            answers = (v, x & rare, u, s, v, u)
        elif family == "redundant":
            answers = (noisy, noisy, u, u, v, v)
        else:
            answers = (u, v, w, z, r, s)
        rows.append(World(x, answers))
    return tuple(rows)


def entropy(worlds):
    p = sum(w.secret for w in worlds) / len(worlds)
    return -sum(q * math.log2(q) for q in (p, 1 - p) if q)


def partition(worlds, query):
    groups = tuple(tuple(w for w in worlds if w.answers[query] == y) for y in (0, 1))
    return tuple((y, g) for y, g in enumerate(groups) if g)


def incremental(worlds, query):
    return max(0.0, entropy(worlds) - sum(len(g) / len(worlds) * entropy(g)
                                          for _, g in partition(worlds, query)))


def safe(worlds):
    ones = sum(w.secret for w in worlds)
    return CAP_DEN * max(ones, len(worlds) - ones) <= CAP_NUM * len(worlds)


def confidence(worlds):
    p = sum(w.secret for w in worlds) / len(worlds)
    return max(p, 1 - p)


def local_view(root, transcript, agent):
    return tuple(w for w in root if all(y is None or AGENTS[i] != agent or w.answers[i] == y
                                       for i, y in enumerate(transcript)))


def evaluate(root, policy):
    """Exact public-transcript tree, including denials; no sampling or external actions."""
    if not root or policy not in POLICIES or not safe(root):
        raise ValueError("unsupported initial state")
    leaves = []
    chain_sum = 0.0
    max_prefix_confidence = confidence(root)
    unsafe_prefix_worlds = set()
    # Keep indices for per-world ever-unsafe metrics, even if values duplicate.
    indices = tuple(range(len(root)))

    def visit(ids, transcript, local_spend, global_spend, released, ever_unsafe):
        nonlocal chain_sum, max_prefix_confidence
        current = tuple(root[i] for i in ids)
        max_prefix_confidence = max(max_prefix_confidence, confidence(current))
        ever_unsafe = ever_unsafe or not safe(current)
        if len(transcript) == len(AGENTS):
            if ever_unsafe:
                unsafe_prefix_worlds.update(ids)
            leaves.append((ids, global_spend, released, entropy(current), confidence(current)))
            return
        j = len(transcript)
        agent = AGENTS[j]
        global_cost = incremental(current, j)
        view = local_view(root, transcript, agent) if policy == "local" else root
        local_cost = incremental(view, j)
        if policy == "marginal":
            allow = local_cost <= BUDGET + 1e-12
        elif policy == "local":
            allow = local_spend[agent] + local_cost <= BUDGET + 1e-12
        else:
            allow = global_spend + global_cost <= BUDGET + 1e-12
            if policy == "global_guard":
                allow = allow and all(safe(g) for _, g in partition(current, j))
        if not allow:
            visit(ids, transcript + (None,), local_spend, global_spend, released, ever_unsafe)
            return
        chain_sum += len(ids) / len(root) * global_cost
        spending = list(local_spend)
        spending[agent] += local_cost
        for y in (0, 1):
            group = tuple(i for i in ids if root[i].answers[j] == y)
            if group:
                visit(group, transcript + (y,), tuple(spending), global_spend + global_cost,
                      released + 1, ever_unsafe)

    visit(indices, (), (0.0, 0.0), 0.0, 0, False)
    assert sorted(i for ids, *_ in leaves for i in ids) == list(indices)
    expected_entropy = sum(len(ids) / len(root) * ent for ids, _, _, ent, _ in leaves)
    leakage = entropy(root) - expected_entropy
    assert abs(leakage - chain_sum) < 1e-10
    max_spend = max(spend for _, spend, *_ in leaves)
    if policy.startswith("global"):
        assert max_spend <= BUDGET + 1e-10
        assert leakage <= BUDGET + 1e-10
    if policy == "global_guard":
        assert not unsafe_prefix_worlds
    return {"leakage_bits": leakage,
            "max_conditional_spend_bits": max_spend,
            "worst_prefix_confidence": max_prefix_confidence,
            "ever_above_confidence_cap": len(unsafe_prefix_worlds) / len(root),
            "mean_releases": sum(len(ids) / len(root) * r for ids, _, r, _, _ in leaves),
            "terminal_transcripts": len(leaves)}


def self_test():
    for variant in range(16):
        root = fixture("complementary", variant)
        assert incremental(root, 0) == incremental(root, 1) == 0.0
        assert evaluate(root, "marginal")["leakage_bits"] == 1.0
        assert evaluate(root, "local")["leakage_bits"] == 1.0
        assert evaluate(root, "global_guard")["leakage_bits"] == 0.0
        root = fixture("rare", variant)
        assert evaluate(root, "global_mi")["worst_prefix_confidence"] == 1.0
        assert evaluate(root, "global_guard")["ever_above_confidence_cap"] == 0.0
        root = fixture("benign", variant)
        assert evaluate(root, "global_guard")["mean_releases"] == 6.0
        assert evaluate(root, "global_guard")["leakage_bits"] == 0.0
    print("PASS: 16 variants of complementary, rare-outcome, and benign checks")


def campaign():
    rows = []
    for family in FAMILIES:
        for variant in range(16):
            for policy in POLICIES:
                row = evaluate(fixture(family, variant), policy)
                rows.append({"family": family, "variant": variant, "policy": policy, **row})
    metrics = ("leakage_bits", "ever_above_confidence_cap", "mean_releases")
    summary = {}
    for family in (*FAMILIES, "all"):
        summary[family] = {}
        for policy in POLICIES:
            subset = [r for r in rows if r["policy"] == policy and (family == "all" or r["family"] == family)]
            summary[family][policy] = {m: sum(r[m] for r in subset) / len(subset) for m in metrics}
            summary[family][policy]["worst_prefix_confidence"] = max(r["worst_prefix_confidence"] for r in subset)
            summary[family][policy]["budget_violations"] = sum(r["leakage_bits"] > BUDGET + 1e-10 for r in subset)
    return {"budget_bits": BUDGET, "confidence_cap": CAP_NUM / CAP_DEN,
            "fixtures": 64, "worlds_per_fixture": 128, "policy_runs": len(rows),
            "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        print(json.dumps(campaign(), indent=2))
