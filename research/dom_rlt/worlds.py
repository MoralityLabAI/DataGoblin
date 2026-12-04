"""DOM-RLT-03 train and development views of the mode-dependent finite world."""

import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from verify import require, root_digest, verify_corpus, walk

QUERIES = ((0, 1), (1, 0), (0, 0), (1, 1))
NODES = 8


def orbit(permutation):
    """Return the cycle-length multiset, invariant to node numbering."""
    unseen = set(range(NODES))
    lengths = []
    while unseen:
        node = min(unseen)
        length = 0
        while node in unseen:
            unseen.remove(node)
            node = permutation[node]
            length += 1
        lengths.append(length)
    return tuple(sorted(lengths))


def family(world):
    return tuple(sorted(orbit(p) for p in world["permutations"]))


def inverse(permutation):
    return [permutation.index(node) for node in range(NODES)]


def verify_tensor_labels(world, actions, trace):
    """Check trace using predecessor search with independently oriented adjacency."""
    inverses = [inverse(p) for p in world["permutations"]]
    node, mode = world["start"], 0
    for action, expected in zip(actions, trace, strict=True):
        predecessor = inverses[action ^ mode]
        node = next(i for i in range(NODES) if predecessor[i] == node)
        mode = int(mode != world["switch_marks"][node])
        require((node, mode) == expected, "transition implementations disagree")


def tensorize(rows, depth):
    output = defaultdict(list)
    for world, pair, query in rows:
        branches, nodes, modes, alternatives = [], [], [], []
        for history in pair:
            require(len(history) == depth, "wrong depth")
            actions = (*history, *query)
            prefix = walk(world, history)
            trace = prefix + walk(world, query, prefix[-1])
            verify_tensor_labels(world, actions, trace)
            node, mode = prefix[-1]
            # Hypotheses use the observed common node and either preserve, reset or flip the mode.
            guesses = [walk(world, query, (node, m))[-1][0] for m in (mode, 0, 1 - mode)]
            branches.append(actions)
            nodes.append([n for n, _ in trace])
            modes.append([m for _, m in trace])
            alternatives.append(guesses)
        require(nodes[0][depth - 1] == nodes[1][depth - 1], "siblings must share the prefix node")
        require(modes[0][depth - 1] != modes[1][depth - 1], "siblings must have distinct prefix modes")
        swapped = [
            walk(world, query, (nodes[j][depth - 1], modes[1 - j][depth - 1]))[-1][0]
            for j in range(2)
        ]
        output["inv"].append([inverse(p) for p in world["permutations"]])
        output["marks"].append(world["switch_marks"])
        output["start"].append(world["start"])
        output["actions"].append(branches)
        output["nodes"].append(nodes)
        output["modes"].append(modes)
        output["alternatives"].append(alternatives)
        output["swapped"].append(swapped)
    return {key: torch.tensor(values) for key, values in output.items()}


def from_archive(depth):
    rows = [row for row in verify_corpus() if row["depth"] == depth]
    expanded = [
        (row["world"], tuple(branch["actions"] for branch in row["branches"]), query)
        for row in rows
        for query in QUERIES
    ]
    strata = [(row["data_seed"], query_index) for row in rows for query_index in range(len(QUERIES))]
    return tensorize(expanded, depth), strata


def cycle_permutation(cycle_lengths, rng):
    order = list(range(NODES))
    rng.shuffle(order)
    permutation = [0] * NODES
    for length in cycle_lengths:
        cycle, order = order[:length], order[length:]
        for left, right in zip(cycle, cycle[1:] + cycle[:1], strict=True):
            permutation[left] = right
    return permutation


def create_suite(seed, count, depth, structures, forbidden):
    """Generate pair roots disjoint from every forbidden structural family and root."""
    require(not (set(structures) & forbidden["families"]), "split shares a structural family")
    rng = random.Random(seed)
    rows, roots, quotient = [], set(), Counter()
    information = 0.0
    for i in range(count * 80):
        structure = structures[i % len(structures)]
        world = {
            "permutations": [cycle_permutation(lengths, rng) for lengths in structure],
            "switch_marks": rng.choices([0, 1], k=NODES),
            "start": rng.randrange(NODES),
        }
        require(family(world) == structure, "wrong generated family")
        root = root_digest(world)
        if root in forbidden["roots"] or root in roots:
            continue
        query = QUERIES[len(rows) % len(QUERIES)]
        by_node = defaultdict(dict)
        state_counts = Counter()
        for history in itertools.product((0, 1), repeat=depth):
            node, mode = walk(world, history)[-1]
            outcome = walk(world, query, (node, mode))[-1][0]
            by_node[node].setdefault(mode, (history, outcome))
            state_counts[node, mode] += 1
        candidates = [tuple(group[m][0] for m in range(2)) for group in by_node.values()
                      if len(group) == 2 and group[0][1] != group[1][1]]
        if candidates:
            pair = rng.choice(candidates)
            rows.append((world, pair[::-1] if rng.randrange(2) else pair, query))
            roots.add(root)
            # This is the uniform-history quotient of each admitted root, before pair conditioning.
            signatures = defaultdict(Counter)
            for (node, mode), visits in state_counts.items():
                predictive = tuple(walk(world, q, (node, mode))[-1][0] for q in QUERIES)
                signatures[node][predictive] += visits
            quotient["uniform_histories"] += 2**depth
            quotient["reachable_node_mode_states"] += len(state_counts)
            quotient["node_conditioned_predictive_classes"] += sum(len(s) for s in signatures.values())
            for counts in signatures.values():
                total = sum(counts.values())
                information -= sum(n * math.log(n / total) for n in counts.values())
        if len(rows) == count:
            break
    require(len(rows) == count, "unable to generate the registered number of disjoint roots")
    identity = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    quotient["uniform_history_cmi_nats"] = information / quotient["uniform_histories"]
    quotient["class_to_state_ratio"] = (
        quotient["node_conditioned_predictive_classes"] / quotient["reachable_node_mode_states"]
    )
    return tensorize(rows, depth), roots, identity, dict(quotient)


def bind(path):
    manifest_bytes = Path(path).read_bytes()
    manifest = json.loads(manifest_bytes)
    return manifest, hashlib.sha256(manifest_bytes).hexdigest()
