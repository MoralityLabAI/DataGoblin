"""TF-09: graph-isomorphism-disjoint constraint curriculum staging (CPU only)."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path

from datagoblin.hashing import sha256_file, sha256_json
from datagoblin.serialization import canonical_json

from .tasks import GENERATOR_VERSION, SCHEMA, _pool, reference_answer, validate_task, verify
from .tf08_budget import (
    CONTEXT,
    EPOCHS,
    HASH,
    MAX_PRESENTATIONS,
    ByteFixture,
    LocalTokenizer,
    key,
    problem_digest,
    render,
    schedule,
    write_jsonl,
)

N = 7
SEED = 990091
SURFACE_SEED = 991000
SELECTION_SEED = 990092
FAMILY = "constraint_assignment"
PROMPT = (
    "Assign every variable an integer color from 0 through colors-1, obeying different pairs, fixed values, "
    'and all_different groups. Return {"assignment":{"variable":integer,...}} with exactly the listed variables.'
)


def canonical_topology(n, edges):
    """Exact canonical undirected adjacency, with vertices sorted by degree first.

    Every isomorphism preserves degree. Enumerating every within-degree permutation
    therefore gives an identical canonical integer iff two bounded graphs are isomorphic.
    Fixed pins and color labels deliberately do not enter this coarser grouping key.
    """
    if type(n) is not int or not 1 <= n <= N:
        raise ValueError("bounded canonicalization requires 1..7 vertices")
    adj = [set() for _ in range(n)]
    for a, b in edges:
        if not 0 <= a < n or not 0 <= b < n or a == b:
            raise ValueError("invalid edge")
        adj[a].add(b)
        adj[b].add(a)
    by_degree = defaultdict(list)
    for v in range(n):
        by_degree[len(adj[v])].append(v)
    best = None
    for blocks in product(*(permutations(g) for _, g in sorted(by_degree.items()))):
        order = tuple(v for block in blocks for v in block)
        mask = 0
        for a, b in combinations(order, 2):
            mask = (mask << 1) | int(b in adj[a])
        best = mask if best is None else min(best, mask)
    return n, best


def topology(world):
    idx = {v: i for i, v in enumerate(world["variables"])}
    edges = [(idx[a], idx[b]) for a, b in world["different"]]
    for group in world["all_different"]:
        edges.extend(combinations((idx[v] for v in group), 2))
    return canonical_topology(len(idx), edges)


def topology_id(canonical):
    return sha256_json(["tf09.undirected-topology.v1", *canonical])


def draw(rng):
    colors = [0, 0, 0, 1, 1, 2, 2]
    rng.shuffle(colors)
    available = [(a, b) for a, b in combinations(range(N), 2) if colors[a] != colors[b]]
    count = rng.randint(6, min(14, len(available)))
    edges = sorted(rng.sample(available, count))
    seen = {0}
    while True:
        nxt = seen | {b for a, b in edges if a in seen} | {a for a, b in edges if b in seen}
        if nxt == seen:
            break
        seen = nxt
    if len(seen) != N:
        return None, "disconnected"
    if not any((a, b) in edges and (a, c) in edges and (b, c) in edges for a, b, c in combinations(range(N), 3)):
        return None, "triangle_absent"
    pins = sorted(rng.sample(range(N), 2))
    return (edges, {i: colors[i] for i in pins}), "valid"


def make_task(edges, pins, rng, split):
    salt = f"{rng.getrandbits(48):012x}"
    names = [f"v{salt}_{i}" for i in range(N)]
    variables = names[:]
    rng.shuffle(variables)
    pairs = [[names[a], names[b]] for a, b in edges]
    rng.shuffle(pairs)
    world = {
        "variables": variables, "colors": 3, "different": pairs,
        "fixed": {names[i]: c for i, c in pins.items()}, "all_different": [],
    }
    problem = sha256_json({"family": FAMILY, "input": world})
    task = {
        "schema_version": SCHEMA, "task_id": f"{FAMILY}:{problem[:20]}",
        "family": FAMILY, "generator_id": f"{GENERATOR_VERSION}/{FAMILY}/tf09_connected_triangle_v1",
        "lineage_id": f"lineage:{problem}", "split": split, "prompt": PROMPT, "input": world,
        "candidates": _pool(FAMILY, world, rng), "evidence_epoch": rng.randint(100, 999),
        "provenance": {
            "kind": "synthetic_environment", "source": "DataGoblin/rlt_gym/tf09",
            "generator_version": GENERATOR_VERSION, "rights": "project_generated",
        },
    }
    task["task_digest"] = sha256_json(task)
    validate_task(task)
    return task


def generate(n=96, denied_topologies=(), denied_problems=()):
    """Only train/calibration; one task per unlabeled graph across both splits."""
    if type(n) is not int or not 4 <= n <= 128:
        raise ValueError("per-split quota must be 4..128")
    rng, surface = random.Random(SEED), random.Random(SURFACE_SEED)
    seen = set(denied_topologies)
    denied = set(denied_problems)
    tasks, rejected = [], Counter()
    for split in ("train", "calibration"):
        accepted = 0
        for _ in range(n * 256):
            if accepted == n:
                break
            candidate, reason = draw(rng)
            if candidate is None:
                rejected[f"{split}/{reason}"] += 1
                continue
            edges, pins = candidate
            canon = canonical_topology(N, edges)
            group = topology_id(canon)
            if group in seen:
                rejected[f"{split}/duplicate_topology"] += 1
                continue
            task = make_task(edges, pins, surface, split)
            if problem_digest(task) in denied:
                rejected[f"{split}/excluded_problem"] += 1
                continue
            if topology(task["input"]) != canon:
                raise AssertionError("surface permutation changed canonical topology")
            seen.add(group)
            tasks.append(task)
            accepted += 1
        if accepted != n:
            # Preserve the finite-quota failure as a reported shortfall, never fill with aliases.
            rejected[f"{split}/quota_shortfall"] = n - accepted
    return tasks, dict(rejected)


def independent_check(world, assignment):
    """A separately expressed finite constraint predicate."""
    names = world["variables"]
    if not isinstance(assignment, dict) or set(assignment) != set(names):
        return False
    if any(type(c) is not int or c not in range(world["colors"]) for c in assignment.values()):
        return False
    edges = [tuple(pair) for pair in world["different"]]
    for group in world["all_different"]:
        edges.extend(combinations(group, 2))
    return (
        not any(assignment[a] == assignment[b] for a, b in edges)
        and all(assignment[v] == c for v, c in world["fixed"].items())
    )


def count_solutions(world):
    return sum(
        independent_check(world, dict(zip(world["variables"], colors, strict=True)))
        for colors in product(range(world["colors"]), repeat=len(world["variables"]))
    )


def audit(task):
    world = task["input"]
    answer = reference_answer(task)
    count = count_solutions(world)
    if not count or not independent_check(world, answer["assignment"]) or not verify(task, answer)["passed"]:
        raise ValueError("native reference disagrees with the independent finite predicate")
    candidates = [*task["candidates"], {}, {"answer": "Use the relevant information."}]
    receipts = [verify(task, candidate) for candidate in candidates]
    for candidate, receipt in zip(candidates, receipts, strict=True):
        expected = set(candidate) == {"assignment"} and independent_check(world, candidate["assignment"])
        if receipt["passed"] is not expected:
            raise ValueError("native verifier disagreement")
    if any(r["passed"] for r in receipts[-2:]) or not any(r["passed"] for r in receipts[:-2]):
        raise ValueError("failed grader controls")
    return {
        "task_digest": task["task_digest"], "root": task["lineage_id"], "split": task["split"],
        "solutions": count, "edges": len(world["different"]), "topology_id": topology_id(topology(world)),
        "candidate_checks": len(candidates), "reference": verify(task, answer),
        "candidate_receipts": receipts,
    }


def distance(a, b):
    """Hamming distance of canonical adjacency bits; not minimum graph-edit distance."""
    return (a ^ b).bit_count()


def choose(rows):
    """Matched exact token-length slots; public topology diversity, not label diversity."""
    buckets = defaultdict(list)
    for r in rows:
        if r["split"] != "train":
            raise ValueError("non-training row")
        buckets[key(r)].append(r)
    if len({r["topology_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate topology")
    rng = random.Random(SELECTION_SEED)
    uniform, novelty, singletons = [], [], 0
    work = 0
    for _, items in sorted(buckets.items()):
        items = sorted(items, key=lambda r: r["root"])
        rng.shuffle(items)
        quota = len(items) // 2
        if not quota:
            singletons += 1
            continue
        uniform.extend(items[:quota])
        remaining = items[:]
        for _ in range(quota):
            if novelty:
                scores = [
                    min(distance(r["topology_mask"], p["topology_mask"]) for p in novelty) for r in remaining
                ]
                work += len(remaining) * len(novelty)
                i = max(range(len(scores)), key=scores.__getitem__)
            else:
                i = 0
            novelty.append(remaining.pop(i))
    if [key(r) for r in uniform] != [key(r) for r in novelty]:
        raise AssertionError("mismatched token slots")
    return uniform, novelty, singletons, work


def coverage(pool, selected):
    if not selected:
        return None
    distances = [
        min(distance(r["topology_mask"], p["topology_mask"]) for p in selected) for r in pool
    ]
    return {
        "mean_nearest_bits": str(Fraction(sum(distances), len(distances))),
        "worst_nearest_bits": max(distances),
    }


def read_custody(path, expected):
    if not HASH.fullmatch(expected) or path.is_symlink() or sha256_file(path) != expected:
        raise ValueError("custody digest mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"schema", "problem_digests", "topology_ids"} or data["schema"] != "tf09.exclusions.v1":
        raise ValueError("invalid custody schema")
    for field in ("problem_digests", "topology_ids"):
        rows = data[field]
        if not isinstance(rows, list) or not all(isinstance(x, str) and HASH.fullmatch(x) for x in rows):
            raise ValueError("invalid exclusion key")
        if len(set(rows)) != len(rows):
            raise ValueError("duplicate exclusion key")
    return set(data["topology_ids"]), set(data["problem_digests"])


def stage(codec, out, n=96, denied_topologies=(), denied_problems=(), custody_sha=None):
    if out.exists():
        raise FileExistsError(out)
    if codec.identity["kind"] != "byte_fixture" and not custody_sha:
        raise ValueError("local tokenizer requires pinned operator custody")
    tasks, rejected = generate(n, denied_topologies, denied_problems)
    rows, audits, too_long = [], [], Counter()
    for task in tasks:
        checks = audit(task)
        audits.append(checks)
        row = render(task, codec)
        if row is None:
            too_long[task["split"]] += 1
            continue
        canon = topology(task["input"])
        rows.append({**row, "topology_id": topology_id(canon), "topology_mask": canon[1]})
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "calibration"]
    groups = {split: {a["topology_id"] for a in audits if a["split"] == split}
              for split in ("train", "calibration")}
    overlap = len(groups["train"] & groups["calibration"])
    if overlap or len(groups["train"] | groups["calibration"]) != len(audits):
        raise AssertionError("topology custody violation")
    uniform, novelty, singleton, work = choose(train)
    orders = schedule(uniform, novelty)
    u, v = {r["root"] for r in uniform}, {r["root"] for r in novelty}
    out.mkdir(parents=True)
    write_jsonl(out / "uniform.candidates.jsonl", uniform)
    write_jsonl(out / "novelty.candidates.jsonl", novelty)
    write_jsonl(out / "calibration.public.jsonl", (
        {k: r[k] for k in ("root", "family", "task_digest", "input", "topology_id")} for r in dev
    ))
    write_jsonl(out / "calibration.verifier.jsonl", (
        {k: r[k] for k in ("root", "task_digest", "target", "verification")} for r in dev
    ))
    write_jsonl(out / "oracle_audit.jsonl", audits)
    (out / "schedule.json").write_text(canonical_json(orders) + "\n", encoding="utf-8")
    counts = Counter(t["split"] for t in tasks)
    files = {p.name: sha256_file(p) for p in sorted(out.iterdir())}
    result = {
        "schema": "TF-09/v1", "scope": "constraint-only synthetic development staging",
        "tokenizer": codec.identity, "context": CONTEXT, "epochs": EPOCHS,
        "presentation_cap": MAX_PRESENTATIONS, "seed": SEED, "requested_per_split": n,
        "tasks": dict(counts), "rejected": rejected, "overlength": dict(too_long),
        "distinct_topologies": len(groups["train"] | groups["calibration"]), "cross_split_topologies": overlap,
        "native_reference_passes": len(audits),
        "candidate_predicate_agreements": sum(x["candidate_checks"] for x in audits),
        "independent_assignment_checks": len(audits) * 3**N,
        "solution_histograms": {
            split: dict(sorted(Counter(x["solutions"] for x in audits if x["split"] == split).items()))
            for split in ("train", "calibration")
        },
        "eligible_train": len(train), "calibration_rows": len(dev), "matched_slots": len(uniform),
        "singleton_roots": singleton, "shared_roots": len(u & v), "different_roots_per_arm": len(u - v),
        "nonpadding_per_arm": EPOCHS * sum(r["nonpadding_tokens"] for r in uniform),
        "supervised_per_arm": EPOCHS * sum(r["response_tokens"] for r in uniform),
        "public_coverage": {"uniform": coverage(train, uniform), "novelty": coverage(train, novelty)},
        "selector_distance_comparisons": work, "custody_manifest_sha256": custody_sha,
        "files": files, "source_sha256": {
            name: sha256_file(Path(__file__).parent / name)
            for name in ("tf09_topology.py", "tf08_budget.py", "tasks.py")
        },
        "checkpoint_access": False, "checkpoint_training_authorized": False, "training_ready": False,
        "model_calls": 0,
        "decision": (
            "STAGING_COVERAGE_OK" if counts == {"train": n, "calibration": n}
            and len(uniform) >= 8 and len(dev) >= 8 and bool(u - v) else "INSUFFICIENT_MATCHED_COVERAGE"
        ),
    }
    (out / "manifest.json").write_text(canonical_json(result) + "\n", encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-split", type=int, default=96)
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--tokenizer-sha256")
    p.add_argument("--eos-id", type=int)
    p.add_argument("--custody", type=Path)
    p.add_argument("--custody-sha256")
    a = p.parse_args()
    supplied = [a.tokenizer, a.tokenizer_sha256, a.eos_id, a.custody, a.custody_sha256]
    if a.fixture:
        if any(x is not None for x in supplied):
            p.error("fixture cannot use operator inputs")
        codec, denied_topologies, denied_problems = ByteFixture(), set(), set()
    else:
        if any(x is None for x in supplied):
            p.error("pinned local tokenizer, EOS and topology custody required")
        codec = LocalTokenizer(a.tokenizer, a.tokenizer_sha256, a.eos_id)
        denied_topologies, denied_problems = read_custody(a.custody, a.custody_sha256)
    result = stage(codec, a.out, a.per_split, denied_topologies, denied_problems, a.custody_sha256)
    print("TF09_SUMMARY " + canonical_json(result))


if __name__ == "__main__":
    main()
