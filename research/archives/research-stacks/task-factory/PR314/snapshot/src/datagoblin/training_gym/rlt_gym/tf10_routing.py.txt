"""TF-10: terminal-marked directed routing topology custody (offline development)."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import pairwise, permutations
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
    problem_digest,
    render,
    schedule,
    write_jsonl,
)
from .tf09_topology import choose, coverage

N = 7
SEED = 1001001
SURFACE_SEED = 1001002
FAMILY = "graph_route"
PROMPT = (
    "Find a minimum-cost directed route using only the currently active edges. Each edge is [from,to,cost]. "
    'Return {"path":["start",...,"goal"]}. The current evidence epoch replaces all earlier edge lists.'
)


def canonical(world):
    """Exact terminal-preserving directed keys, with and without positive weights.

    Enumerate all bijections of at most five internal vertices. The endpoints
    occupy positions zero and one. The two minima are taken independently.
    """
    nodes, start, goal = world["nodes"], world["start"], world["goal"]
    n = len(nodes)
    if not 2 <= n <= N or len(set(nodes)) != n or start == goal or start not in nodes or goal not in nodes:
        raise ValueError("invalid bounded terminal graph")
    edges = {}
    for a, b, cost in world["edges"]:
        if a not in nodes or b not in nodes or a == b or type(cost) is not int or not 1 <= cost <= 100:
            raise ValueError("invalid directed edge")
        if (a, b) in edges:
            raise ValueError("duplicate edge")
        edges[a, b] = cost
    mask, weighted = None, None
    for rest in permutations([v for v in nodes if v not in (start, goal)]):
        order = (start, goal, *rest)
        row = tuple(edges.get((a, b), 0) for a in order for b in order if a != b)
        bits = 0
        for cost in row:
            bits = (bits << 1) | int(cost > 0)
        mask = bits if mask is None else min(mask, bits)
        weighted = row if weighted is None else min(weighted, row)
    return (n, mask), (n, weighted)


def group_id(key):
    return sha256_json(["tf10.terminal-directed-topology.v1", key])


def weight_id(key):
    return sha256_json(["tf10.terminal-weighted-directed.v1", key])


def simple_paths(world):
    """Enumerate every simple directed terminal path, independently of native Dijkstra."""
    adj = defaultdict(list)
    for a, b, cost in world["edges"]:
        adj[a].append((b, cost))
    result = []

    def visit(path, cost):
        if path[-1] == world["goal"]:
            result.append((cost, path))
            return
        for b, w in adj[path[-1]]:
            if b not in path:
                visit((*path, b), cost + w)

    visit((world["start"],), 0)
    return sorted(result)


def independent_check(world, candidate, optimum):
    if not isinstance(candidate, dict) or set(candidate) != {"path"}:
        return False
    path = candidate["path"]
    if not isinstance(path, list) or not 2 <= len(path) <= len(world["nodes"]):
        return False
    if any(type(x) is not str or x not in world["nodes"] for x in path) or len(set(path)) != len(path):
        return False
    if (path[0], path[-1]) != (world["start"], world["goal"]):
        return False
    edges = {(a, b): c for a, b, c in world["edges"]}
    hops = list(pairwise(path))
    return all(h in edges for h in hops) and sum(edges[h] for h in hops) == optimum


def draw(rng):
    """Strongly connected planted cycle with independently weighted extra edges."""
    order = list(range(N))
    rng.shuffle(order)
    cycle = set(pairwise([*order, order[0]]))
    extras = [(a, b) for a in range(N) for b in range(N) if a != b and (a, b) not in cycle]
    pairs = sorted(cycle | set(rng.sample(extras, rng.randint(5, 10))))
    edges = [(a, b, rng.randint(1, 20)) for a, b in pairs]
    world = {"nodes": list(range(N)), "start": 0, "goal": N - 1, "edges": edges}
    paths = simple_paths(world)
    if len(paths) < 2:
        return None, "single_path"
    if paths[-1][0] == paths[0][0]:
        return None, "no_cost_contrast"
    if min(len(p) for c, p in paths if c == paths[0][0]) < 3:
        return None, "optimal_direct_edge"
    return world, "valid"


def make_task(world, rng, split):
    salt = f"{rng.getrandbits(48):012x}"
    names = {i: f"n{salt}_{i}" for i in world["nodes"]}
    nodes = list(names.values())
    rng.shuffle(nodes)
    edges = [[names[a], names[b], c] for a, b, c in world["edges"]]
    rng.shuffle(edges)
    public = {
        "nodes": nodes, "edges": edges, "start": names[world["start"]], "goal": names[world["goal"]],
    }
    paths = simple_paths(public)
    # Add a valid but nonminimal route. Pool construction remains private to the verifier.
    harder = {"path": list(next(p for c, p in paths if c > paths[0][0]))}
    pool = _pool(FAMILY, public, rng)
    if harder not in pool:
        pool.append(harder)
    rng.shuffle(pool)
    problem = sha256_json({"family": FAMILY, "input": public})
    task = {
        "schema_version": SCHEMA, "task_id": f"{FAMILY}:{problem[:20]}",
        "family": FAMILY, "generator_id": f"{GENERATOR_VERSION}/{FAMILY}/tf10_weighted_directed_v1",
        "lineage_id": f"lineage:{problem}", "split": split, "prompt": PROMPT, "input": public,
        "candidates": pool, "evidence_epoch": rng.randint(100, 999),
        "provenance": {
            "kind": "synthetic_environment", "source": "DataGoblin/rlt_gym/tf10",
            "generator_version": GENERATOR_VERSION, "rights": "project_generated",
        },
    }
    task["task_digest"] = sha256_json(task)
    validate_task(task)
    return task


def generate(n=96, denied_topologies=(), denied_problems=()):
    if type(n) is not int or not 4 <= n <= 128:
        raise ValueError("per-split quota must be 4..128")
    rng, surface = random.Random(SEED), random.Random(SURFACE_SEED)
    seen, denied = set(denied_topologies), set(denied_problems)
    tasks, rejected = [], Counter()
    for split in ("train", "calibration"):
        accepted = 0
        for _ in range(n * 256):
            if accepted == n:
                break
            world, reason = draw(rng)
            if world is None:
                rejected[f"{split}/{reason}"] += 1
                continue
            keys = canonical(world)
            group = group_id(keys[0])
            if group in seen:
                rejected[f"{split}/duplicate_topology"] += 1
                continue
            task = make_task(world, surface, split)
            if problem_digest(task) in denied:
                rejected[f"{split}/excluded_problem"] += 1
                continue
            if canonical(task["input"]) != keys:
                raise AssertionError("surface changed canonical keys")
            seen.add(group)
            tasks.append(task)
            accepted += 1
        if accepted != n:
            rejected[f"{split}/quota_shortfall"] = n - accepted
    return tasks, dict(rejected)


def audit(task):
    w = task["input"]
    paths = simple_paths(w)
    optimum = paths[0][0]
    ref = reference_answer(task)
    receipt = verify(task, ref)
    if not receipt["passed"] or not independent_check(w, ref, optimum):
        raise ValueError("native reference failed exhaustive shortest-path check")
    candidates = [*task["candidates"], {}, {"answer": "Use the supplied information."}]
    checks = [verify(task, candidate) for candidate in candidates]
    for candidate, result in zip(candidates, checks, strict=True):
        if result["passed"] is not independent_check(w, candidate, optimum):
            raise ValueError("native checker disagreement")
    if any(r["passed"] for r in checks[-2:]) or not any(r["passed"] for r in checks[:-2]):
        raise ValueError("negative or positive controls failed")
    min_hops = min(len(p) - 1 for _, p in paths)
    hop_paths = [(c, p) for c, p in paths if len(p) - 1 == min_hops]
    hop_optimal = sum(c == optimum for c, _ in hop_paths)
    lexical = min(hop_paths, key=lambda x: x[1])
    keys = canonical(w)
    return {
        "root": task["lineage_id"], "task_digest": task["task_digest"], "split": task["split"],
        "topology_id": group_id(keys[0]), "weighted_id": weight_id(keys[1]),
        "simple_paths": len(paths), "optimal_paths": sum(c == optimum for c, _ in paths),
        "optimum_cost": optimum, "min_hops": min_hops,
        "min_optimal_hops": min(len(p) - 1 for c, p in paths if c == optimum),
        "hop_control_pass": lexical[0] == optimum,
        "hop_control_regret": lexical[0] - optimum,
        "all_hop_paths_suboptimal": hop_optimal == 0,
        "candidate_checks": len(candidates), "reference": receipt, "candidate_receipts": checks,
    }


def weighted_coverage(pool, selected):
    if not selected:
        return None
    values = [
        min(sum(abs(a - b) for a, b in zip(r["weighted_key"], p["weighted_key"], strict=True)) for p in selected)
        for r in pool
    ]
    return {"mean_nearest_l1": str(Fraction(sum(values), len(values))), "worst_nearest_l1": max(values)}


def read_custody(path, expected):
    if not HASH.fullmatch(expected) or path.is_symlink() or sha256_file(path) != expected:
        raise ValueError("custody digest mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"schema", "problem_digests", "topology_ids"} or data["schema"] != "tf10.exclusions.v1":
        raise ValueError("invalid custody schema")
    for field in ("problem_digests", "topology_ids"):
        ids = data[field]
        if not isinstance(ids, list) or not all(isinstance(x, str) and HASH.fullmatch(x) for x in ids):
            raise ValueError("invalid exclusion key")
        if len(set(ids)) != len(ids):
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
        keys = canonical(task["input"])
        rows.append({
            **row, "topology_id": group_id(keys[0]), "topology_mask": keys[0][1],
            "weighted_key": keys[1][1], "weighted_id": weight_id(keys[1]),
        })
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "calibration"]
    groups = {
        split: {r["topology_id"] for r in audits if r["split"] == split}
        for split in ("train", "calibration")
    }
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
    baseline = {}
    for split in ("train", "calibration"):
        subset = [r for r in audits if r["split"] == split]
        baseline[split] = {
            "roots": len(subset), "hop_control_passes": sum(r["hop_control_pass"] for r in subset),
            "all_hop_paths_suboptimal": sum(r["all_hop_paths_suboptimal"] for r in subset),
            "hop_control_regret_sum": sum(r["hop_control_regret"] for r in subset),
            "multiple_optima": sum(r["optimal_paths"] > 1 for r in subset),
        }
    result = {
        "schema": "TF-10/v1", "scope": "routing-only synthetic development staging",
        "tokenizer": codec.identity, "context": CONTEXT, "epochs": EPOCHS,
        "presentation_cap": MAX_PRESENTATIONS, "seed": SEED, "requested_per_split": n,
        "tasks": dict(counts), "rejected": rejected, "overlength": dict(too_long),
        "distinct_topologies": len(groups["train"] | groups["calibration"]), "cross_split_topologies": overlap,
        "distinct_weighted_keys": len({r["weighted_id"] for r in audits}),
        "native_reference_passes": len(audits), "simple_path_checks": sum(r["simple_paths"] for r in audits),
        "candidate_predicate_agreements": sum(r["candidate_checks"] for r in audits),
        "hop_baseline": baseline,
        "eligible_train": len(train), "calibration_rows": len(dev), "matched_slots": len(uniform),
        "singleton_roots": singleton, "shared_roots": len(u & v), "different_roots_per_arm": len(u - v),
        "nonpadding_per_arm": EPOCHS * sum(r["nonpadding_tokens"] for r in uniform),
        "supervised_per_arm": EPOCHS * sum(r["response_tokens"] for r in uniform),
        "public_coverage": {"uniform": coverage(train, uniform), "novelty": coverage(train, novelty)},
        "weighted_coverage": {
            "uniform": weighted_coverage(train, uniform), "novelty": weighted_coverage(train, novelty),
        },
        "selector_distance_comparisons": work, "custody_manifest_sha256": custody_sha,
        "files": files, "source_sha256": {
            name: sha256_file(Path(__file__).parent / name)
            for name in ("tf10_routing.py", "tf09_topology.py", "tf08_budget.py", "tasks.py")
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
        codec, topologies, problems = ByteFixture(), set(), set()
    else:
        if any(x is None for x in supplied):
            p.error("pinned local tokenizer, EOS and topology custody required")
        codec = LocalTokenizer(a.tokenizer, a.tokenizer_sha256, a.eos_id)
        topologies, problems = read_custody(a.custody, a.custody_sha256)
    result = stage(codec, a.out, a.per_split, topologies, problems, a.custody_sha256)
    print("TF10_SUMMARY " + canonical_json(result))


if __name__ == "__main__":
    main()
