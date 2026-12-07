"""TF-09 topology custody and exact-budget controls."""
import json
import random
from collections import Counter
from itertools import combinations, permutations

import pytest

from datagoblin.hashing import sha256_file
from datagoblin.training_gym.rlt_gym.tf08_budget import ByteFixture, key
from datagoblin.training_gym.rlt_gym.tf09_topology import (
    audit,
    canonical_topology,
    choose,
    generate,
    independent_check,
    read_custody,
    stage,
    topology,
    topology_id,
)


def brute(edges):
    edge_set = {tuple(sorted(e)) for e in edges}
    return min(
        tuple(int(tuple(sorted((a, b))) in edge_set) for a, b in combinations(order, 2))
        for order in permutations(range(4))
    )


def test_exact_four_vertex_partition():
    edges = list(combinations(range(4), 2))
    classes = {}
    reverse = {}
    for mask in range(64):
        selected = [e for i, e in enumerate(edges) if mask & (1 << i)]
        a, b = canonical_topology(4, selected), brute(selected)
        assert classes.setdefault(a, b) == b
        assert reverse.setdefault(b, a) == a
    assert len(classes) == len(reverse) == 11


def test_relabel_and_hyperedge():
    edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    order = list(range(7))
    random.Random(8).shuffle(order)
    changed = [(order[b], order[a]) for a, b in reversed(edges)]
    assert canonical_topology(7, edges) == canonical_topology(7, changed)
    a = {"variables": ["a", "b", "c"], "different": [], "all_different": [["a", "b", "c"]]}
    b = {"variables": ["c", "a", "b"], "different": [["a", "b"], ["b", "c"], ["c", "a"]], "all_different": []}
    assert topology(a) == topology(b)
    with pytest.raises(ValueError):
        canonical_topology(7, [(0, 0)])


def test_generate_and_audit():
    tasks, rejected = generate(8)
    assert Counter(t["split"] for t in tasks) == {"train": 8, "calibration": 8}
    assert len({topology(t["input"]) for t in tasks}) == 16
    assert all(t["provenance"]["rights"] == "project_generated" for t in tasks)
    assert isinstance(rejected, dict)
    result = audit(tasks[0])
    assert result["solutions"] > 0
    assert result["candidate_checks"] == 6
    assert result["reference"]["passed"]
    assert not independent_check(tasks[0]["input"], {})
    deny = topology_id(topology(tasks[0]["input"]))
    again, _ = generate(8, denied_topologies=[deny])
    assert deny not in {topology_id(topology(t["input"])) for t in again}


def test_stage_and_replay(tmp_path):
    a = stage(ByteFixture(), tmp_path / "a", 16)
    b = stage(ByteFixture(), tmp_path / "b", 16)
    assert a == b
    assert a["distinct_topologies"] == 32 and a["cross_split_topologies"] == 0
    assert a["native_reference_passes"] == 32
    assert a["independent_assignment_checks"] == 32 * 3**7
    assert a["candidate_predicate_agreements"] == 192
    assert not a["training_ready"] and a["model_calls"] == 0
    def rows(name):
        return [json.loads(s) for s in (tmp_path / "a" / name).read_text().splitlines()]
    u, v = rows("uniform.candidates.jsonl"), rows("novelty.candidates.jsonl")
    dev = rows("calibration.public.jsonl")
    assert [key(r) for r in u] == [key(r) for r in v]
    assert not ({r["topology_id"] for r in [*u, *v]} & {r["topology_id"] for r in dev})
    assert all("target" not in r and "labels" not in r for r in dev)
    assert max(Counter(r["root"] for r in [*u, *v]).values(), default=0) * a["epochs"] <= 4
    for name, digest in a["files"].items():
        assert sha256_file(tmp_path / "a" / name) == digest
    with pytest.raises(ValueError):
        choose([*u, *u])
    with pytest.raises(FileExistsError):
        stage(ByteFixture(), tmp_path / "a", 16)


def test_custody(tmp_path):
    p = tmp_path / "deny.json"
    p.write_text(json.dumps({
        "schema": "tf09.exclusions.v1", "topology_ids": ["a" * 64], "problem_digests": ["b" * 64],
    }))
    assert read_custody(p, sha256_file(p)) == ({"a" * 64}, {"b" * 64})
    with pytest.raises(ValueError):
        read_custody(p, "c" * 64)
