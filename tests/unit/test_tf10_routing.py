"""TF-10 directed topology, routing oracle and staging controls."""
import json
from collections import Counter
from copy import deepcopy
from itertools import permutations

import pytest

from datagoblin.hashing import sha256_file
from datagoblin.training_gym.rlt_gym.tf08_budget import ByteFixture, key
from datagoblin.training_gym.rlt_gym.tf10_routing import (
    audit,
    canonical,
    generate,
    group_id,
    independent_check,
    read_custody,
    simple_paths,
    stage,
)


def fixture():
    return {
        "nodes": ["a", "b", "c", "d"], "start": "a", "goal": "d",
        "edges": [["a", "d", 9], ["a", "b", 1], ["b", "d", 2], ["d", "c", 1], ["c", "a", 1]],
    }


def test_terminal_weighted_keys():
    w = fixture()
    expected = canonical(w)
    for order in permutations(w["nodes"]):
        mapping = dict(zip(w["nodes"], order, strict=True))
        renamed = {
            "nodes": list(reversed(order)), "start": mapping[w["start"]], "goal": mapping[w["goal"]],
            "edges": [[mapping[a], mapping[b], c] for a, b, c in reversed(w["edges"])],
        }
        assert canonical(renamed) == expected
    changed = deepcopy(w)
    changed["edges"][0][2] = 8
    assert canonical(changed)[0] == expected[0]
    assert canonical(changed)[1] != expected[1]
    changed["start"], changed["goal"] = changed["goal"], changed["start"]
    assert canonical(changed)[0] != expected[0]
    with pytest.raises(ValueError):
        canonical({**w, "edges": [*w["edges"], w["edges"][0]]})


def test_independent_weighted_oracle():
    w = fixture()
    paths = simple_paths(w)
    assert paths == [(3, ("a", "b", "d")), (9, ("a", "d"))]
    assert independent_check(w, {"path": ["a", "b", "d"]}, 3)
    assert not independent_check(w, {"path": ["a", "d"]}, 3)
    assert not independent_check(w, {"path": ["a", "d", "c", "a", "b", "d"]}, 3)
    assert not independent_check(w, {"path": [{}]}, 3)
    assert not independent_check(w, {}, 3)


def test_generation_and_exclusions():
    tasks, _ = generate(8)
    assert Counter(t["split"] for t in tasks) == {"train": 8, "calibration": 8}
    groups = {group_id(canonical(t["input"])[0]) for t in tasks}
    assert len(groups) == len(tasks) == 16
    for t in tasks:
        a = audit(t)
        assert a["reference"]["passed"] and a["simple_paths"] >= 2
        assert a["min_optimal_hops"] >= 2
        assert a["candidate_checks"] >= 6
        assert any(r["code"] == "nonminimal_route" for r in a["candidate_receipts"])
    denied = group_id(canonical(tasks[0]["input"])[0])
    next_tasks, _ = generate(8, denied_topologies=[denied])
    assert denied not in {group_id(canonical(t["input"])[0]) for t in next_tasks}


def test_stage_replay(tmp_path):
    a = stage(ByteFixture(), tmp_path / "a", 16)
    b = stage(ByteFixture(), tmp_path / "b", 16)
    assert a == b
    assert a["distinct_topologies"] == a["distinct_weighted_keys"] == 32
    assert a["cross_split_topologies"] == 0
    assert a["native_reference_passes"] == 32
    assert a["simple_path_checks"] >= 64
    assert not a["training_ready"] and not a["checkpoint_training_authorized"]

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
    with pytest.raises(FileExistsError):
        stage(ByteFixture(), tmp_path / "a", 16)


def test_custody(tmp_path):
    p = tmp_path / "deny.json"
    p.write_text(json.dumps({
        "schema": "tf10.exclusions.v1", "topology_ids": ["a" * 64], "problem_digests": ["b" * 64],
    }))
    assert read_custody(p, sha256_file(p)) == ({"a" * 64}, {"b" * 64})
    with pytest.raises(ValueError):
        read_custody(p, "c" * 64)
