"""CPU-only synthetic tests for the next-1.15B intake control plane."""
import hashlib
import importlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[2] / "pre-train" / "data-sets" / "next-1150m"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_DIR))
    return tuple(importlib.import_module(name) for name in ("verify_custody", "intake", "collect_candidates", "dedup"))


def test_schedule(modules):
    custody, *_ = modules
    p = custody.PLAN
    assert len(p["shards"]) == 23
    assert sum(s["update_groups"] for s in p["shards"]) == 4387
    assert sum(s["positions"] for s in p["shards"]) == 1_150_025_728
    assert sum(s["positions"] for s in p["shards"][:3]) == 150_208_512
    for k, q in p["quota_positions"].items():
        assert sum(s["lane_targets"][k] for s in p["shards"]) == q
    for s in p["shards"]:
        assert sum(s["lane_targets"].values()) == s["positions"]
        assert s["positions"] == s["update_groups"] * 262144


def test_member_corruption(modules, tmp_path):
    custody, *_ = modules
    f = tmp_path / "shard_001.jsonl"
    raw = b'{"root":"a","token_ids":[1,2,3]}\n'
    f.write_bytes(raw)
    ledger = {"files": [{"path": f.name, "sha256": hashlib.sha256(raw).hexdigest(),
                         "bytes": len(raw)}], "file_count": 1, "total_bytes": len(raw)}
    (tmp_path / "MEMBERS.json").write_text(json.dumps(ledger))
    assert custody.verify_members(tmp_path) == [f]
    f.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        custody.verify_members(tmp_path)


def test_candidate_part_restart(modules, tmp_path):
    _, _, collect, _ = modules
    for _ in range(2):
        writer = collect.PartWriter(tmp_path)
        writer.write({"root": "fixture", "text": "example"})
        writer.close()
    assert len(list(tmp_path.glob("*.jsonl.done"))) == 1
    writer = collect.PartWriter(tmp_path)
    writer.write({"root": "fixture", "text": "changed"})
    with pytest.raises(ValueError):
        writer.close()


def test_no_root_reuse_and_hold(modules):
    _, intake, _, _ = modules
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(
            "CREATE TABLE roots(id INTEGER, root TEXT, lane TEXT);"
            "CREATE TABLE docs(root_id INTEGER, positions INTEGER);"
            "INSERT INTO roots VALUES (1,'one','code'),(2,'two','code'),(3,'other','general_anchor');"
            "INSERT INTO docs VALUES (1,40),(1,60),(2,20),(3,400);"
        )
        rows, total = intake.select_roots(con, "code", 20, {"one"})
        assert total == 20
        assert [r[1] for r in rows] == ["two"]
        with pytest.raises(ValueError, match="HOLD"):
            intake.select_roots(con, "code", 21, {"one"})
    finally:
        con.close()


def test_cross_root_window_count(modules):
    _, intake, _, dedup = modules
    rng = np.random.default_rng(17)
    a = rng.integers(1, 49152, size=4096, dtype=np.uint32)
    keys = intake.bytes_keys(dedup.window_keys(a))
    assert keys
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE windows(key BLOB PRIMARY KEY, root_id INTEGER)")
        con.executemany("INSERT INTO windows VALUES (?,?)", [(k, 1) for k in keys])
        assert intake.new_overlap(con, keys, 1) == 0
        assert intake.new_overlap(con, keys, 2) == len(keys)
    finally:
        con.close()


def test_rebalanced_schedule(modules):
    custody, *_ = modules
    p = custody.PLAN
    receipt = json.loads((MODULE_DIR / "curriculum-rebalance-receipt.json").read_text())
    assert p["schedule_revision"] == "metta20_reallocate90_v3"
    assert p["quota_positions"] == receipt["new_quota_positions"]
    assert p["quota_positions"]["metta_symbolic"] == 20_000_000
    assert p["quota_positions"]["frontier_reasoning"] == 240_000_000
    assert p["quota_positions"]["games_verified_synthetic"] == 100_000_000
    assert p["quota_positions"]["research_taste"] == 120_000_000
    expected = {
        "code": 15_000_000, "general_anchor": 20_069_504, "frontier_reasoning": 6_000_000,
        "metta_symbolic": 500_000, "research_taste": 4_000_000, "formal_math": 3_000_000,
        "games_verified_synthetic": 1_000_000, "native_research": 500_000,
    }
    assert all(shard["lane_targets"] == expected for shard in p["shards"][:3])
    assert sum(receipt["delta_positions"].values()) == 0
    assert len(receipt["tail_shard_deltas"]) == 20
    for lane, delta in receipt["delta_positions"].items():
        assert sum(x["delta_positions"][lane] for x in receipt["tail_shard_deltas"]) == delta
    assert all(sum(x["delta_positions"].values()) == 0 for x in receipt["tail_shard_deltas"])
    assert p["baseline"]["nominal_positions"] == 850_625_536
    assert p["geometry"]["nominal_stop"] == 2_000_651_264
    assert receipt["historical_custody"]["actual_current_run_metta_positions"] is None
    assert not receipt["training_ready"] and receipt["admitted_positions"] == 0
