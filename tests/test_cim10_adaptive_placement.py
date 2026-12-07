"""Causal schedule placement, eviction accounting and session isolation."""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import adaptive_placement as ap  # noqa: E402


def test_tiny_oracle_and_causal_prefix():
    assert ap.self_test() == 571


def test_capacity_shrink_charges_reload():
    sizes = {"a": 2, "b": 2}
    steps = [
        {"requests": [("a", 2), ("b", 2)], "kv_live": 0, "kv_read": 0, "kv_write": 0},
        {"requests": [("a", 2)], "kv_live": 2, "kv_read": 2, "kv_write": 2},
        {"requests": [("a", 2), ("b", 2)], "kv_live": 0, "kv_read": 0, "kv_write": 0},
    ]
    rows = ap.replay_trace(steps, 4, "current", Counter(), sizes)
    assert rows == [[4, 4, 0, 0, 0, 4], [0, 0, 0, 2, 0, 4], [2, 0, 2, 0, 0, 4]]
    summary = ap.summarise(rows)
    assert summary["external"] == summary["cold"] + summary["reload"] == 6
    streamed = ap.summarise(ap.replay_trace(steps, 4, "lru", Counter(), sizes, "stream"))
    assert streamed["external"] == 8
    assert streamed["kv"] == 4


def test_session_depth_and_kv_shape():
    for regime in ap.REGIMES:
        events = ap.workload(regime, 101)
        for event in events:
            per_position = (4 + 10 * event["depth"]) * 2048
            assert event["kv_read"] == event["prefix"] * per_position
            assert event["kv_write"] == event["append"] * per_position
            assert event["kv_live"] >= event["kv_read"]
            assert len(ap.requests(event["bank"], event["depth"])) == 3 + 9 * (4 + 10 * event["depth"])
