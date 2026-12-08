"""Finite reference checks for whole-tensor placement; no neural dependency."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import placement  # noqa: E402
import residency  # noqa: E402


def test_tiny_oracles():
    assert placement.self_test() == 378


def test_exact_static_full_fit():
    seq = residency.schedule(bits=4)
    capacity = sum(dict(seq).values())
    pins = placement.StaticPlanner(seq, 32).solve(capacity)
    result = placement.weight_replay(seq, 32, capacity, "exact_static", pins)
    assert len(pins) == len(dict(seq))
    assert result["weight_external"] == capacity == 531111936


def test_admission_bypasses_low_frequency_scan():
    seq = [("a", 2), ("b", 2), ("a", 2), ("c", 2)]
    lru = placement.weight_replay(seq, 4, 2, "lru")
    freq = placement.weight_replay(seq, 4, 2, "frequency_admit")
    assert lru["weight_external"] == 32
    assert freq["weight_external"] == 18
