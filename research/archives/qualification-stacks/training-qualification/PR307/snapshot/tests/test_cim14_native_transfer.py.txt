"""Finite CPU transfer and fail-stop tests for CIM-14."""
import sys
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import native_transfer as nt  # noqa: E402


def test_exhaustive_zero_debt():
    sizes = {0: 1, 1: 2, 2: 3}
    backing = {k: bytes([k + 1]) * n for k, n in sizes.items()}
    count = 0
    for word in product(sizes, repeat=3):
        for caps in product((0, 2, 4), repeat=3):
            events = [((k,), 4 - cap) for k, cap in zip(word, caps, strict=True)]
            a = nt.replay(events, backing, sizes, 5, 1, "zero_debt")
            b = nt.replay(events, backing, sizes, 5, 1, "lru")
            assert a["bytes"] <= b["bytes"] == a["reference"]
            assert all(actual <= ref and used <= cap for actual, ref, used, cap, _ in a["boundaries"])
            count += 1
    assert count == 729


def test_stale_and_cancel_before_mutation():
    b = nt.CPUBackend({0: b"abcd"}, {0: 4}, 4, 2)
    p = nt.make_plan((), 4, 4, [0], b.sizes, b.generation, "lru")
    b.cancel()
    with pytest.raises(ValueError, match="stale plan"):
        b.execute(p)
    assert b.order == () and b.transferred == 0 and not b.poisoned
    p = replace(p, generation=b.generation)
    with pytest.raises(ValueError, match="invalid plan receipt"):
        b.execute(replace(p, cost=0))
    assert b.order == () and b.transferred == 0
    b.execute(p)
    assert b.order == (0,) and b.transferred == 4
    with pytest.raises(ValueError, match="stale plan"):
        b.execute(p)


def test_partial_copy_quarantines():
    b = nt.CPUBackend({0: b"abcd"}, {0: 4}, 4, 2)
    p = nt.make_plan((), 4, 4, [0], b.sizes, 0, "lru")
    with pytest.raises(OSError, match="partial transfer"):
        b.execute(p, fail_after=2)
    assert b.poisoned and b.transferred == 2 and b.order == ()
    with pytest.raises(RuntimeError, match="quarantined"):
        b.execute(p)


def test_bypass_payload_and_capacity():
    b = nt.CPUBackend({0: b"abcdefg", 1: b"xyz"}, {0: 7, 1: 3}, 3, 2)
    p = nt.make_plan((), 3, 3, [0, 1, 0, 1], b.sizes, 0, "lru")
    b.execute(p)
    assert b.transferred == 17 and b.order == (1,) and b.used == b.peak == 3
    assert bytes(b.scratch[:1]) == b"g"
    assert b.stats["copy_chunks"] == 10
    p = nt.make_plan(b.order, 3, 0, [1], b.sizes, b.generation, "fallback", ref_old=(1,))
    b.execute(p)
    assert b.order == () and b.used == 0 and b.transferred == 20


def test_invalid_backing_and_preflight():
    with pytest.raises(ValueError, match="immutable backing"):
        nt.CPUBackend({0: b"ab"}, {0: 3}, 3, 1)
    b = nt.CPUBackend({0: b"abcd"}, {0: 4}, 3, 2)
    p = nt.make_plan((), 3, 3, [0], b.sizes, 0, "lru")
    bad = replace(p, ops=(("cap", 3), ("load", 0)), end=(0,))
    with pytest.raises(ValueError, match="capacity"):
        b.execute(bad)
    assert b.transferred == 0 and b.order == () and not b.poisoned


def test_fallback_preserves_reference_order_and_shrinks():
    sizes = {0: 2, 1: 2, 2: 1}
    b = nt.CPUBackend({k: bytes([k]) * n for k, n in sizes.items()}, sizes, 5, 2)
    b.execute(nt.make_plan((), 5, 5, [2, 1, 0], sizes, 0, "lru"))
    p = nt.make_plan(b.order, 5, 2, [0, 1], sizes, b.generation, "fallback", ref_old=(0, 1))
    ref, cost = nt.lru_reference((0, 1), [0, 1], sizes, 2)
    assert p.cost == cost and p.end == ref
    b.execute(p)
    assert b.order == (1,) and b.used == 2


def test_prefix_invariance():
    sizes = {0: 2, 1: 3, 2: 4}
    backing = {k: bytes([k]) * n for k, n in sizes.items()}
    events = [((0, 1, 0), 0), ((2, 1), 2), ((0, 2, 0), 0)]
    full = nt.replay(events, backing, sizes, 8, 1, "zero_debt")
    short = nt.replay(events[:2], backing, sizes, 8, 1, "zero_debt")
    assert full["boundaries"][:2] == short["boundaries"]
