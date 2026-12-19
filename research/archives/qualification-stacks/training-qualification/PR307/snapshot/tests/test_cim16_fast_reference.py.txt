"""Independent slow-reference parity for running-occupancy shadow."""
import random
import shutil
import sys
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import compiled_planner as cp  # noqa: E402
import fast_reference as fr  # noqa: E402
import native_transfer as nt  # noqa: E402


def test_exhaustive_reference():
    sizes = {0: 1, 1: 2, 2: 3}
    cases = 0
    for word in product(sizes, repeat=4):
        for caps in product(range(0, 7, 2), repeat=4):
            fast = fr.RunningLRU(sizes)
            old = ()
            for key, cap in zip(word, caps, strict=True):
                ref, cost = nt.lru_reference(old, (key,), sizes, cap)
                assert fast.step((key,), cap) == (ref, cost)
                assert fast.used == sum(sizes[k] for k in ref) <= cap
                old = ref
            cases += 1
    assert cases == 20736


def test_multi_request_and_empty():
    rng = random.Random(16016)
    for n in (1, 5, 16, 48, 384):
        sizes = {k: rng.randint(1, 128) for k in range(n)}
        fast = fr.RunningLRU(sizes)
        slow = fr.SlowLRU(sizes)
        for _ in range(128):
            requests = tuple(rng.randrange(n) for _ in range(rng.randrange(80)))
            cap = rng.randrange(sum(sizes.values()) + 1)
            assert fast.step(requests, cap) == slow.step(requests, cap)
            assert fast.used == sum(sizes[k] for k in fast.order) <= cap


def test_invalid_and_immutable_geometry():
    with pytest.raises(ValueError, match="sizes"):
        fr.RunningLRU({0: 0})
    sizes = {0: 4, 1: 7}
    fast = fr.RunningLRU(sizes)
    sizes[0] = 8
    assert fast.step((0,), 4) == ((0,), 4)
    with pytest.raises(ValueError, match="unknown tensor"):
        fast.step((1, 9), 0)
    with pytest.raises(ValueError, match="capacity"):
        fast.step((0,), -1)
    assert fast.order == (0,) and fast.used == 4
    assert fast.step((1,), 4) == ((0,), 7)
    assert fast.step((), 0) == ((), 0)
    assert fast.step(iter((0, 0)), 4) == ((0,), 4)


def test_real_payload_parity(tmp_path):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("local C toolchain unavailable")
    library = tmp_path / "planner.so"
    cp.build(library, cc)
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    events = nt.workload("mixed", 16001, seq)
    for kib in (64, 256):
        rows = {arm: cp.deterministic(fr.replay(events, backing, sizes, kib * 1024, 4096, arm, library, True))
                for arm in fr.ARMS}
        assert rows["slow_lru"] == rows["fast_lru"]
        assert rows["slow_compiled"] == rows["fast_compiled"] == rows["fast_python"]
        assert rows["fast_compiled"]["bytes"] <= rows["fast_lru"]["bytes"]
