"""Persistent descriptor lifetime, transactional history and original-plan parity."""
import os
import random
import shutil
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import compiled_planner as cp  # noqa: E402
import native_transfer as nt  # noqa: E402
import persistent_planner as pp  # noqa: E402


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("local C toolchain unavailable")
    path = tmp_path_factory.mktemp("cim18") / "planner.so"
    pp.build(path, cc, sanitize=os.environ.get("CIM18_UBSAN") == "1")
    return path


def test_exhaustive(library):
    sizes = {0: 1, 1: 2, 2: 3}
    backing = {k: bytes([k + 1]) * n for k, n in sizes.items()}
    count = 0
    for word in product(sizes, repeat=3):
        for caps in product((0, 2, 4), repeat=3):
            events = [((k,), 4 - cap) for k, cap in zip(word, caps, strict=True)]
            row, _ = pp.replay(events, backing, sizes, 5, 1, "persistent", library, True)
            assert row["bytes"] <= row["reference"]
            count += 1
    assert count == 729


def test_commit_abort_and_rolling_window(library):
    sizes = {0: 2, 1: 3, 2: 5}
    with pp.PersistentPlanner(library, sizes) as p:
        a, b = p.register((0, 1, 0)), p.register((2,))
        assert p.register([0, 1, 0]) == a
        assert p.snapshot() == ((0, 2, 0, 0), (0, 0, 0))
        ticket, plan = p.prepare(a, (), 10, 10, 0, (), (1, 0), 5)
        assert plan == nt.choose_plan((), 10, 10, (0, 1, 0), sizes, 0, (), (1, 0), 5, [])
        assert p.snapshot() == ((0, 2, ticket, 0), (0, 0, 0))
        with pytest.raises(ValueError, match="pending"):
            p.prepare(b, (), 10, 10, 0, (), (2,), 5)
        with pytest.raises(ValueError, match="pending"):
            p.register((1,))
        assert p._finish(p._context, ticket + 1, 1) == 1
        assert p.snapshot() == ((0, 2, ticket, 0), (0, 0, 0))
        p.finish(ticket, False)
        assert p.snapshot() == ((0, 2, 0, 0), (0, 0, 0))
        with pytest.raises(ValueError, match="stale"):
            p.finish(ticket, True)
        history = []
        for i in range(20):
            sid, req = (a, (0, 1, 0)) if i % 3 else (b, (2,))
            t, plan = p.prepare(sid, (0, 1, 2), 10, 10, i, (0, 1, 2), (0, 1, 2), 0)
            assert t > ticket and plan.cost == 0
            assert plan == nt.choose_plan((0, 1, 2), 10, 10, req, sizes, i, (0, 1, 2), (0, 1, 2), 0, history)
            p.finish(t, True)
            history.append(req)
            want = Counter(k for r in history[-8:] for k in r)
            state, counts = p.snapshot()
            assert state == (i + 1, 2, 0, min(8, i + 1))
            assert counts == tuple(want[k] for k in sizes)
    with pytest.raises(RuntimeError, match="closed"):
        p.snapshot()


def test_descriptor_bounds_and_validation(library):
    with pp.PersistentPlanner(library, {0: 2, 1: 3}) as p:
        for i in range(64):
            assert p.register((0,) * i) == i
        assert p.register(()) == 0
        with pytest.raises(ValueError, match="registration rejected: 4"):
            p.register((1,))
        with pytest.raises(ValueError, match="invalid tensor"):
            p.register((True,))
        with pytest.raises(ValueError, match="invalid tensor"):
            p.register((2,))
        with pytest.raises(ValueError, match="invalid tensor"):
            p.register((0,) * (cp.MAX_REQUESTS + 1))
        with pytest.raises(ValueError, match="unknown descriptor"):
            p.prepare(64, (), 3, 3, 0, (), (), 0)
        with pytest.raises(ValueError, match="prepare rejected: 1"):
            p.prepare(1, (0, 0), 3, 3, 0, (), (0,), 2)
        with pytest.raises(ValueError, match="prepare rejected: 2"):
            p.prepare(1, (), 3, 3, 0, (), (0,), 0)
        assert p.snapshot() == ((0, 64, 0, 0), (0, 0))
        old_limit = p._limit
        p._limit = 0
        with pytest.raises(ValueError, match="prepare rejected: 3"):
            p.prepare(1, (0,), 3, 3, 0, (0,), (0,), 0)
        p._limit = old_limit
        assert p.snapshot() == ((0, 64, 0, 0), (0, 0))


def test_partial_copy_abort(library):
    sizes = {0: 4}
    backend = nt.CPUBackend({0: b"abcd"}, sizes, 4, 2)
    with pp.PersistentPlanner(library, sizes) as p:
        sid = p.register((0,))
        ticket, plan = p.prepare(sid, (), 4, 4, 0, (), (0,), 4)
        with pytest.raises(OSError, match="partial transfer"):
            backend.execute(plan, fail_after=2)
        p.finish(ticket, False)
        assert backend.poisoned and backend.transferred == 2
        assert p.snapshot() == ((0, 1, 0, 0), (0,))
        with pytest.raises(RuntimeError, match="quarantined"):
            backend.execute(plan)


def test_random_payload_and_prefix(library):
    rng = random.Random(18018)
    sizes = {k: rng.randrange(1, 64) for k in range(12)}
    backing = {k: bytes([k]) * n for k, n in sizes.items()}
    words = [tuple(rng.randrange(12) for _ in range(rng.randrange(20))) for _ in range(16)]
    events = [(rng.choice(words), rng.randrange(129)) for _ in range(128)]
    results = {a: pp.replay(events, backing, sizes, 129, 1, a, library, True) for a in pp.ARMS}
    assert all(cp.deterministic(results[a][0]) == cp.deterministic(results["persistent"][0]) for a in pp.ARMS[1:])
    assert results["persistent"][0]["bytes"] <= results["lru"][0]["bytes"]
    short, _ = pp.replay(events[:64], backing, sizes, 129, 1, "persistent", library, True)
    assert short["boundaries"] == results["persistent"][0]["boundaries"][:64]
