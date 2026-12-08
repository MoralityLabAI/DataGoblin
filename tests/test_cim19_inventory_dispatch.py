"""CIM-19 certified dispatch, exact plans and rejection-before-mutation."""
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import inventory_dispatch as inv  # noqa: E402


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("local C toolchain unavailable")
    path = tmp_path_factory.mktemp("cim19") / "planner.so"
    source = Path(inv.__file__).with_name("persistent_placement.c")
    subprocess.run([cc, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    str(source), "-o", str(path)], check=True)
    return path


def test_exhaustive_certified_traces(library):
    sizes = {0: 1, 1: 2, 2: 3}
    backing = {k: bytes([k + 1]) * n for k, n in sizes.items()}
    legal = tuple((k,) for k in sizes)
    cases = 0
    for word in product(legal, repeat=3):
        for kv in product(range(3), repeat=3):
            with inv.Runtime(backing, sizes, 9, 1, "dispatch", library, legal, 2) as r:
                assert r.direct and r.planner is None
                seen = set()
                for req, live in zip(word, kv, strict=True):
                    p = r.step(req, live, audit=True)
                    seen.update(req)
                    assert p.name == "actual_lru"
                    assert r.backend.transferred == sum(sizes[k] for k in seen)
                cases += 1
    assert cases == 729


def test_cold_load_repeated_and_empty(library):
    sizes = {0: 2, 1: 3, 2: 5}
    backing = {k: bytes([k]) * n for k, n in sizes.items()}
    legal = ((0, 1, 0), (2, 1, 2), ())
    with inv.Runtime(backing, sizes, 13, 1, "dispatch", library, legal, 2) as r:
        p = r.step(legal[0], 2, True)
        assert p.cost == 5 and p.end == (1, 0)
        p = r.step(legal[1], 0, True)
        assert p.cost == 5 and p.end == (0, 1, 2)
        p = r.step((), 2, True)
        assert p.cost == 0 and p.end == (0, 1, 2)
        assert r.backend.transferred == 10


def test_admission_contract(library):
    sizes = {0: 2, 1: 3, 2: 5}
    backing = {k: bytes([k]) * n for k, n in sizes.items()}
    legal = ((0, 1), (1, 0))
    with inv.Runtime(backing, sizes, 8, 1, "dispatch", library, legal, 2) as r:
        assert r.direct
        r.step(legal[0], 2, True)
        state = (r.backend.generation, r.backend.order, r.backend.transferred, r.shadow.order, r.reference)
        bad = (((2,), 0), ((1,), 0), ((False, 1), 0), ((1.0, 0), 0), (None, 0), ([1, 0], 0),
               (legal[1], 3), (legal[1], -1), (legal[1], None))
        for req, kv in bad:
            with pytest.raises(ValueError):
                r.step(req, kv)
            assert state == (r.backend.generation, r.backend.order, r.backend.transferred, r.shadow.order, r.reference)
        r.step(tuple([1, 0]), 0, True)
    with pytest.raises(ValueError, match="declared schedule"):
        inv.Envelope(sizes, ((True,),), 8, 1, 2)
    with pytest.raises(ValueError, match="descriptor count"):
        inv.Envelope(sizes, (), 8, 1, 2)
    assert not inv.Envelope(sizes, legal, 7, 1, 2).certified


def test_uncertified_uses_native(library):
    sizes = {0: 2, 1: 3, 2: 5}
    backing = {k: bytes([k]) * n for k, n in sizes.items()}
    legal = ((0, 1, 0), (2, 1), (1, 2, 0))
    events = [(legal[0], 0), (legal[1], 2), (legal[2], 1)]
    a, direct = inv.replay(events, backing, sizes, 8, 1, "dispatch", library, legal, 2, True)
    b, _ = inv.replay(events, backing, sizes, 8, 1, "persistent", library, legal, 2, True)
    assert not direct and inv.cp.deterministic(a) == inv.cp.deterministic(b)


def test_partial_transfer_quarantine(library):
    sizes = {0: 4}
    legal = ((0,),)
    with inv.Runtime({0: b"abcd"}, sizes, 6, 2, "dispatch", library, legal, 0) as r:
        with pytest.raises(OSError, match="partial transfer"):
            r.step(legal[0], 0, fail_after=2)
        assert r.failed and r.backend.poisoned and r.backend.transferred == 2
        assert not r.boundaries
        with pytest.raises(RuntimeError, match="unavailable"):
            r.step(legal[0], 0)


def test_static_declaration():
    sizes, seq = inv.nt.geometry()
    for regime, n in (("single", 1), ("mixed", 3)):
        legal, max_kv = inv.declaration(regime, seq)
        e = inv.Envelope(sizes, legal, 512 * 1024, 4096, max_kv)
        assert len(e.inventory) == 128 * n and e.inventory_bytes == 129666 * n
        assert e.max_kv == 22836 * n
        for seed in inv.SEEDS:
            for req, kv in inv.nt.workload(regime, seed, seq):
                e.check(req, kv)
