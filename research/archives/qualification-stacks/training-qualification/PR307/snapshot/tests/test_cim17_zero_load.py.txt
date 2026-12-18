"""Exact all-hit shortcut, fallback, and independent payload parity."""
import random
import shutil
import sys
from itertools import permutations, product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import compiled_planner as cp  # noqa: E402
import native_transfer as nt  # noqa: E402
import zero_load as zl  # noqa: E402


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("local C toolchain unavailable")
    path = tmp_path_factory.mktemp("cim17") / "planner.so"
    cp.build(path, cc)
    return path


def test_exhaustive_valid_boundaries(library):
    sizes = {0: 1, 1: 2, 2: 3}
    chooser = zl.ZeroLoadChooser(library, sizes)
    count = 0
    for length in range(4):
        for start in permutations(sizes, length):
            used = sum(sizes[k] for k in start)
            refs = [r for n in range(length + 1) for r in permutations(start, n)]
            for ref in refs:
                for requests in [(), *product(sizes, repeat=3)]:
                    for cap in range(7):
                        end, cost = nt.lru_reference(ref, requests, sizes, cap)
                        args = (start, used, cap, requests, sizes, 1, ref, end, cost, [requests])
                        plan = chooser.choose(*args)
                        assert plan == nt.choose_plan(*args)
                        count += 1
    assert count == 133 * (1 + 27) * 7
    assert chooser.hits > 0 and chooser.misses > 0


def test_shortcut_negative_guards(library):
    sizes = {0: 2, 1: 3, 2: 4}
    p = zl.ZeroLoadChooser(library, sizes)
    args = ((0, 1), 5, 5, (1, 0, 1), sizes, 0, (0,), (0, 1), 0, [])
    assert p.choose(*args) == nt.choose_plan(*args)
    assert p.hits == 1
    shrink = ((0, 1), 5, 3, (1,), sizes, 0, (0,), (1,), 3, [])
    assert p.choose(*shrink) == nt.choose_plan(*shrink)
    assert p.misses == 1
    with pytest.raises(ValueError, match="invalid request"):
        p.choose((0, 1), 5, 5, (9,), sizes, 0, (0,), (0,), 0, [])
    with pytest.raises(ValueError, match="invalid capacity"):
        p.choose((0, 1), 5, -1, (1,), sizes, 0, (0,), (), 0, [])
    with pytest.raises(ValueError, match="rejected transition"):
        p.choose((0, 0), 5, 5, (0,), sizes, 0, (0,), (0,), 0, [])
    assert p.hits == 1


def test_metadata_cache_bounded(library):
    sizes = {0: 2, 1: 3}
    p = zl.ZeroLoadChooser(library, sizes)
    for n in range(1, 70):
        requests = (0,) * n + (1,)
        args = ((0, 1), 5, 5, requests, sizes, 1, (0, 1), (0, 1), 0, [])
        assert p.choose(*args) == nt.choose_plan(*args)
        assert len(p.meta) <= 64
    assert p.hits == 69 and p.misses == 0


def test_payload_replay(library):
    rng = random.Random(17017)
    sizes = {k: rng.randrange(1, 64) for k in range(12)}
    backing = {k: bytes([k]) * n for k, n in sizes.items()}
    events = [(tuple(rng.randrange(12) for _ in range(rng.randrange(20))), rng.randrange(129)) for _ in range(128)]
    rows = {a: zl.replay(events, backing, sizes, 129, 1, a, library, True) for a in zl.ARMS}
    assert cp.deterministic(rows["specialized"][0]) == cp.deterministic(rows["compiled"][0])
    assert rows["specialized"][0]["bytes"] <= rows["lru"][0]["bytes"]
    assert rows["specialized"][1]["diagnostic"]["calls"] == rows["specialized"][1]["misses"]
