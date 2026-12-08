"""Compiled placement parity and boundary tests; optional local C toolchain."""
import os
import random
import shutil
import sys
from itertools import product
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "training/aleph_next/cim_06_trace"
sys.path.insert(0, str(ROOT))

import compiled_planner as cp  # noqa: E402
import native_transfer as nt  # noqa: E402


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("local C toolchain unavailable")
    path = tmp_path_factory.mktemp("cim15") / "planner.so"
    cp.build(path, cc, sanitize=os.environ.get("CIM15_UBSAN") == "1")
    return path


def test_exhaustive(library):
    sizes = {0: 1, 1: 2, 2: 3}
    backing = {k: bytes([k + 1]) * n for k, n in sizes.items()}
    planner = cp.CompiledPlanner(library, sizes)
    count = 0
    for word in product(sizes, repeat=3):
        for caps in product((0, 2, 4), repeat=3):
            events = [((k,), 4 - cap) for k, cap in zip(word, caps, strict=True)]
            row = cp.replay(events, backing, sizes, 5, 1, planner.choose, audit=True)
            assert row["bytes"] <= row["reference"]
            count += 1
    assert count == 729


def test_random_multi_request(library):
    rng = random.Random(15015)
    for n in (1, 5, 16, 48):
        sizes = {k: rng.randint(1, 32) for k in range(n)}
        backing = {k: bytes([k + 1]) * s for k, s in sizes.items()}
        planner = cp.CompiledPlanner(library, sizes)
        for _ in range(16):
            events = [(tuple(rng.randrange(n) for _ in range(rng.randint(1, 30))), rng.randrange(65))
                      for _ in range(12)]
            cp.replay(events, backing, sizes, 65, 1, planner.choose, audit=True)


def test_input_validation(library):
    with pytest.raises(ValueError, match="dense tensor"):
        cp.CompiledPlanner(library, {1: 2})
    p = cp.CompiledPlanner(library, {0: 2, 1: 4})
    with pytest.raises(ValueError, match="geometry changed"):
        p.choose((), 4, 4, (0,), {0: 2, 1: 5}, 0, (), (0,), 2, [])
    with pytest.raises(ValueError, match="invalid request"):
        p.choose((), 4, 4, (2,), {0: 2, 1: 4}, 0, (), (), 2, [])
    with pytest.raises(ValueError, match="rejected transition: 1"):
        p.choose((0, 0), 4, 4, (0,), {0: 2, 1: 4}, 0, (), (0,), 2, [])
    with pytest.raises(ValueError, match="rejected transition: 2"):
        p.choose((), 4, 4, (0,), {0: 2, 1: 4}, 0, (), (0,), 0, [])


def test_full_geometry_exact_plans(library):
    sizes, seq = nt.geometry()
    backing = {k: bytes([k % 251]) * n for k, n in sizes.items()}
    planner = cp.CompiledPlanner(library, sizes)
    events = nt.workload("mixed", 15001, seq)
    for kib in (64, 128, 256, 384):
        cp.replay(events, backing, sizes, kib * 1024, 4096, planner.choose, audit=True)
