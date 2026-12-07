"""Development-only tests. A historical local source checkout is normally required."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from run_cim06 import SOURCES, build_runner, fixture, load_runner
from trace_direct_a import Ledger, trace


@pytest.fixture(scope="module")
def runner():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    excerpt = os.environ.get("CIM06_TEST_EXCERPT")
    if excerpt:
        # Test-only seam for a separately verified local source excerpt.
        text = Path(excerpt).read_text()
        return build_runner(dict.fromkeys(SOURCES, text))
    return load_runner(Path(os.environ.get("CIM06_SOURCE_REPO", ".")))


def test_parity_and_bridge_contract(runner):
    model, identity = fixture(runner)
    doc = trace(model, runner, [1, 2, 3, 4], 8, identity)
    events = doc["events"]
    assert doc["accepted_tokens"] == 8
    assert len(events) == 1960
    assert len({e["storage_id"] for e in events if e["kind"] == "weight"}) == 128
    assert doc["metadata"]["unique_weight_bytes"] == 225344
    assert sum(e["bytes"] for e in events if e["kind"] == "weight") == 3125760
    assert sum(e["bytes"] for e in events if e["kind"] == "activation") == 111360
    assert [e["order"] for e in events] == list(range(len(events)))
    assert [(e["token"], e["loop"]) for e in events] == sorted((e["token"], e["loop"]) for e in events)
    emb = [e["storage_id"] for e in events if e.get("role") in {"embed_whole_table", "tied_head"}]
    assert len(emb) == 16 and len(set(emb)) == 1
    assert trace(model, runner, [1, 2, 3, 4], 8, identity) == doc


def test_nonidentical_logits_rejected(runner):
    model, identity = fixture(runner)
    altered = SimpleNamespace(**vars(runner))
    altered.logits = lambda *a, **kw: runner.logits(*a, **kw) + 1
    with pytest.raises(ValueError, match="nonidentical"):
        trace(model, altered, [1], 1, identity)


def test_wrong_schedule_rejected(runner):
    model, identity = fixture(runner)
    altered = SimpleNamespace(**vars(runner))
    altered.schedule = lambda *_: [0, 1]
    with pytest.raises(ValueError, match="schedule"):
        trace(model, altered, [1], 1, identity)


def test_bf16_rejected(runner):
    model, identity = fixture(runner)
    with pytest.raises(ValueError, match="CPU FP32"):
        trace(model.bfloat16(), runner, [1], 1, identity)


def test_unaccounted_parameter_rejected(runner):
    model, identity = fixture(runner)
    model.extra = torch.nn.Parameter(torch.zeros(1))
    with pytest.raises(ValueError, match="unaccounted"):
        trace(model, runner, [1], 1, identity)


def test_mutation_rejected(runner):
    model, _ = fixture(runner)
    ledger = Ledger(model)
    with torch.no_grad():
        model.embed.weight.add_(1)
    with pytest.raises(ValueError, match="changed"):
        ledger.check(model)


def test_partial_storage_rejected():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight = torch.nn.Parameter(torch.ones(4, 2)[:2])
    with pytest.raises(ValueError, match="partial storage"):
        Ledger(model)


@pytest.mark.parametrize("prompt,steps,identity", [([], 1, "a" * 64), ([1], 33, "a" * 64), ([64], 1, "a" * 64),
                                                    ([1], 1, "unverified")])
def test_input_limits(runner, prompt, steps, identity):
    model, _ = fixture(runner)
    with pytest.raises(ValueError):
        trace(model, runner, prompt, steps, identity)


def test_full_geometry_meta(runner):
    # Meta tensors validate the full-size shape contract without allocating weights.
    with torch.device("meta"):
        model = runner.Aleph(width=2048, vocab=49152, heads=16, kv=4, core_ff=8960)
    assert sum(p.numel() for p in model.parameters()) == 999352320
    assert len(model.blocks) == 14
