"""Bounded CPU incremental parity and independent KV accounting tests."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from run_cim06 import SOURCES, build_runner, fixture, load_runner
from trace_direct_a import WORD, trace
from trace_incremental import ATOL, VisitKV, trace_cached


@pytest.fixture(scope="module")
def runner():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    excerpt = os.environ.get("CIM06_TEST_EXCERPT")
    if excerpt:
        return build_runner(dict.fromkeys(SOURCES, Path(excerpt).read_text()))
    return load_runner(Path(os.environ.get("CIM06_SOURCE_REPO", ".")))


@pytest.mark.parametrize("prompt,steps", [
    ([1], 1), ([1, 2, 3, 4], 8), ([9, 8, 7, 6, 5, 4, 3, 2], 4),
    ([1, 2, 3, 4], 32), ([1] * 96, 32),
])
def test_parity_and_ledger(runner, prompt, steps):
    model, identity = fixture(runner)
    full = trace(model, runner, prompt, steps, identity)
    cached = trace_cached(model, runner, prompt, steps, identity)
    assert cached["output_tokens_sha256"] == full["output_tokens_sha256"]
    assert cached["metadata"]["max_abs_last_logit_error"] <= ATOL
    def weights(doc):
        return [(e["storage_id"], e["bytes"], e["loop"]) for e in doc["events"] if e["kind"] == "weight"]

    assert weights(cached) == weights(full)
    events = cached["events"]
    assert [e["order"] for e in events] == list(range(len(events)))
    assert [(e["token"], e["loop"]) for e in events] == sorted((e["token"], e["loop"]) for e in events)
    kv = [e for e in events if e["kind"] == "kv"]
    assert len(kv) == 2 * len(WORD) * steps
    # Independent closed form: 24 visits x 2 tensors x 1 KV head x 4 dims x 4 bytes.
    per_context = 24 * 2 * 1 * 4 * 4
    assert sum(e["bytes"] for e in kv if e["direction"] == "write") == per_context * (len(prompt) + steps - 1)
    expected_reads = per_context * sum(range(len(prompt), len(prompt) + steps))
    assert sum(e["bytes"] for e in kv if e["direction"] == "read") == expected_reads
    assert cached["metadata"]["kv_reserved_bytes"] == per_context * (len(prompt) + steps - 1)
    assert cached["metadata"]["block_token_positions"] == 24 * (len(prompt) + steps - 1)
    assert cached["metadata"]["reference_block_token_positions"] == 24 * sum(range(len(prompt), len(prompt) + steps))


def test_logical_visits_have_distinct_storage(runner):
    model, _ = fixture(runner)
    cache = VisitKV(model, 4)
    assert WORD[1] == WORD[11]
    assert len({x.data_ptr() for pair in cache.slots for x in pair}) == 48
    k, v = torch.ones(1, 1, 1, 4), torch.zeros(1, 1, 1, 4)
    cache.append(1, 0, k, v)
    cache.append(11, 0, 2 * k, 2 * v)
    assert torch.equal(cache.slots[1][0][:, :, :1], k)
    assert torch.equal(cache.slots[11][0][:, :, :1], 2 * k)
    with pytest.raises(ValueError, match="position"):
        cache.append(1, 0, k, v)
    with pytest.raises(ValueError, match="capacity"):
        cache.append(1, 1, k.repeat(1, 1, 4, 1), v.repeat(1, 1, 4, 1))


def test_bad_reference_rejected(runner):
    model, identity = fixture(runner)
    altered = SimpleNamespace(**vars(runner))
    altered.logits = lambda *a, **kw: runner.logits(*a, **kw) + 1
    with pytest.raises(ValueError, match="parity"):
        trace_cached(model, altered, [1], 1, identity)


@pytest.mark.parametrize("prompt,steps", [([], 1), ([1], 33), ([64], 1), ([1] * 128, 1)])
def test_bad_input(runner, prompt, steps):
    model, identity = fixture(runner)
    with pytest.raises(ValueError):
        trace_cached(model, runner, prompt, steps, identity)
