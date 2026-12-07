"""Incremental direct-A FP32 decode with visit-local KV and byte accounting."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from torch.nn import functional as F

from trace_direct_a import WORD, Ledger, digest, validate

ATOL = 2e-5


class VisitKV:
    """One cache per logical visit, including repeated visits to shared blocks."""

    def __init__(self, model, capacity):
        if type(capacity) is not int or not 1 <= capacity <= 128:
            raise ValueError("invalid KV capacity")
        self.capacity = capacity
        self.slots = []
        self.lengths = [0] * len(WORD)
        for physical in WORD:
            block = model.blocks[physical]
            shape = (1, block.kv, capacity, block.k)
            self.slots.append((torch.empty(shape, dtype=torch.float32, device="cpu"),
                               torch.empty(shape, dtype=torch.float32, device="cpu")))

    @property
    def reserved_bytes(self):
        return sum(x.numel() * x.element_size() for pair in self.slots for x in pair)

    def append(self, visit, start, k, v):
        if not 0 <= visit < len(WORD) or self.lengths[visit] != start:
            raise ValueError("invalid logical visit or KV position")
        keys, values = self.slots[visit]
        end = start + k.shape[2]
        if end > self.capacity or k.shape != v.shape or k.shape != keys[:, :, start:end].shape:
            raise ValueError("KV shape or capacity mismatch")
        keys[:, :, start:end].copy_(k)
        values[:, :, start:end].copy_(v)
        self.lengths[visit] = end
        return keys[:, :, :end], values[:, :, :end]


def block_step(runner, model, state, positions, start, visit, cache, ledger, token):
    physical = WORD[visit]
    block = model.blocks[physical]
    loop = int(visit >= 11)
    batch, count, width = state.shape

    def weight(name):
        p = getattr(block, name).weight
        ledger.weight(p, token, loop, f"block{physical}.{name}")
        return p

    weight("n1")
    z = runner.norm(state, block.n1)
    q = runner.rotary(runner.dense(z, weight("q"), torch.float32).view(
        batch, count, block.h, block.k).transpose(1, 2), positions)
    k = runner.rotary(runner.dense(z, weight("kp"), torch.float32).view(
        batch, count, block.kv, block.k).transpose(1, 2), positions)
    v = runner.dense(z, weight("v"), torch.float32).view(
        batch, count, block.kv, block.k).transpose(1, 2)
    k_all, v_all = cache.append(visit, start, k, v)
    ledger.event(token, loop, "kv", 2 * k.numel() * k.element_size(),
                 role="append", visit=visit, direction="write")
    ledger.event(token, loop, "kv", 2 * k_all.numel() * k_all.element_size(),
                 role="attention_compact", visit=visit, direction="read")
    k_expanded = k_all.repeat_interleave(block.h // block.kv, dim=1)
    v_expanded = v_all.repeat_interleave(block.h // block.kv, dim=1)
    allowed = torch.arange(start + count)[None, :] <= positions[0, :, None]
    scores = (q @ k_expanded.transpose(-1, -2)).float() * (block.k ** -0.5)
    probabilities = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
    attention = (probabilities @ v_expanded).transpose(1, 2).reshape(batch, count, width)
    state = state + runner.dense(attention, weight("o"), torch.float32).float()
    weight("n2")
    z = runner.norm(state, block.n2)
    gate = F.silu(runner.dense(z, weight("gate"), torch.float32))
    up = runner.dense(z, weight("up"), torch.float32)
    return state + runner.dense(gate * up, weight("down"), torch.float32).float()


@torch.no_grad()
def trace_cached(model, runner, prompt, steps, checkpoint_sha256):
    validate(model, runner)
    if (not isinstance(checkpoint_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None):
        raise ValueError("checkpoint SHA-256 required")
    if (type(steps) is not int or not 1 <= steps <= 32 or not prompt
            or len(prompt) + steps > 128
            or any(type(x) is not int or not 0 <= x < model.embed.num_embeddings for x in prompt)):
        raise ValueError("invalid bounded token sequence")
    ledger = Ledger(model)
    cache = VisitKV(model, len(prompt) + steps - 1)
    prefix = list(prompt)
    accepted, errors = [], []
    start = 0
    position_work = 0
    reference_positions = 0
    attention_pairs = 0
    reference_pairs = 0
    for token in range(steps):
        full = torch.tensor([prefix], dtype=torch.long)
        full_pos = torch.arange(len(prefix))[None]
        reference = runner.logits(model, full, full_pos, torch.zeros_like(full),
                                  torch.float32, remat=False)[0, -1]
        ids = full[:, start:]
        pos = full_pos[:, start:]
        count = ids.shape[1]
        position_work += count
        reference_positions += len(prefix)
        attention_pairs += count * len(prefix)
        reference_pairs += len(prefix)**2
        ledger.weight(model.embed.weight, token, 0, "embed_whole_table")
        h = model.embed(ids).float()
        ledger.activation(h, token, 0, "embed_output")
        for visit in range(len(WORD)):
            h = block_step(runner, model, h, pos, start, visit, cache, ledger, token)
            ledger.activation(h, token, int(visit >= 11), f"visit{visit}_output")
        ledger.weight(model.norm.weight, token, 1, "final_norm")
        ledger.weight(model.embed.weight, token, 1, "tied_head")
        actual = runner.dense(runner.norm(h[:, -1:], model.norm),
                              model.embed.weight, torch.float32).float()[0, -1]
        ledger.activation(actual, token, 1, "last_logits_output")
        error = float((actual - reference).abs().max())
        if (not torch.isfinite(actual).all() or not torch.isfinite(reference).all()
                or error > ATOL or int(actual.argmax()) != int(reference.argmax())):
            raise ValueError(f"cached logit or token parity failed: {error}")
        errors.append(error)
        start = len(prefix)
        value = int(actual.argmax())
        accepted.append(value)
        prefix.append(value)
        ledger.check(model)
    if cache.lengths != [start] * len(WORD):
        raise ValueError("incomplete KV visits")
    return dict(schema="CIM-TRACE-v1", stage="development", mode="single_stream_greedy_decode",
                checkpoint_sha256=checkpoint_sha256, output_tokens_sha256=digest(accepted),
                accepted_tokens=len(accepted), events=ledger.events,
                metadata=dict(model="aleph_direct_a", precision="fp32_cpu", schedule=list(WORD),
                              prompt_sha256=digest(prompt), prompt_tokens=len(prompt),
                              prefill_in_first_prediction=True, full_prefix_recompute=False,
                              max_abs_last_logit_error=max(errors), per_token_error=errors,
                              absolute_tolerance=ATOL, greedy_token_parity=True,
                              kv_cache="preallocated_compact_per_logical_visit",
                              kv_reserved_bytes=cache.reserved_bytes,
                              kv_scope="logical_compact_reads_and_append_writes",
                              activation_scope="boundary_outputs_only",
                              weight_scope="whole_parameter_storage_requests",
                              block_token_positions=position_work * len(WORD),
                              reference_block_token_positions=reference_positions * len(WORD),
                              attention_query_key_pairs_per_head=attention_pairs * len(WORD),
                              reference_attention_pairs_per_head=reference_pairs * len(WORD)))


def main():
    from run_cim06 import PIN, fixture, load_runner, native_model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-repo", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--prompt-ids", default="[1,2,3,4]")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--address-space-gib", type=int)
    p.add_argument("--cpu-seconds", type=int)
    a = p.parse_args()
    if a.checkpoint:
        import resource

        if (not a.checkpoint_sha256 or not a.address_space_gib or not a.cpu_seconds
                or a.address_space_gib < 1 or a.cpu_seconds < 1):
            p.error("native mode requires a local hash and positive CPU/address-space caps")
        limit = a.address_space_gib * 1024**3
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CPU, (a.cpu_seconds, a.cpu_seconds))
    if a.out.exists():
        p.error("refusing to overwrite existing trace")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner = load_runner(a.source_repo)
    if a.fixture:
        model, identity = fixture(runner)
    else:
        identity = a.checkpoint_sha256
        model = native_model(runner, a.checkpoint, identity)
    doc = trace_cached(model, runner, json.loads(a.prompt_ids), a.steps, identity)
    doc["metadata"].update(source_commit=PIN, fixture=a.fixture,
                           identity_kind="fixture_parameter_digest" if a.fixture else "checkpoint_file_sha256")
    with a.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(doc, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
