"""FP32 CPU, direct-A full-prefix greedy trace for the pinned Aleph runner."""
from __future__ import annotations

import hashlib
import json
import re

import torch

WORD = (0, *range(1, 11), *range(1, 11), 11, 12, 13)
OPS = ("n1", "q", "kp", "v", "o", "n2", "gate", "up", "down")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


class Ledger:
    """Whole immutable tensor storage granules; no raw pointers leave this object."""

    def __init__(self, model):
        self.events = []
        self.storage = {}
        self.parameters = {}
        for param in model.parameters():
            if (param.device.type != "cpu" or param.dtype != torch.float32
                    or not param.is_contiguous() or param.storage_offset() != 0):
                raise ValueError("requires contiguous full CPU FP32 parameters")
            storage = param.untyped_storage()
            size = param.numel() * param.element_size()
            if storage.nbytes() != size or size == 0:
                raise ValueError("partial storage or empty parameter")
            key = storage.data_ptr()
            name, nbytes = self.storage.setdefault(key, (f"w{len(self.storage):04d}", size))
            if nbytes != size:
                raise ValueError("incompatible storage alias")
            self.parameters[id(param)] = (param, key, name, size, param._version)

    def event(self, token, loop, kind, size, **extra):
        self.events.append(dict(order=len(self.events), token=token, loop=loop,
                                kind=kind, bytes=size, **extra))

    def weight(self, param, token, loop, role):
        p, key, name, size, version = self.parameters[id(param)]
        if p._version != version or p.untyped_storage().data_ptr() != key:
            raise ValueError("weight mutation or storage replacement")
        self.event(token, loop, "weight", size, storage_id=name, role=role)

    def activation(self, state, token, loop, role):
        self.event(token, loop, "activation", state.numel() * state.element_size(), role=role)

    def check(self, model):
        if {id(p) for p in model.parameters()} != set(self.parameters):
            raise ValueError("parameter set changed")
        for p, key, _, size, version in self.parameters.values():
            if (p._version != version or p.untyped_storage().data_ptr() != key
                    or p.untyped_storage().nbytes() != size):
                raise ValueError("parameters changed")


def validate(model, runner):
    if any(m.training for m in model.modules()) or tuple(runner.schedule(2, 1)) != WORD:
        raise ValueError("requires eval mode and original direct-A schedule")
    if len(model.blocks) != 14:
        raise ValueError("requires fourteen physical blocks")
    known = [model.embed.weight, model.norm.weight]
    for block in model.blocks:
        known.extend(getattr(block, name).weight for name in OPS)
    if {id(p) for p in known} != {id(p) for p in model.parameters()} or list(model.buffers()):
        raise ValueError("unaccounted parameters or buffers")


@torch.no_grad()
def trace(model, runner, prompt, steps, checkpoint_sha256):
    """Compare ordinary and observed logits exactly on every generated token."""
    validate(model, runner)
    if (not isinstance(checkpoint_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None):
        raise ValueError("checkpoint SHA-256 required")
    if (type(steps) is not int or not 1 <= steps <= 32 or not prompt
            or len(prompt) + steps > 128
            or any(type(x) is not int or not 0 <= x < model.embed.num_embeddings for x in prompt)):
        raise ValueError("invalid bounded token sequence")
    ledger = Ledger(model)
    prefix = list(prompt)
    accepted = []
    for token in range(steps):
        ids = torch.tensor([prefix], dtype=torch.long)
        pos = torch.arange(ids.shape[1])[None]
        seg = torch.zeros_like(ids)
        expected = runner.logits(model, ids, pos, seg, torch.float32, remat=False)
        ledger.weight(model.embed.weight, token, 0, "embed_whole_table")
        h = model.embed(ids).float()
        ledger.activation(h, token, 0, "embed_output")
        mask = runner.sdpa_mask(seg)
        for visit, physical in enumerate(WORD):
            loop = int(visit >= 11)
            block = model.blocks[physical]
            for op in OPS:
                ledger.weight(getattr(block, op).weight, token, loop, f"block{physical}.{op}")
            h = runner.block_forward(block, h, pos, mask, torch.float32)
            ledger.activation(h, token, loop, f"visit{visit}_output")
        ledger.weight(model.norm.weight, token, 1, "final_norm")
        ledger.weight(model.embed.weight, token, 1, "tied_head")
        actual = runner.dense(runner.norm(h, model.norm), model.embed.weight, torch.float32).float()
        ledger.activation(actual, token, 1, "logits_output")
        if not torch.isfinite(actual).all() or not torch.equal(expected, actual):
            raise ValueError("nonfinite or nonidentical instrumented logits")
        value = int(actual[0, -1].argmax())
        prefix.append(value)
        accepted.append(value)
        ledger.check(model)
    return dict(schema="CIM-TRACE-v1", stage="development", mode="single_stream_greedy_decode",
                checkpoint_sha256=checkpoint_sha256, output_tokens_sha256=digest(accepted),
                accepted_tokens=len(accepted), events=ledger.events,
                metadata=dict(model="aleph_direct_a", precision="fp32_cpu", schedule=list(WORD),
                              prompt_sha256=digest(prompt), prompt_tokens=len(prompt),
                              logits_parity="exact", unique_weight_bytes=sum(x[1] for x in ledger.storage.values()),
                              prefill_in_first_prediction=True, full_prefix_recompute=True,
                              kv_cache="absent", activation_scope="boundary_outputs_only",
                              weight_scope="whole_parameter_storage_requests"))
