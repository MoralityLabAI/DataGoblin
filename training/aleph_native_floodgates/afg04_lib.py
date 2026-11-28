"""AFG-04..08 primitives on the frozen native Direct-A decoder.

Everything here reuses the AFG-01 cache (native_cache) and the AFG-03
runner helpers; nothing modifies the target. Draft schedules generalize
the fixed 14-visit draft word, adapters get four matched initializations,
and the instrumented append reproduces Decoder.append bit for bit while
labelling regions for the profiler and exposing hidden states.
"""
from __future__ import annotations

import math
import random
import statistics
import time
from collections import Counter

import afg03_checkpoint as A
import native_cache as N
import torch
from torch import nn
from torch.nn import functional as F
from torch.profiler import record_function

# Answer-block readout family: d physical visits ending with block 13.
SCHEDULES = {
    2: (0, 13),
    4: (0, 1, 2, 13),
    6: (0, 1, 2, 3, 4, 13),
    8: (0, 1, 2, 3, 4, 5, 6, 13),
    12: (0, *range(1, 11), 13),
    14: N.DRAFT_WORD,
}
KV_MODES = ("first", "deep")
LRS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
INITS = ("identity", "random", "svd", "bpd")
INIT_NORM = 0.01   # matched ||delta W||_F / ||W||_F for the random, svd and bpd starts
CLIP = 1.0
HELDOUT_AT = (0, 32, 64)
MODULES = ("q", "v", "o")


def check_schedule(word):
    if (not word or word[0] != 0 or word[-1] != 13 or list(word) != sorted(set(word))
            or any(not 0 <= p <= 13 for p in word)):
        raise ValueError("draft schedule must ascend through distinct native blocks from 0 to 13")
    return tuple(word)


def kv_source(physical, mode):
    """Target visit whose committed K/V a draft block reads."""
    if physical == 0:
        return 0
    if 1 <= physical <= 10:
        return physical+(10 if mode == "deep" else 0)
    return physical+10


def draft(d, anchor, prefix, cache, adapter, k, word, mode):
    """Decoder.draft with an arbitrary schedule; identical math for N.DRAFT_WORD."""
    d.frozen()
    old = d.validate_cache(cache, prefix)
    if mode not in KV_MODES or type(k) is not int or not 1 <= k <= N.BLOCK:
        raise ValueError("invalid draft policy")
    if old+1+k > N.MAX_CONTEXT:
        raise ValueError("draft context cap")
    ids = d.ids([anchor])
    h = torch.cat((d.model.embed(ids).float(), adapter.mask[None, None].expand(1, k, -1)), dim=1)
    pos = torch.arange(old, old+1+k, device=d.device)[None]
    for physical in word:
        a = adapter.core[str(physical)] if 1 <= physical <= 10 else None
        h, _, _ = N.visit_block(d.model.blocks[physical], h, pos, cache.visits[kv_source(physical, mode)], d.dtype, a)
    return N.native.dense(N.native.norm(h[:, 1:], d.model.norm), d.model.embed.weight, d.dtype).float()


# ---------------------------------------------------------------- adapters

def module_weight(block, which):
    return {"q": block.q.weight, "v": block.v.weight, "o": block.o.weight}[which]


def make_adapter(d):
    """AFG-03 identity-compatible start: seeded mask and A, zero B."""
    torch.manual_seed(837)
    return N.DraftAdapter(d.model, 4).to(d.device)


_SVD = {}


def _svd(w, key):
    """SVD of a frozen weight, computed once per (block, module) and device."""
    k = (*key, str(w.device), tuple(w.shape))
    if k not in _SVD:
        u, _, vh = torch.linalg.svd(w, full_matrices=False)
        _SVD[k] = (u, vh)
    return _SVD[k]


def _set(lora, a, b):
    with torch.no_grad():
        lora.a.weight.copy_(a.to(lora.a.weight))
        lora.b.weight.copy_(b.to(lora.b.weight))


def _scaled(lora, a, b, target):
    norm = float((b @ a).norm())*lora.scale
    if not norm > 0 or not math.isfinite(norm):
        raise FloatingPointError("degenerate adapter initialization")
    return a, b*(target/norm)


def init_adapter(d, adapter, word, method, attribution=None):
    """Apply a matched start to the core blocks the schedule visits.

    identity: B = 0, so the drafter starts as the frozen model reading the mask.
    random:   Gaussian A and B, ||delta W||_F = INIT_NORM ||W||_F.
    svd:      top-r singular directions of W, same norm.
    bpd:      the r singular components of W with the largest first-order
              effect on the draft loss (|u_c^T G v_c|, G = dL/dW over train
              teacher streams), signed for descent, same norm.
    """
    if method not in INITS:
        raise ValueError("unknown initialization")
    if method == "identity":
        return {"method": method}
    if method == "bpd" and attribution is None:
        raise ValueError("bpd initialization needs gradient attribution")
    gen = torch.Generator(device="cpu").manual_seed(911)
    picked = {}
    for p in word:
        if not 1 <= p <= 10:
            continue
        block, ad = d.model.blocks[p], adapter.core[str(p)]
        for m in MODULES:
            lora, w = getattr(ad, m), module_weight(block, m).detach().float()
            r, target = lora.a.weight.shape[0], INIT_NORM*float(w.norm())
            if method == "random":
                a = torch.randn(lora.a.weight.shape, generator=gen).to(w)
                b = torch.randn(lora.b.weight.shape, generator=gen).to(w)
                _set(lora, *_scaled(lora, a, b, target))
                continue
            u, vh = _svd(w, (p, m))
            if method == "svd":
                idx = torch.arange(r, device=w.device)
                sign = torch.ones(r, device=w.device)
            else:
                g = attribution[(p, m)].float()
                score = ((u.T @ g) * vh).sum(-1)          # u_c^T G v_c for every component
                idx = torch.argsort(score.abs(), descending=True)[:r]
                sign = -torch.sign(score[idx])
                sign[sign == 0] = 1
                picked[f"{p}.{m}"] = [int(i) for i in idx.tolist()]
            a, b = vh[idx], u[:, idx]*sign
            _set(lora, *_scaled(lora, a, b, target))
    return {"method": method, "init_norm": INIT_NORM, "bpd_components": picked or None}


class _Delta(nn.Module):
    def __init__(self, shape, device):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(shape, device=device))

    def forward(self, x):
        return x.float() @ self.w.t()


class _DeltaBlock(nn.Module):
    def __init__(self, block, device):
        super().__init__()
        for m in MODULES:
            setattr(self, m, _Delta(tuple(module_weight(block, m).shape), device))


class _DeltaAdapter(nn.Module):
    def __init__(self, d, adapter, word):
        super().__init__()
        self.register_buffer("mask", adapter.mask.detach().clone())
        self.core = nn.ModuleDict({str(p): _DeltaBlock(d.model.blocks[p], d.device) for p in word if 1 <= p <= 10})


def bpd_attribution(d, bank, word, mode, adapter, draws):
    """Gradient of the draft cross-entropy w.r.t. a full-rank zero delta on every visited Q/V/O."""
    probe = _DeltaAdapter(d, adapter, word)
    if not len(probe.core):
        return {}                # a schedule with no core block has no LoRA to place
    for i, cut in draws:
        e = bank[i]
        cache = A.prefix_cache(d, e, cut)
        z = draft(d, e["seq"][cut-1], e["seq"][:cut-1], cache, probe, N.BLOCK, word, mode)
        y = torch.tensor(e["seq"][cut:cut+N.BLOCK], device=d.device, dtype=torch.long)
        (F.cross_entropy(z.reshape(-1, d.vocab), y)/len(draws)).backward()
    d.frozen()
    out = {(int(p), m): getattr(blk, m).w.grad.detach() for p, blk in probe.core.items() for m in MODULES}
    del probe
    return out


# ---------------------------------------------------------------- teacher forcing

@torch.no_grad()
def teacher_forced(d, adapter, bank, word, mode, k=N.BLOCK, timer=None, keep_cuts=False):
    """Draft every legal cut of held-out teacher streams; acceptance equals verified acceptance."""
    survival, ce, n, accepted = [0]*k, 0., 0, 0
    per_root, cuts = {}, []
    for e in bank:
        for cut in range(e["prompt_length"], len(e["seq"])-k+1):
            cache = A.prefix_cache(d, e, cut, timer)
            z = draft(d, e["seq"][cut-1], e["seq"][:cut-1], cache, adapter, k, word, mode)
            y = e["seq"][cut:cut+k]
            pred = z[0].argmax(-1).tolist()
            acc = next((j for j in range(k) if pred[j] != y[j]), k)
            for j in range(acc):
                survival[j] += 1
            ce += float(F.cross_entropy(z.reshape(-1, d.vocab), torch.tensor(y, device=d.device)))
            accepted += acc
            n += 1
            slot = per_root.setdefault(e["root"], [0, 0])
            slot[0] += acc
            slot[1] += 1
            if keep_cuts:
                cuts.append((e["root"], cut, acc))
    out = {"drafts": n, "mean_accepted": accepted/n, "mean_ce": ce/n, "survival": survival, "per_root": per_root}
    if keep_cuts:
        out["cuts"] = cuts
    return out


def loss_windows(losses):
    w = min(8, len(losses)//2)
    return (losses[:w], losses[-w:]) if w else ([], [])


def failed_fit(status, losses):
    """Nonfinite loss, or a mean loss over the last window not below the first (window min(8, n/2))."""
    first, last = loss_windows(losses)
    return status != "ok" or (bool(first) and statistics.fmean(last) >= statistics.fmean(first))


def fit(d, adapter, bank, heldout, word, mode, lr, steps, deadline):
    """AdamW with clipping on target-generated streams; loss per update, held-out acceptance at checkpoints."""
    before = N.tensor_hash(adapter)
    params = [p for p in adapter.parameters()]
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(438)
    draws, losses, norms, held, work, timer = [], [], [], {}, Counter(), Counter()
    status = "ok"
    start = time.monotonic()
    for step in range(steps+1):
        if step in HELDOUT_AT or step == steps:
            result = teacher_forced(d, adapter, heldout, word, mode, timer=timer)
            if step != steps:
                del result["per_root"]
            held[str(step)] = result
        if step == steps:
            break
        deadline.check()
        i = rng.randrange(len(bank))
        e = bank[i]
        cut = rng.randrange(e["prompt_length"], len(e["seq"])-N.BLOCK+1)
        cache = A.prefix_cache(d, e, cut, timer)
        z = draft(d, e["seq"][cut-1], e["seq"][:cut-1], cache, adapter, N.BLOCK, word, mode)
        y = torch.tensor(e["seq"][cut:cut+N.BLOCK], device=d.device, dtype=torch.long)
        loss = F.cross_entropy(z.reshape(-1, d.vocab), y)
        if not torch.isfinite(loss):
            status = "nonfinite_loss"
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, CLIP)
        opt.step()
        d.frozen()
        losses.append(float(loss.detach()))
        norms.append(float(norm))
        draws.append([i, cut])
        work["draft_train_token_block_visits"] += (N.BLOCK+1)*len(word)
        work["logical_prefix_kv_bytes"] += cache.bytes
    A.sync(d.device)
    adapter.eval().requires_grad_(False)
    first, last = loss_windows(losses)
    diverged = failed_fit(status, losses)
    return {"initial_hash": before, "weights_hash": N.tensor_hash(adapter), "lr": lr, "updates": len(losses),
            "status": status, "losses": losses, "grad_norms_preclip": norms, "draws_sha256": N.digest(draws),
            "loss_first_window_mean": statistics.fmean(first) if first else None,
            "loss_last_window_mean": statistics.fmean(last) if last else None,
            "failed_fit": diverged, "heldout": held, "work": dict(work)}, {
            "seconds": time.monotonic()-start, "host_to_device_seconds": timer["host_to_device_seconds"]}


# ---------------------------------------------------------------- decoding

class Policy:
    def __init__(self, name, kind, word=None, mode="deep", adapter=None):
        if kind not in ("serial", "repeat", "draft"):
            raise ValueError("policy kind")
        self.name, self.kind, self.word, self.mode, self.adapter = name, kind, word, mode, adapter


@torch.no_grad()
def decode(d, policy, k, w, n):
    tokens = list(w["ids"])
    _, cache = d.append(tokens[:-1])
    work = Counter()
    work["prefill_token_block_visits"] = (len(tokens)-1)*len(N.TARGET_WORD)
    work["peak_committed_kv_bytes"] = cache.bytes
    steps = []
    limit = len(tokens)+n
    while len(tokens) < limit:
        remaining = limit-len(tokens)
        if policy.kind == "serial":
            z, cache = d.append([tokens[-1]], cache)
            emitted = [int(z[0, -1].argmax())]
            tokens.extend(emitted)
            r = {"draft": [], "accepted_prefix": 0, "emitted": emitted, "discarded_positions": 0,
                 "target_block_token_visits": len(N.TARGET_WORD), "provisional_kv_bytes": cache.bytes,
                 "committed_kv_bytes": cache.bytes}
            draft_work = 0
        else:
            width = min(k, remaining)
            if policy.kind == "repeat":
                guesses = A.repeat(tokens, width)
                work["host_repeat_calls"] += 1
                draft_work = 0
            else:
                z = draft(d, tokens[-1], tokens[:-1], cache, policy.adapter, width, policy.word, policy.mode)
                guesses = z[0].argmax(-1).tolist()
                work["draft_calls"] += 1
                draft_work = (width+1)*len(policy.word)
            tokens, cache, r = d.verify(tokens, cache, guesses, remaining)
        r["draft_block_token_visits"] = draft_work
        steps.append(r)
        work["target_calls"] += 1
        work["target_token_block_visits"] += r["target_block_token_visits"]
        work["draft_token_block_visits"] += draft_work
        work["serialized_block_calls"] += len(N.TARGET_WORD)+(len(policy.word) if draft_work else 0)
        work["emitted_tokens"] += len(r["emitted"])
        work["draft_tokens"] += len(r["draft"])
        work["accepted_prefix"] += r["accepted_prefix"]
        work["discarded_positions"] += r["discarded_positions"]
        work["peak_provisional_kv_bytes"] = max(work["peak_provisional_kv_bytes"], r["provisional_kv_bytes"])
        work["peak_committed_kv_bytes"] = max(work["peak_committed_kv_bytes"], r["committed_kv_bytes"])
    if work["emitted_tokens"] != n or cache.tokens != tuple(tokens[:-1]):
        raise AssertionError("decode token or cache conservation")
    return {"root": w["root"], "group": w["group"], "policy": policy.name, "draft_length": k, "steps": steps,
            "output": tokens[len(w["ids"]):], "work": dict(work), "tariff": A.tariff(work)}


def evaluate(d, policy, k, rows, refs, n, deadline, *, timed=False):
    deadline.cool(f"{'development' if timed else 'calibration'}:{policy.name}:{k}")
    A.reset_peaks(d.device)
    A.sync(d.device)
    before = deadline.reading() if timed else None
    out, walls = [], []
    wall = time.perf_counter()
    for w in rows:
        deadline.check()
        if timed:
            A.sync(d.device)
        t = time.perf_counter()
        out.append(decode(d, policy, k, w, n))
        if timed:
            A.sync(d.device)
        walls.append(time.perf_counter()-t)
    A.sync(d.device)
    wall = time.perf_counter()-wall
    after = deadline.reading() if timed else None
    for r, w in zip(out, rows, strict=True):
        expected = refs[w["root"]][len(w["ids"]):]
        if r["root"] != w["root"] or r["output"] != expected:
            error = AssertionError(f"exact greedy mismatch: {policy.name}, {r['root']}")
            error.receipt = {"policy": policy.name, "draft_length": k, "root": w["root"], "output": r["output"],
                             "reference": expected, "first_divergence": A.first_divergence(r["output"], expected),
                             "steps": r["steps"]}
            raise error
        r["greedy_parity"] = True
    d.frozen()
    s = A.aggregate(out)
    timing = None
    if timed:
        timing = {"wall_seconds": wall, "row_wall_seconds": walls,
                  "tokens_per_second": s["work"]["emitted_tokens"]/wall, "memory": A.memory(d.device),
                  "gpu_before": before, "gpu_after": after,
                  "power_capped": bool((before or {}).get("power_capped") or (after or {}).get("power_capped"))}
    return s, out, timing


# ---------------------------------------------------------------- instrumented append

def visit_block_labelled(block, h, positions, past, dtype, label):
    """N.visit_block op for op, with cache and recurrent regions labelled for the profiler."""
    b, t, dm = h.shape
    with record_function(label):
        z = N.native.norm(h, block.n1)
        q = N.native.dense(z, block.q.weight, dtype)
        k = N.native.dense(z, block.kp.weight, dtype)
        v = N.native.dense(z, block.v.weight, dtype)
        q = N.native.rotary(q.view(b, t, block.h, block.k).transpose(1, 2), positions)
        k = N.native.rotary(k.view(b, t, block.kv, block.k).transpose(1, 2), positions)
        v = v.view(b, t, block.kv, block.k).transpose(1, 2)
    old = 0
    with record_function("cache.concat"):
        if past is not None:
            old = past.key.shape[-2]
            k = torch.cat((past.key, k), dim=-2)
            v = torch.cat((past.value, v), dim=-2)
    with record_function(label):
        keys = k.repeat_interleave(block.h//block.kv, dim=1)
        values = v.repeat_interleave(block.h//block.kv, dim=1)
        query_positions = torch.arange(old, old+t, device=h.device)
        key_positions = torch.arange(old+t, device=h.device)
        mask = key_positions[None, :] <= query_positions[:, None]
        scores = (q @ keys.transpose(-1, -2)).float() * (block.k**-.5)
        probs = torch.softmax(scores.masked_fill(~mask[None, None], float("-inf")), dim=-1).to(dtype)
        a = (probs @ values).transpose(1, 2).reshape(b, t, dm)
        h = h + N.native.dense(a, block.o.weight, dtype).float()
        z = N.native.norm(h, block.n2)
        g = F.silu(N.native.dense(z, block.gate.weight, dtype))
        u = N.native.dense(z, block.up.weight, dtype)
        h = h + N.native.dense(g*u, block.down.weight, dtype).float()
    return h, k, v


def region(visit):
    if visit == 0:
        return "visit.prelude"
    if visit <= 10:
        return "visit.core_pass1"
    if visit <= 20:
        return "visit.core_pass2"
    return "visit.coda"


@torch.no_grad()
def append_instrumented(d, tokens, cache=None, capture=()):
    """Decoder.append with labelled regions; returns hidden states after the visits in `capture`."""
    d.frozen()
    ids = d.ids(tokens)
    old = 0 if cache is None else d.validate_cache(cache)
    if old+len(tokens) > N.MAX_CONTEXT:
        raise ValueError("target context limit")
    pos = torch.arange(old, old+len(tokens), device=d.device)[None]
    with record_function("embed"):
        h = d.model.embed(ids).float()
    visits, hidden = [], {}
    for i, physical in enumerate(N.TARGET_WORD):
        past = None if cache is None else cache.visits[i]
        h, k, v = visit_block_labelled(d.model.blocks[physical], h, pos, past, d.dtype, region(i))
        visits.append(N.VisitKV(i, physical, k, v))
        if i in capture:
            hidden[i] = h
    with record_function("head"):
        z = N.native.dense(N.native.norm(h, d.model.norm), d.model.embed.weight, d.dtype).float()
    prefix = () if cache is None else cache.tokens
    out = N.Cache(d.owner, prefix+tuple(tokens), tuple(visits))
    with record_function("cache.validate"):
        d.validate_cache(out)
    return z, out, hidden


def check_instrumented(d, prompts):
    """The instrumented append must equal Decoder.append exactly (logits and every K/V)."""
    for ids in prompts:
        cut = max(1, len(ids)//2)
        z0, c0 = d.append(ids[:cut])
        z1, c1, _ = append_instrumented(d, ids[:cut])
        y0, c0 = d.append(ids[cut:], c0)
        y1, c1, _ = append_instrumented(d, ids[cut:], c1)
        if not (torch.equal(z0, z1) and torch.equal(y0, y1)) or any(
                not (torch.equal(a.key, b.key) and torch.equal(a.value, b.value))
                for a, b in zip(c0.visits, c1.visits, strict=True)):
            raise AssertionError("instrumented append differs from Decoder.append")
    return {"prompts": len(prompts), "bit_exact": True}


def check_draft_equivalence(d, bank, adapter):
    """The generalized draft with N.DRAFT_WORD must equal Decoder.draft exactly in both KV modes."""
    n = 0
    for e in bank[:2]:
        cut = e["prompt_length"]
        cache = A.prefix_cache(d, e, cut)
        for mode in KV_MODES:
            with torch.no_grad():
                a = d.draft(e["seq"][cut-1], e["seq"][:cut-1], cache, adapter, N.BLOCK, mode)
                b = draft(d, e["seq"][cut-1], e["seq"][:cut-1], cache, adapter, N.BLOCK, N.DRAFT_WORD, mode)
            if not torch.equal(a, b):
                raise AssertionError("generalized draft differs from Decoder.draft")
            n += 1
    return {"comparisons": n, "bit_exact": True}


# ---------------------------------------------------------------- per-call cost and profiling

def time_calls(d, fn, reps):
    out = []
    for _ in range(reps):
        A.sync(d.device)
        t = time.perf_counter()
        fn()
        A.sync(d.device)
        out.append(time.perf_counter()-t)
    return {"median_ms": statistics.median(out)*1e3, "min_ms": min(out)*1e3, "reps": reps}


@torch.no_grad()
def call_costs(d, entry, policies, reps=16):
    """Synchronized median cost per verifier call (by width), draft call (by schedule and k) and cache op."""
    cut = entry["prompt_length"]
    cache = A.prefix_cache(d, entry, cut)
    seq = entry["seq"]
    out = {"verify": {}, "draft": {}, "crop": None}
    for width in (1, 2, 3, 5):
        out["verify"][str(width)] = time_calls(d, lambda width=width: d.append(seq[cut-1:cut-1+width], cache), reps)
    for p in policies:
        for k in (1, 2, 4):
            out["draft"][f"{p.name}:{k}"] = time_calls(
                d, lambda p=p, k=k: draft(d, seq[cut-1], seq[:cut-1], cache, p.adapter, k, p.word, p.mode), reps)
    _, big = d.append(seq[cut-1:cut+4], cache)
    out["crop"] = time_calls(d, lambda: d.crop(big, len(big.tokens)-2), reps)
    return out


SYNC_NAMES = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy",
              "cudaMemcpyAsync")
LAUNCH_NAMES = ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx")
REGIONS = ("embed", "visit.prelude", "visit.core_pass1", "visit.core_pass2", "visit.coda", "head",
           "cache.concat", "cache.validate", "cache.crop", "draft", "host.decision")


def _enclosing(e):
    p = e.cpu_parent
    while p is not None:
        if p.name in REGIONS:
            return p.name
        p = p.cpu_parent
    return "other"


@torch.no_grad()
def profiled_decode(d, policy, k, w, n, ref):
    """One greedy decode with every operation in a labelled region; output must equal the reference."""
    tokens = list(w["ids"])
    _, cache, _ = append_instrumented(d, tokens[:-1])
    limit = len(tokens)+n
    while len(tokens) < limit:
        remaining = limit-len(tokens)
        if policy.kind == "serial":
            guesses = []
        else:
            width = min(k, remaining)
            if policy.kind == "repeat":
                with record_function("host.decision"):
                    guesses = A.repeat(tokens, width)
            else:
                with record_function("draft"):
                    z = draft(d, tokens[-1], tokens[:-1], cache, policy.adapter, width, policy.word, policy.mode)
                with record_function("host.decision"):
                    guesses = z[0].argmax(-1).tolist()
        z, provisional, _ = append_instrumented(d, [tokens[-1], *guesses], cache)
        with record_function("host.decision"):
            pred = z[0].argmax(-1).tolist()
            acc = 0
            while acc < len(guesses) and guesses[acc] == pred[acc]:
                acc += 1
            emitted = [*guesses[:acc], pred[acc]][:remaining]
        tokens = tokens+emitted
        if policy.kind == "serial":
            cache = provisional          # serial decoding commits the appended cache without a crop
        else:
            with record_function("cache.crop"):
                cache = d.crop(provisional, len(tokens)-1)
    if tokens[len(w["ids"]):] != ref:
        raise AssertionError(f"profiled decode mismatch: {policy.name}")
    return tokens


def profile(d, policies, ks, prompts, refs, n):
    """torch.profiler over labelled decodes: launches, host syncs, recurrent and cache regions per policy."""
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as torch_profile
    activities = [ProfilerActivity.CPU]
    cuda = d.device.type == "cuda"
    if cuda:
        activities.append(ProfilerActivity.CUDA)
    result = {}
    for p in policies:
        for w in prompts:
            profiled_decode(d, p, ks[p.name], w, n, refs[w["root"]][len(w["ids"]):])   # warm
        A.sync(d.device)
        with torch_profile(activities=activities) as prof:
            for w in prompts:
                profiled_decode(d, p, ks[p.name], w, n, refs[w["root"]][len(w["ids"]):])
            A.sync(d.device)
        regions = {r: Counter() for r in (*REGIONS, "other")}
        for e in prof.events():
            if e.name in REGIONS:
                regions[e.name]["cpu_us"] += e.cpu_time_total
                device = getattr(e, "device_time_total", None)
                regions[e.name]["device_us"] += device if device is not None else getattr(e, "cuda_time_total", 0)
                regions[e.name]["calls"] += 1
                continue
            where = _enclosing(e)
            if e.name in LAUNCH_NAMES:
                regions[where]["kernel_launches"] += 1
                regions[where]["launch_api_us"] += e.cpu_time_total
            elif any(e.name.startswith(s) for s in SYNC_NAMES):
                regions[where]["host_sync_calls"] += 1
                regions[where]["host_sync_us"] += e.cpu_time_total
            elif e.name.startswith("aten::") and e.cpu_parent is not None and e.cpu_parent.name in REGIONS:
                regions[where]["top_level_aten_ops"] += 1
        tokens = len(prompts)*n
        result[p.name] = {"draft_length": ks[p.name], "prompts": len(prompts), "tokens": tokens,
                          "cuda_activity": cuda,
                          "regions": {r: dict(c) for r, c in regions.items() if c}}
    return result


# ---------------------------------------------------------------- statistics

def cluster_bootstrap(units, stat, resamples=10000, seed=20261128):
    """Percentile 95% interval resampling source-document groups with replacement."""
    keys = sorted(units)
    rng = random.Random(seed)
    point = stat([units[k] for k in keys])
    draws = []
    for _ in range(resamples):
        sample = [units[keys[rng.randrange(len(keys))]] for _ in keys]
        try:
            draws.append(stat(sample))
        except ZeroDivisionError:
            continue
    draws.sort()
    lo = draws[int(0.025*(len(draws)-1))]
    hi = draws[int(0.975*(len(draws)-1))]
    return {"point": point, "lo95": lo, "hi95": hi, "groups": len(keys), "resamples": len(draws), "seed": seed}


def ratio(num, den):
    return lambda xs: sum(x[num] for x in xs)/sum(x[den] for x in xs)
