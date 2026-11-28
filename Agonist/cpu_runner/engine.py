"""CPU-only Aleph direct-recurrence inference. Requires torch >= 2.4, safetensors.

One physical weight arena, separate KV storage per logical visit. PyTorch's
native intra-op thread pool parallelizes GEMM; batch rows share each weight read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import tempfile
from statistics import median
from concurrent.futures import Future
from queue import Empty, Queue
from threading import Lock, Thread
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    width: int = 2048
    vocab: int = 49152
    heads: int = 16
    kv: int = 4
    core_ff: int = 8960
    context: int = 2048

    def __post_init__(self):
        if min(self.width, self.vocab, self.heads, self.kv, self.core_ff, self.context) < 1:
            raise ValueError("positive geometry required")
        if self.width % (2 * self.heads) or self.heads % self.kv or self.context > 2048:
            raise ValueError("invalid GQA geometry or unqualified context")


def schedule(reasoning: int = 2, answer: int = 1) -> tuple[int, ...]:
    if not 1 <= reasoning <= 16 or not 1 <= answer <= 6:
        raise ValueError("visit budget out of bounds")
    return (0, *tuple(range(1, 11)) * reasoning, *((11, 12) * answer), 13)


def rms(x, layer):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps) * layer.weight.float()


def linear(x, layer):
    if isinstance(layer, torch.ao.nn.quantized.dynamic.Linear):
        return layer(x.float())
    return F.linear(x.to(layer.weight.dtype), layer.weight)


def rotary_table(d, start, length):
    f = 10000.0 ** (-torch.arange(0, d, 2, dtype=torch.float32, device="cpu") / d)
    phase = torch.arange(start, start + length, dtype=torch.float32, device="cpu")[:, None] * f
    return phase.cos(), phase.sin()


def rope(x, table):
    c, s = (v.to(x.dtype) for v in table)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg, ff, device):
        super().__init__()
        d, k = cfg.width, cfg.width // cfg.heads
        self.h, self.kv, self.k = cfg.heads, cfg.kv, k
        self.n1, self.n2 = nn.RMSNorm(d, device=device), nn.RMSNorm(d, device=device)
        self.q = nn.Linear(d, d, bias=False, device=device)
        self.kp = nn.Linear(d, cfg.kv*k, bias=False, device=device)
        self.v = nn.Linear(d, cfg.kv*k, bias=False, device=device)
        self.o = nn.Linear(d, d, bias=False, device=device)
        self.up = nn.Linear(d, ff, bias=False, device=device)
        self.gate = nn.Linear(d, ff, bias=False, device=device)
        self.down = nn.Linear(ff, d, bias=False, device=device)

    def forward(self, x, start, table, cache=None):
        b, t, d = x.shape
        z = rms(x, self.n1)
        q = rope(linear(z, self.q).view(b,t,self.h,self.k).transpose(1,2), table)
        k = rope(linear(z, self.kp).view(b,t,self.kv,self.k).transpose(1,2), table)
        v = linear(z, self.v).view(b,t,self.kv,self.k).transpose(1,2)
        if cache is not None:
            ck, cv = cache
            end = start + t
            ck[:, :, start:end].copy_(k)
            cv[:, :, start:end].copy_(v)
            k, v = ck[:, :, :end], cv[:, :, :end]
        # Prefill starts at 0; decode has one query and may attend to all history.
        # Grouped heads share KV weights and storage; expand only transiently.
        if start:
            # Broadcast within each KV group instead of expanding all cached heads.
            qg = q.reshape(b, self.kv, self.h // self.kv, 1, self.k)
            scores = (qg @ k.unsqueeze(2).transpose(-1, -2)).float() * self.k**-0.5
            a = (scores.softmax(-1).to(v.dtype) @ v.unsqueeze(2)).reshape(b,self.h,1,self.k)
        else:
            k = k.repeat_interleave(self.h // self.kv, dim=1)
            v = v.repeat_interleave(self.h // self.kv, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + linear(a.transpose(1,2).reshape(b,t,d), self.o).float()
        z = rms(x, self.n2)
        return x + linear(F.silu(linear(z, self.gate))*linear(z, self.up), self.down).float()


class AlephCPU(nn.Module):
    def __init__(self, cfg=Config(), *, device="cpu"):
        super().__init__()
        if device not in ("cpu", "meta"):
            raise ValueError("CPU engine only")
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width, device=device)
        self.blocks = nn.ModuleList(Block(cfg, cfg.core_ff if 1 <= i <= 10 else 4*cfg.width, device) for i in range(14))
        self.norm = nn.RMSNorm(cfg.width, device=device)

    @classmethod
    def load(cls, path, sha256, *, cfg=Config(), dtype="fp32"):
        from safetensors.torch import load_file
        path = Path(path)
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha256.lower():
            raise ValueError("checkpoint digest mismatch")
        if dtype not in ("fp32", "bf16", "int8"):
            raise ValueError("unsupported weight precision")
        state = load_file(str(path), device="cpu")
        model = cls(cfg, device="meta")
        if any(v.dtype != torch.float32 for v in state.values()):
            raise ValueError("expected native FP32 export")
        model.load_state_dict(state, strict=True, assign=True)
        del state
        return model.prepare(dtype)

    def prepare(self, dtype):
        self.eval().requires_grad_(False)
        if dtype == "bf16":
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    module.to(dtype=torch.bfloat16)
        elif dtype == "int8":
            if torch.backends.quantized.engine not in ("x86", "fbgemm", "onednn", "qnnpack"):
                raise RuntimeError("no supported CPU quantized backend")
            torch.ao.quantization.quantize_dynamic(self.blocks, {nn.Linear}, dtype=torch.qint8, inplace=True)
        elif dtype != "fp32":
            raise ValueError("unsupported weight precision")
        self.precision = dtype
        return self

    @torch.inference_mode()
    def reference(self, ids, reasoning=2, answer=1):
        """Full causal recompute, all positions; intended as a parity oracle."""
        self.check_ids(ids)
        x = self.embed(ids).float()
        table = rotary_table(self.cfg.width // self.cfg.heads, 0, ids.shape[1])
        for p in schedule(reasoning, answer):
            x = self.blocks[p](x, 0, table)
        return F.linear(rms(x, self.norm).to(self.embed.weight.dtype), self.embed.weight).float()

    def check_ids(self, ids):
        if ids.device.type != "cpu" or ids.dtype != torch.long or ids.ndim != 2 or min(ids.shape) < 1:
            raise ValueError("expected nonempty CPU int64 [batch,time]")
        if ids.shape[1] > self.cfg.context or int(ids.min()) < 0 or int(ids.max()) >= self.cfg.vocab:
            raise ValueError("invalid token or context")
        if self.training or any(p.device.type != "cpu" for p in self.parameters()):
            raise ValueError("engine requires eval-mode CPU weights")

    def session(self, batch, capacity, reasoning=2, answer=1, cache_limit_bytes=2 << 30):
        return Session(self, batch, capacity, reasoning, answer, cache_limit_bytes)


class Session:
    """Lockstep microbatch. One owner; depth and row order fixed until replay."""
    def __init__(self, model, batch, capacity, reasoning, answer, cache_limit_bytes):
        if not 1 <= batch <= 64 or not 1 <= capacity <= model.cfg.context:
            raise ValueError("invalid batch or context capacity")
        self.model, self.batch, self.capacity = model, batch, capacity
        self.word = schedule(reasoning, answer)
        self.length, self.failed = 0, False
        cfg = model.cfg
        dtype = model.embed.weight.dtype
        shape = (batch, cfg.kv, capacity, cfg.width // cfg.heads)
        self.cache_bytes = 2 * len(self.word) * batch * cfg.kv * capacity * (cfg.width // cfg.heads) * model.embed.weight.element_size()
        if self.cache_bytes > cache_limit_bytes:
            raise MemoryError(f"KV reservation {self.cache_bytes} exceeds cap {cache_limit_bytes}")
        self.cache = [(torch.empty(shape, dtype=dtype, device="cpu"), torch.empty(shape, dtype=dtype, device="cpu")) for _ in self.word]

    @torch.inference_mode()
    def advance(self, ids):
        self.model.check_ids(ids)
        if self.failed or ids.shape[0] != self.batch or self.length + ids.shape[1] > self.capacity:
            raise ValueError("failed session, wrong batch or capacity exceeded")
        if self.length and ids.shape[1] != 1:
            raise ValueError("after prefill, submit one token per row")
        try:
            x = self.model.embed(ids).float()
            table = rotary_table(self.model.cfg.width // self.model.cfg.heads, self.length, ids.shape[1])
            for visit, physical in enumerate(self.word):
                x = self.model.blocks[physical](x, self.length, table, self.cache[visit])
            logits = F.linear(rms(x[:, -1], self.model.norm).to(self.model.embed.weight.dtype), self.model.embed.weight).float()
            self.length += ids.shape[1]
            return logits
        except BaseException:
            self.failed = True
            raise


@torch.inference_mode()
def generate_ids(model, ids, new_tokens, reasoning=2, answer=1, cache_limit_bytes=2 << 30):
    model.check_ids(ids)
    if not 1 <= new_tokens <= model.cfg.context - ids.shape[1]:
        raise ValueError("generation exceeds context")
    session = model.session(ids.shape[0], ids.shape[1] + new_tokens - 1, reasoning, answer, cache_limit_bytes)
    logits = session.advance(ids)
    result = []
    for j in range(new_tokens):
        token = logits.argmax(-1)
        result.append(token)
        if j+1 < new_tokens:
            logits = session.advance(token[:, None])
    return torch.stack(result, dim=1)


class ThreadedRunner:
    """Bounded request queue; one batching worker owns the shared CPU model.

    Native intra-op threads do the heavy lifting. Concurrent callers submit
    equal-length, equal-depth jobs which are coalesced for layer-major GEMMs.
    No per-layer Python thread pools, which would oversubscribe BLAS.
    """
    def __init__(self, model, *, max_batch=8, queue_size=64, wait_ms=3, cache_limit_bytes=2 << 30):
        if not 1 <= max_batch <= 64 or queue_size < 1 or not 0 <= wait_ms <= 100 or cache_limit_bytes < 1:
            raise ValueError("invalid runner limits")
        self.model, self.max_batch, self.wait = model, max_batch, wait_ms/1000
        self.cache_limit_bytes = cache_limit_bytes
        self.queue, self.lock, self.closed = Queue(queue_size), Lock(), False
        self.worker = Thread(target=self._run, name="aleph-cpu-batcher", daemon=False)
        self.worker.start()

    def submit(self, prompt, new_tokens, reasoning=2, answer=1):
        tokens = tuple(prompt)
        cfg = self.model.cfg
        if not tokens or any(type(t) is not int or not 0 <= t < cfg.vocab for t in tokens):
            raise ValueError("invalid prompt token IDs")
        if not 1 <= new_tokens <= cfg.context - len(tokens):
            raise ValueError("generation exceeds context")
        word = schedule(reasoning, answer)
        bytes_per = 2*len(word)*cfg.kv*(len(tokens)+new_tokens-1)*(cfg.width//cfg.heads)*self.model.embed.weight.element_size()
        if bytes_per > self.cache_limit_bytes:
            raise MemoryError("one request exceeds KV budget")
        future = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("runner closed")
            self.queue.put_nowait((tokens, new_tokens, reasoning, answer, bytes_per, future))
        return future

    def _run(self):
        torch.init_num_threads()
        while True:
            first = self.queue.get()
            if first is None:
                return
            items, stop = [first], False
            deadline = time.monotonic() + self.wait
            while len(items) < self.max_batch:
                try:
                    item = self.queue.get(timeout=max(0, deadline-time.monotonic()))
                except Empty:
                    break
                if item is None:
                    stop = True
                    break
                items.append(item)
            groups = {}
            for item in items:
                if item[-1].set_running_or_notify_cancel():
                    groups.setdefault((len(item[0]), *item[1:5]), []).append(item)
            for (_, n, r, s, bytes_per), group in groups.items():
                cap = min(self.max_batch, self.cache_limit_bytes // bytes_per)
                for i in range(0, len(group), cap):
                    jobs = group[i:i+cap]
                    try:
                        ids = torch.tensor([x[0] for x in jobs], dtype=torch.long, device="cpu")
                        out = generate_ids(self.model, ids, n, r, s, self.cache_limit_bytes).tolist()
                        for job, row in zip(jobs, out):
                            job[-1].set_result(row)
                    except Exception as exc:
                        for job in jobs:
                            job[-1].set_exception(exc)
            if stop:
                return

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.queue.put(None)
        self.worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def configure_threads(threads):
    if not 1 <= threads <= 256:
        raise ValueError("invalid thread count")
    torch.set_num_threads(threads)


def selftest():
    torch.manual_seed(137)
    cfg = Config(width=32, vocab=97, heads=4, kv=2, core_ff=70, context=32)
    model = AlephCPU(cfg).eval().requires_grad_(False)
    ids = torch.randint(0, cfg.vocab, (3, 9), device="cpu")
    errors = []
    for r, s in [(1,1), (2,1), (3,2)]:
        sess = model.session(3, 9, r, s)
        assert len({id(model.blocks[p]) for p in sess.word}) == 14
        assert len({k.data_ptr() for k, v in sess.cache}) == len(sess.word)
        for end in range(5, 10):
            z = sess.advance(ids[:, :5] if end == 5 else ids[:, end-1:end])
            ref = model.reference(ids[:, :end], r, s)[:, -1]
            torch.testing.assert_close(z, ref, atol=2e-5, rtol=2e-5)
            errors.append(float((z-ref).abs().max()))
        single = model.session(1, 9, r, s).advance(ids[:1])
        torch.testing.assert_close(z[:1], single, atol=2e-5, rtol=2e-5)
        try:
            sess.advance(ids[:, :1])
        except ValueError:
            pass
        else:
            raise AssertionError("capacity guard")
    try:
        model.session(3, 9, cache_limit_bytes=1)
    except MemoryError:
        pass
    else:
        raise AssertionError("KV cap guard")
    with ThreadedRunner(model, max_batch=4, wait_ms=10) as runner:
        jobs = [runner.submit(row.tolist(), 3, 2, 1) for row in ids]
        out = [j.result(timeout=30) for j in jobs]
    assert out == generate_ids(model, ids, 3).tolist()
    with tempfile.TemporaryDirectory() as tmp:
        from safetensors.torch import save_file
        path = Path(tmp) / "native.safetensors"
        save_file(model.state_dict(), str(path))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        restored = AlephCPU.load(path, digest, cfg=cfg)
        torch.testing.assert_close(restored.reference(ids), model.reference(ids), atol=0, rtol=0)
        try:
            AlephCPU.load(path, "0"*64, cfg=cfg)
        except ValueError:
            pass
        else:
            raise AssertionError("checkpoint hash guard")
    count = sum(p.numel() for p in AlephCPU(device="meta").parameters())
    assert count == 999_352_320
    return {"threaded_runner_parity": True, "checkpoint_roundtrip": True, "native_parameter_count": count,
            "max_abs_error": max(errors), "cache_parity_checks": len(errors), "physical_blocks": 14, "fixture_only": True}


def benchmark(model, batch, prompt, steps, r, s, seed=137, cache_limit_bytes=2 << 30):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, model.cfg.vocab, (batch, prompt), generator=gen, device="cpu")
    sess = model.session(batch, prompt + steps, r, s, cache_limit_bytes)
    t0 = time.perf_counter()
    z = sess.advance(ids)
    t1 = time.perf_counter()
    for _ in range(steps):
        z = sess.advance(z.argmax(-1)[:, None])
    t2 = time.perf_counter()
    return dict(batch=batch, prompt=prompt, steps=steps, threads=torch.get_num_threads(),
                logical_visits=len(sess.word), physical_blocks=14, cache_bytes=sess.cache_bytes,
                prefill_tps=batch*prompt/(t1-t0), aggregate_decode_tps=batch*steps/(t2-t1),
                per_row_decode_tps=steps/(t2-t1), dtype=str(model.embed.weight.dtype), precision=getattr(model, "precision", "fp32"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--dtype", choices=("fp32", "bf16", "int8"), default="fp32")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--prompt", type=int, default=16)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cache-limit-mib", type=int, default=2048)
    p.add_argument("--reasoning", type=int, default=2)
    p.add_argument("--answer", type=int, default=1)
    a = p.parse_args()
    configure_threads(a.threads)
    if a.selftest:
        print(json.dumps(selftest(), indent=2))
        return
    if min(a.prompt, a.steps, a.repeats, a.cache_limit_mib) < 1 or bool(a.checkpoint) == a.fixture:
        p.error("choose exactly one of --checkpoint or --fixture and positive token counts")
    if a.fixture:
        torch.manual_seed(137)
        model = AlephCPU(Config(width=256, vocab=1024, heads=8, kv=2, core_ff=1120)).prepare(a.dtype)
    else:
        if not a.sha256:
            p.error("checkpoint digest required")
        model = AlephCPU.load(a.checkpoint, a.sha256, dtype=a.dtype)
    args = (model, a.batch, a.prompt, a.steps, a.reasoning, a.answer)
    kwargs = {"cache_limit_bytes": a.cache_limit_mib << 20}
    benchmark(*args, **kwargs)  # warmup, excluded
    trials = [benchmark(*args, **kwargs) for _ in range(a.repeats)]
    result = dict(trials[0])
    for key in ("prefill_tps", "aggregate_decode_tps", "per_row_decode_tps"):
        result[key] = median(t[key] for t in trials)
    result.update(fixture_only=a.fixture, checkpoint_sha256=a.sha256 if not a.fixture else None,
                  repeats=a.repeats, decode_tps_trials=[t["aggregate_decode_tps"] for t in trials])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
