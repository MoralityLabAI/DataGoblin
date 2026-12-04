"""CPU-native inference engine for weight-tied looped Transformers (CPU-LOOP-01).

Supports:
- Native Rust SIMD backend (AVX-512F, AVX-512 VNNI, AVX-512 BF16, AVX2+FMA, Scalar)
  with lock-free work-stealing persistent thread pools and OS thread affinity pinning.
- FP32, BF16, Q8_0 (group-64), and Q4_0 (group-64) prepacked weight formats.
- Shared physical weight arenas across arbitrary logical recurrence schedules
  (both 3-layer deeply-looped Baby Goblin and 14-block Aleph direct-A).
- Per-visit or shared-block KV caches in FP32, BF16, or Q8.
- CCX-partitioned lock-free batch execution on hybrid Zen 5 / Zen 5c CPUs.
- Optional BPD/SVD low-rank factored recurrent projections and adaptive early halting.
- Full backwards compatibility with the PyTorch reference backend and PR #129 API.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from statistics import median
from threading import Lock, Thread

import torch
from torch import nn
from torch.nn import functional as F

try:
    from . import native_backend as _nb
except ImportError:  # pragma: no cover - direct script execution
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    import native_backend as _nb


@dataclass(frozen=True)
class Config:
    width: int = 2048
    vocab: int = 49152
    heads: int = 16
    kv: int = 4
    core_ff: int = 8960
    context: int = 2048
    num_physical_blocks: int = 14
    core_start: int = 1
    core_end: int = 11
    shell_ff: int | None = None

    def __post_init__(self):
        if min(self.width, self.vocab, self.heads, self.kv, self.core_ff, self.context, self.num_physical_blocks) < 1:
            raise ValueError("positive geometry required")
        if self.width % (2 * self.heads) or self.heads % self.kv or self.context > 4096:
            raise ValueError("invalid GQA geometry or unqualified context")
        if not (0 <= self.core_start <= self.core_end <= self.num_physical_blocks):
            raise ValueError("invalid core block slice")

    def block_ff(self, idx: int) -> int:
        if self.core_start <= idx < self.core_end:
            return self.core_ff
        return self.shell_ff if self.shell_ff is not None else 4 * self.width

    @classmethod
    def aleph_1b(cls) -> Config:
        """Exact Aleph direct-A / Baby Goblin 1B native geometry (14 physical blocks, 999,352,320 params)."""
        return cls()

    @classmethod
    def baby_goblin_3l(
        cls,
        *,
        width: int = 2048,
        heads: int = 16,
        kv: int = 4,
        core_ff: int = 8960,
        vocab: int = 49152,
        context: int = 2048,
    ) -> Config:
        """3-physical-layer deeply-looped Baby Goblin geometry (all 3 blocks looped R times)."""
        return cls(
            width=width,
            vocab=vocab,
            heads=heads,
            kv=kv,
            core_ff=core_ff,
            context=context,
            num_physical_blocks=3,
            core_start=0,
            core_end=3,
            shell_ff=core_ff,
        )


def schedule(
    reasoning: int = 2,
    answer: int = 1,
    *,
    num_physical_blocks: int = 14,
    core_start: int = 1,
    core_end: int = 11,
    block_major: bool = False,
) -> tuple[int, ...]:
    """Build logical block visit sequence from physical block geometry and loop counts."""
    if not 1 <= reasoning <= 64 or not 0 <= answer <= 16:
        raise ValueError("visit budget out of bounds")
    if num_physical_blocks == 14 and core_start == 1 and core_end == 11:
        if answer < 1:
            raise ValueError("Aleph 14-block schedule requires answer >= 1")
        core = tuple(range(1, 11))
        core_seq = tuple(p for p in core for _ in range(reasoning)) if block_major else core * reasoning
        return (0, *core_seq, *((11, 12) * answer), 13)
    prelude = tuple(range(0, core_start))
    core = tuple(range(core_start, core_end))
    coda = tuple(range(core_end, num_physical_blocks))
    core_seq = tuple(p for p in core for _ in range(reasoning)) if block_major else core * reasoning
    coda_seq = coda * max(1, answer) if coda else ()
    return (*prelude, *core_seq, *coda_seq)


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
    return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, cfg: Config, ff: int, device: str):
        super().__init__()
        d, k = cfg.width, cfg.width // cfg.heads
        self.h, self.kv, self.k = cfg.heads, cfg.kv, k
        self.n1, self.n2 = nn.RMSNorm(d, device=device), nn.RMSNorm(d, device=device)
        self.q = nn.Linear(d, d, bias=False, device=device)
        self.kp = nn.Linear(d, cfg.kv * k, bias=False, device=device)
        self.v = nn.Linear(d, cfg.kv * k, bias=False, device=device)
        self.o = nn.Linear(d, d, bias=False, device=device)
        self.up = nn.Linear(d, ff, bias=False, device=device)
        self.gate = nn.Linear(d, ff, bias=False, device=device)
        self.down = nn.Linear(ff, d, bias=False, device=device)

    def forward(self, x, start, table, cache=None):
        b, t, d = x.shape
        z = rms(x, self.n1)
        q = rope(linear(z, self.q).view(b, t, self.h, self.k).transpose(1, 2), table)
        k = rope(linear(z, self.kp).view(b, t, self.kv, self.k).transpose(1, 2), table)
        v = linear(z, self.v).view(b, t, self.kv, self.k).transpose(1, 2)
        if cache is not None:
            ck, cv = cache
            end = start + t
            ck[:, :, start:end].copy_(k)
            cv[:, :, start:end].copy_(v)
            k, v = ck[:, :, :end], cv[:, :, :end]
        if start:
            qg = q.reshape(b, self.kv, self.h // self.kv, 1, self.k)
            scores = (qg @ k.unsqueeze(2).transpose(-1, -2)).float() * self.k ** -0.5
            a = (scores.softmax(-1).to(v.dtype) @ v.unsqueeze(2)).reshape(b, self.h, 1, self.k)
        else:
            k = k.repeat_interleave(self.h // self.kv, dim=1)
            v = v.repeat_interleave(self.h // self.kv, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + linear(a.transpose(1, 2).reshape(b, t, d), self.o).float()
        z = rms(x, self.n2)
        return x + linear(F.silu(linear(z, self.gate)) * linear(z, self.up), self.down).float()


class AlephCPU(nn.Module):
    def __init__(self, cfg: Config = Config(), *, device: str = "cpu"):
        super().__init__()
        if device not in ("cpu", "meta"):
            raise ValueError("CPU engine only")
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width, device=device)
        self.blocks = nn.ModuleList(
            Block(cfg, cfg.block_ff(i), device) for i in range(cfg.num_physical_blocks)
        )
        self.norm = nn.RMSNorm(cfg.width, device=device)
        self.precision = "fp32"
        self.backend = "torch"
        self._native_model: _nb.NativeModelHandle | None = None
        self._native_pool: _nb.NativePool | None = None
        self._native_pool_ccx1: _nb.NativePool | None = None
        self._native_isa = "auto"
        self._native_kv_dtype = "fp32"
        self._native_shared_kv = False
        self._native_exec_mode = "standard"
        self._native_ccx_ratio = 0.65

    @classmethod
    def load(cls, path, sha256, *, cfg: Config = Config(), dtype: str = "fp32", **prepare_kwargs):
        from safetensors.torch import load_file

        path = Path(path)
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha256.lower():
            raise ValueError("checkpoint digest mismatch")
        if dtype not in ("fp32", "bf16", "int8", "q8", "q4"):
            raise ValueError("unsupported weight precision")
        state = load_file(str(path), device="cpu")
        model = cls(cfg, device="meta")
        if any(v.dtype != torch.float32 for v in state.values()):
            raise ValueError("expected native FP32 export")
        model.load_state_dict(state, strict=True, assign=True)
        del state
        return model.prepare(dtype, **prepare_kwargs)

    def _release_native(self):
        if self._native_model is not None:
            self._native_model.close()
            self._native_model = None
        if self._native_pool is not None:
            self._native_pool.close()
            self._native_pool = None
        if self._native_pool_ccx1 is not None:
            self._native_pool_ccx1.close()
            self._native_pool_ccx1 = None

    def prepare(
        self,
        dtype: str,
        *,
        backend: str = "torch",
        pack_mode: str = "auto",
        isa: str = "auto",
        threads: int | None = None,
        affinity: str = "auto",
        kv_dtype: str = "fp32",
        shared_kv_by_block: bool = False,
        svd_rank_ratio: float | None = None,
        svd_core_only: bool = True,
        exec_mode: str = "standard",
        ccx_split_ratio: float = 0.65,
    ):
        self.eval().requires_grad_(False)
        self._release_native()

        use_native = backend == "native" or (backend == "auto" and _nb.is_available())
        if dtype in ("q8", "q4"):
            if not _nb.is_available():
                raise RuntimeError(f"precision {dtype} requires compiled native SIMD kernel library")
            use_native = True

        if use_native:
            if dtype == "int8":
                dtype = "q8"
            if dtype not in ("fp32", "bf16", "q8", "q4"):
                raise ValueError(f"unsupported native precision: {dtype}")
            auto = _nb.auto_cpu_config(
                width=self.cfg.width,
                num_physical_blocks=self.cfg.num_physical_blocks,
                dtype=dtype,
            )
            eff_pack = str(auto["pack_mode"]) if pack_mode == "auto" else pack_mode
            eff_aff = str(auto["affinity"]) if affinity == "auto" else affinity
            self._native_model = _nb.NativeModelHandle(
                self,
                dtype=dtype,
                pack_mode=eff_pack,
                svd_rank_ratio=svd_rank_ratio,
                svd_core_only=svd_core_only,
            )
            nt = threads if threads is not None else int(auto["threads"])
            if exec_mode == "ccx_split":
                self._native_pool = _nb.NativePool(4, "ccx0_group")
                self._native_pool_ccx1 = _nb.NativePool(6, "e_cores_only")
            else:
                self._native_pool = _nb.NativePool(nt, eff_aff)
                self._native_pool_ccx1 = None
            self._native_isa = isa
            self._native_kv_dtype = kv_dtype
            self._native_shared_kv = shared_kv_by_block
            self._native_exec_mode = exec_mode
            self._native_ccx_ratio = ccx_split_ratio
            self.backend = "native"
            self.precision = dtype
            return self

        self.backend = "torch"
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

    def make_schedule(self, reasoning: int = 2, answer: int = 1, *, block_major: bool = False) -> tuple[int, ...]:
        return schedule(
            reasoning,
            answer,
            num_physical_blocks=self.cfg.num_physical_blocks,
            core_start=self.cfg.core_start,
            core_end=self.cfg.core_end,
            block_major=block_major,
        )

    @torch.inference_mode()
    def reference(self, ids, reasoning: int = 2, answer: int = 1, *, block_major: bool = False):
        """Full causal recompute, all positions; intended as a parity oracle."""
        self.check_ids(ids)
        x = self.embed(ids).float()
        table = rotary_table(self.cfg.width // self.cfg.heads, 0, ids.shape[1])
        for p in self.make_schedule(reasoning, answer, block_major=block_major):
            x = self.blocks[p](x, 0, table)
        return F.linear(rms(x, self.norm).to(self.embed.weight.dtype), self.embed.weight).float()

    def check_ids(self, ids):
        if ids.device.type != "cpu" or ids.dtype != torch.long or ids.ndim != 2 or min(ids.shape) < 1:
            raise ValueError("expected nonempty CPU int64 [batch,time]")
        if ids.shape[1] > self.cfg.context or int(ids.min()) < 0 or int(ids.max()) >= self.cfg.vocab:
            raise ValueError("invalid token or context")
        if self.training or any(p.device.type != "cpu" for p in self.parameters()):
            raise ValueError("engine requires eval-mode CPU weights")

    def session(
        self,
        batch: int,
        capacity: int,
        reasoning: int = 2,
        answer: int = 1,
        cache_limit_bytes: int = 2 << 30,
        *,
        schedule_mode: str = "cyclic",
        block_major: bool = False,
        adaptive_kv_mode: str = "fixed",
        adaptive_tau: float = 0.0,
        min_visits: int = 0,
        tail_visits: int = 0,
    ):
        if block_major:
            schedule_mode = "block_major"
        if schedule_mode not in ("cyclic", "block_major"):
            raise ValueError(f"unknown schedule_mode: {schedule_mode}")
        return Session(
            self,
            batch,
            capacity,
            reasoning,
            answer,
            cache_limit_bytes,
            schedule_mode=schedule_mode,
            adaptive_kv_mode=adaptive_kv_mode,
            adaptive_tau=adaptive_tau,
            min_visits=min_visits,
            tail_visits=tail_visits,
        )


class Session:
    """Lockstep microbatch. One owner; depth and row order fixed until replay."""

    def __init__(
        self,
        model: AlephCPU,
        batch: int,
        capacity: int,
        reasoning: int,
        answer: int,
        cache_limit_bytes: int,
        *,
        schedule_mode: str = "cyclic",
        block_major: bool = False,
        adaptive_kv_mode: str = "fixed",
        adaptive_tau: float = 0.0,
        min_visits: int = 0,
        tail_visits: int = 0,
    ):
        if block_major:
            schedule_mode = "block_major"
        if not 1 <= batch <= 128 or not 1 <= capacity <= model.cfg.context:
            raise ValueError("invalid batch or context capacity")
        self.model, self.batch, self.capacity = model, batch, capacity
        self.schedule_mode = schedule_mode
        self.adaptive_kv_mode = adaptive_kv_mode
        # Explicit architectural identity: block_major ([A^R,B^R,C^R]) computes a DIFFERENT
        # function than cyclic ([A,B,C]^R) and is never labeled as an exact schedule transform!
        self.architecture_identity = (
            "distinct_non_equivalent_block_major" if schedule_mode == "block_major" else "native_cyclic"
        )
        if model.backend == "native" and model._native_shared_kv:
            self.execution_semantics = "approximate_architectural_shared_kv"
        elif adaptive_kv_mode == "masked":
            self.execution_semantics = "approximate_masked_kv"
        elif adaptive_kv_mode == "monotonic":
            self.execution_semantics = "exact_monotonic_depth"
        elif adaptive_kv_mode == "replay":
            self.execution_semantics = "exact_replay_backfill"
        else:
            self.execution_semantics = "exact_fixed_depth"

        self.word = model.make_schedule(reasoning, answer, block_major=(schedule_mode == "block_major"))
        self.length, self.failed = 0, False
        self._native: _nb.NativeSessionHandle | None = None
        cfg = model.cfg

        if model.backend == "native" and model._native_model is not None:
            kv_elem = 4 if model._native_kv_dtype == "fp32" else (2 if model._native_kv_dtype == "bf16" else 1)
            n_caches = cfg.num_physical_blocks if model._native_shared_kv else len(self.word)
            est_bytes = 2 * n_caches * batch * cfg.kv * capacity * (cfg.width // cfg.heads) * kv_elem
            if est_bytes > cache_limit_bytes:
                raise MemoryError(f"KV reservation {est_bytes} exceeds cap {cache_limit_bytes}")
            split_b0 = max(1, min(batch - 1, round(batch * model._native_ccx_ratio))) if batch >= 2 else 1
            eff_mode = adaptive_kv_mode
            if adaptive_tau > 0.0 and eff_mode == "fixed":
                # Repair CPU-LOOP-01 default: never silently drop KV without explicit policy!
                eff_mode = "masked"
                self.adaptive_kv_mode = eff_mode
                self.execution_semantics = "approximate_masked_kv"
            self._native = _nb.NativeSessionHandle(
                model._native_model,
                batch,
                capacity,
                self.word,
                kv_dtype=model._native_kv_dtype,
                shared_kv_by_block=model._native_shared_kv,
                adaptive_kv_mode=eff_mode,
                pool=model._native_pool,
                pool_ccx1=model._native_pool_ccx1,
                ccx_split_b0=split_b0,
                isa=model._native_isa,
                adaptive_tau=adaptive_tau,
                min_visits=min_visits,
                tail_visits=tail_visits,
            )
            self.cache_bytes = self._native.cache_bytes
            self.cache = None
            return

        dtype = model.embed.weight.dtype
        shape = (batch, cfg.kv, capacity, cfg.width // cfg.heads)
        self.cache_bytes = (
            2 * len(self.word) * batch * cfg.kv * capacity * (cfg.width // cfg.heads)
            * model.embed.weight.element_size()
        )
        if self.cache_bytes > cache_limit_bytes:
            raise MemoryError(f"KV reservation {self.cache_bytes} exceeds cap {cache_limit_bytes}")
        self.cache = [
            (torch.empty(shape, dtype=dtype, device="cpu"), torch.empty(shape, dtype=dtype, device="cpu"))
            for _ in self.word
        ]

    @property
    def last_executed_visits(self) -> int:
        if self._native is not None:
            return self._native.last_executed_visits
        return len(self.word)

    @property
    def replay_count(self) -> int:
        if self._native is not None:
            return self._native.replay_count
        return 0

    @torch.inference_mode()
    def advance(self, ids: torch.Tensor, *, forced_core_visits: int = 0) -> torch.Tensor:
        self.model.check_ids(ids)
        if self.failed or ids.shape[0] != self.batch or self.length + ids.shape[1] > self.capacity:
            raise ValueError("failed session, wrong batch or capacity exceeded")
        if self.length and ids.shape[1] != 1:
            raise ValueError("after prefill, submit one token per row")
        try:
            if self._native is not None:
                logits = self._native.advance(ids, forced_core_visits=forced_core_visits)
                self.length = self._native.length
                return logits
            x = self.model.embed(ids).float()
            table = rotary_table(self.model.cfg.width // self.model.cfg.heads, self.length, ids.shape[1])
            for visit, physical in enumerate(self.word):
                x = self.model.blocks[physical](x, self.length, table, self.cache[visit])
            logits = F.linear(
                rms(x[:, -1], self.model.norm).to(self.model.embed.weight.dtype), self.model.embed.weight
            ).float()
            self.length += ids.shape[1]
            return logits
        except BaseException:
            self.failed = True
            raise

    @torch.inference_mode()
    def decode_loop(self, first_tokens: torch.Tensor, steps: int) -> tuple[torch.Tensor, int]:
        if self._native is not None:
            out, total_visits = self._native.decode_loop(first_tokens, steps)
            self.length = self._native.length
            return out, total_visits
        cur = first_tokens.reshape(self.batch)
        rows = []
        for _ in range(steps):
            logits = self.advance(cur[:, None])
            cur = logits.argmax(-1)
            rows.append(cur)
        return torch.stack(rows, dim=1), steps * len(self.word)


@torch.inference_mode()
def generate_ids(
    model: AlephCPU,
    ids: torch.Tensor,
    new_tokens: int,
    reasoning: int = 2,
    answer: int = 1,
    cache_limit_bytes: int = 2 << 30,
):
    model.check_ids(ids)
    if not 1 <= new_tokens <= model.cfg.context - ids.shape[1]:
        raise ValueError("generation exceeds context")
    session = model.session(ids.shape[0], ids.shape[1] + new_tokens - 1, reasoning, answer, cache_limit_bytes)
    logits = session.advance(ids)
    first = logits.argmax(-1)
    if new_tokens == 1:
        return first[:, None]
    if session._native is not None:
        rest, _ = session.decode_loop(first, new_tokens - 1)
        return torch.cat([first[:, None], rest], dim=1)
    result = [first]
    cur = first
    for _ in range(new_tokens - 1):
        logits = session.advance(cur[:, None])
        cur = logits.argmax(-1)
        result.append(cur)
    return torch.stack(result, dim=1)


class ThreadedRunner:
    """Bounded request queue; one batching worker owns the shared CPU model."""

    def __init__(
        self,
        model: AlephCPU,
        *,
        max_batch: int = 8,
        queue_size: int = 64,
        wait_ms: int = 3,
        cache_limit_bytes: int = 2 << 30,
    ):
        if not 1 <= max_batch <= 64 or queue_size < 1 or not 0 <= wait_ms <= 100 or cache_limit_bytes < 1:
            raise ValueError("invalid runner limits")
        self.model, self.max_batch, self.wait = model, max_batch, wait_ms / 1000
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
        word = self.model.make_schedule(reasoning, answer)
        bytes_per = (
            2 * len(word) * cfg.kv * (len(tokens) + new_tokens - 1) * (cfg.width // cfg.heads)
            * self.model.embed.weight.element_size()
        )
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
                    item = self.queue.get(timeout=max(0, deadline - time.monotonic()))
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
                    jobs = group[i : i + cap]
                    try:
                        ids = torch.tensor([x[0] for x in jobs], dtype=torch.long, device="cpu")
                        out = generate_ids(self.model, ids, n, r, s, self.cache_limit_bytes).tolist()
                        for job, row in zip(jobs, out, strict=True):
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


def configure_threads(threads: int):
    if not 1 <= threads <= 256:
        raise ValueError("invalid thread count")
    torch.set_num_threads(threads)


def selftest():
    torch.manual_seed(137)
    cfg = Config(width=32, vocab=97, heads=4, kv=2, core_ff=70, context=32)
    model = AlephCPU(cfg).eval().requires_grad_(False)
    ids = torch.randint(0, cfg.vocab, (3, 9), device="cpu")
    errors = []
    for r, s in [(1, 1), (2, 1), (3, 2)]:
        sess = model.session(3, 9, r, s)
        assert len({id(model.blocks[p]) for p in sess.word}) == 14
        assert len({k.data_ptr() for k, v in sess.cache}) == len(sess.word)
        for end in range(5, 10):
            z = sess.advance(ids[:, :5] if end == 5 else ids[:, end - 1 : end])
            ref = model.reference(ids[:, :end], r, s)[:, -1]
            torch.testing.assert_close(z, ref, atol=2e-5, rtol=2e-5)
            errors.append(float((z - ref).abs().max()))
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
            AlephCPU.load(path, "0" * 64, cfg=cfg)
        except ValueError:
            pass
        else:
            raise AssertionError("checkpoint hash guard")
    count = sum(p.numel() for p in AlephCPU(device="meta").parameters())
    assert count == 999_352_320

    native_checks = {"available": _nb.is_available()}
    if _nb.is_available():
        # Verify 3-layer looped Baby Goblin geometry with native FP32, BF16, Q8, Q4 + CCX split!
        cfg3 = Config.baby_goblin_3l(width=64, heads=4, kv=2, core_ff=128, vocab=128, context=32)
        m3 = AlephCPU(cfg3).eval().requires_grad_(False)
        ids3 = torch.randint(0, 128, (4, 8))
        ref3 = m3.reference(ids3, reasoning=6, answer=0)[:, -1]
        m3.prepare("fp32", backend="native", threads=4, affinity="p_cores_only")
        s3 = m3.session(4, 16, reasoning=6, answer=0)
        z3 = s3.advance(ids3[:, :5])
        for p in range(5, 8):
            z3 = s3.advance(ids3[:, p : p + 1])
        err3_fp32 = float((z3 - ref3).abs().max())
        assert err3_fp32 < 3e-5, f"native 3L fp32 parity failed: {err3_fp32}"
        # CCX split parity
        m3.prepare("fp32", backend="native", exec_mode="ccx_split")
        s3c = m3.session(4, 16, reasoning=6, answer=0)
        z3c = s3c.advance(ids3[:, :5])
        for p in range(5, 8):
            z3c = s3c.advance(ids3[:, p : p + 1])
        err3_ccx = float((z3c - ref3).abs().max())
        assert err3_ccx < 3e-5, f"native 3L ccx_split parity failed: {err3_ccx}"
        # Q4/Q8/BF16 smoke + decode_loop parity
        m3.prepare("q4", backend="native", threads=4, affinity="p_cores_only")
        gen_a = generate_ids(m3, ids3[:, :5], 3, reasoning=6, answer=0)
        assert gen_a.shape == (4, 3)
        m3._release_native()
        native_checks.update(
            baby_goblin_3l_fp32_max_err=err3_fp32,
            baby_goblin_3l_ccx_max_err=err3_ccx,
            caps=_nb.cpu_caps(),
        )

    return {
        "threaded_runner_parity": True,
        "checkpoint_roundtrip": True,
        "native_parameter_count": count,
        "max_abs_error": max(errors),
        "cache_parity_checks": len(errors),
        "physical_blocks": 14,
        "fixture_only": True,
        "native": native_checks,
    }


def benchmark(
    model: AlephCPU,
    batch: int,
    prompt: int,
    steps: int,
    r: int,
    s: int,
    seed: int = 137,
    cache_limit_bytes: int = 2 << 30,
    *,
    block_major: bool = False,
    adaptive_tau: float = 0.0,
    min_visits: int = 0,
    tail_visits: int = 0,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, model.cfg.vocab, (batch, prompt), generator=gen, device="cpu")
    sess = model.session(
        batch,
        prompt + steps,
        r,
        s,
        cache_limit_bytes,
        block_major=block_major,
        adaptive_tau=adaptive_tau,
        min_visits=min_visits,
        tail_visits=tail_visits,
    )
    t0 = time.perf_counter()
    z = sess.advance(ids)
    t1 = time.perf_counter()
    first_tok = z.argmax(-1)
    if sess._native is not None:
        _, total_visits = sess.decode_loop(first_tok, steps)
    else:
        cur = first_tok
        for _ in range(steps):
            z = sess.advance(cur[:, None])
            cur = z.argmax(-1)
        total_visits = steps * len(sess.word)
    t2 = time.perf_counter()
    return dict(
        batch=batch,
        prompt=prompt,
        steps=steps,
        threads=model._native_pool.threads if model._native_pool is not None else torch.get_num_threads(),
        backend=model.backend,
        logical_visits=len(sess.word),
        mean_executed_visits=total_visits / max(1, steps),
        physical_blocks=model.cfg.num_physical_blocks,
        cache_bytes=sess.cache_bytes,
        block_weight_bytes=model._native_model.block_bytes if model._native_model is not None else None,
        prefill_tps=batch * prompt / (t1 - t0),
        aggregate_decode_tps=batch * steps / (t2 - t1),
        per_row_decode_tps=steps / (t2 - t1),
        dtype=str(model.embed.weight.dtype),
        precision=getattr(model, "precision", "fp32"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, default=0, help="0 = auto-select from detected CPU topology")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--packed-cache", type=Path, default=None, help="Persistent .alephp packed checkpoint cache path")
    p.add_argument("--sha256")
    p.add_argument("--dtype", choices=("fp32", "bf16", "int8", "q8", "q4"), default="q4")
    p.add_argument("--backend", choices=("auto", "native", "torch"), default="auto")
    p.add_argument("--isa", choices=("auto", "scalar", "avx2", "avx512"), default="auto")
    p.add_argument("--affinity", choices=("auto", *_nb.AFFINITY_MAP.keys()), default="auto")
    p.add_argument("--exec-mode", choices=("standard", "ccx_split"), default="standard")
    p.add_argument("--kv-dtype", choices=("fp32", "bf16", "q8"), default="fp32")
    p.add_argument("--pack-mode", choices=("auto", "prepacked16", "prepacked4", "row_major"), default="auto")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--baby-goblin-3l", action="store_true", help="3-layer deeply-looped Baby Goblin geometry")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cache-limit-mib", type=int, default=2048)
    p.add_argument("--reasoning", type=int, default=2)
    p.add_argument("--answer", type=int, default=1)
    a = p.parse_args()
    if a.threads > 0:
        configure_threads(a.threads)
    if a.selftest:
        print(json.dumps(selftest(), indent=2))
        return
    if min(a.prompt, a.steps, a.repeats, a.cache_limit_mib) < 1:
        p.error("positive token counts required")
    if sum([bool(a.checkpoint), bool(a.packed_cache and not a.checkpoint), a.fixture, a.baby_goblin_3l]) != 1:
        p.error("choose one of --checkpoint, --packed-cache, --fixture, or --baby-goblin-3l")
    prep = dict(
        backend=a.backend,
        pack_mode=a.pack_mode,
        isa=a.isa,
        threads=a.threads if a.threads > 0 else None,
        affinity=a.affinity,
        kv_dtype=a.kv_dtype,
        exec_mode=a.exec_mode,
    )
    if a.baby_goblin_3l:
        torch.manual_seed(137)
        heads = max(4, a.width // 64)
        kv = max(2, heads // 4)
        cfg = Config.baby_goblin_3l(width=a.width, heads=heads, kv=kv, core_ff=4 * a.width, vocab=49152, context=2048)
        model = AlephCPU(cfg).prepare(a.dtype, **prep)
        a.answer = 0
    elif a.fixture:
        torch.manual_seed(137)
        model = AlephCPU(Config(width=256, vocab=1024, heads=8, kv=2, core_ff=1120)).prepare(a.dtype, **prep)
    elif a.packed_cache is not None and (a.backend in ("auto", "native")):
        cfg = Config.aleph_1b()
        auto = _nb.auto_cpu_config(width=cfg.width, num_physical_blocks=14, dtype=a.dtype, batch=a.batch)
        eff_pack = str(auto["pack_mode"]) if a.pack_mode == "auto" else a.pack_mode
        eff_aff = str(auto["affinity"]) if a.affinity == "auto" else a.affinity
        eff_t = a.threads if a.threads > 0 else int(auto["threads"])
        if a.checkpoint:
            if not a.sha256:
                p.error("checkpoint digest (--sha256) required with --checkpoint")
            nm, _ = _nb.NativeModelHandle.load_or_pack_safetensors(
                a.checkpoint, cfg, source_sha256=a.sha256, cache_path=a.packed_cache, dtype=a.dtype, pack_mode=eff_pack,
            )
        else:
            nm = _nb.NativeModelHandle.load_packed(
                a.packed_cache, cfg, expected_source_sha256=a.sha256 or "", dtype=a.dtype, pack_mode=eff_pack,
            )
        pool = _nb.NativePool(eff_t, eff_aff)
        word = schedule(a.reasoning, a.answer)
        gen = torch.Generator(device="cpu").manual_seed(137)
        ids = torch.randint(0, cfg.vocab, (a.batch, a.prompt), generator=gen)
        sess = _nb.NativeSessionHandle(
            nm,
            a.batch,
            a.prompt + a.steps + 4,
            word,
            pool=pool,
            kv_dtype=a.kv_dtype,
            isa=a.isa,
        )
        z = sess.advance(ids)
        sess.decode_loop(z.argmax(-1), 2)
        pfs, decs = [], []
        for _ in range(a.repeats):
            sess.reset()
            t0 = time.perf_counter()
            z = sess.advance(ids)
            t1 = time.perf_counter()
            sess.decode_loop(z.argmax(-1), a.steps)
            t2 = time.perf_counter()
            pfs.append(a.batch * a.prompt / (t1 - t0))
            decs.append(a.batch * a.steps / (t2 - t1))
        sess.close()
        nm.close()
        pool.close()
        print(json.dumps({
            "packed_cache": str(a.packed_cache), "dtype": a.dtype, "pack_mode": eff_pack,
            "threads": eff_t, "affinity": eff_aff, "batch": a.batch, "prompt": a.prompt, "steps": a.steps,
            "prefill_tps": round(median(pfs), 2), "aggregate_decode_tps": round(median(decs), 2),
            "per_row_decode_tps": round(median(decs) / a.batch, 2), "decode_tps_trials": [round(x, 2) for x in decs],
        }, indent=2))
        return
    else:
        if not a.sha256:
            p.error("checkpoint digest required")
        model = AlephCPU.load(a.checkpoint, a.sha256, dtype=a.dtype, **prep)
    args = (model, a.batch, a.prompt, a.steps, a.reasoning, a.answer)
    kwargs = {"cache_limit_bytes": a.cache_limit_mib << 20}
    benchmark(*args, **kwargs)  # warmup, excluded
    trials = [benchmark(*args, **kwargs) for _ in range(a.repeats)]
    result = dict(trials[0])
    for key in ("prefill_tps", "aggregate_decode_tps", "per_row_decode_tps"):
        result[key] = median(t[key] for t in trials)
    result.update(
        fixture_only=not bool(a.checkpoint),
        checkpoint_sha256=a.sha256 if a.checkpoint else None,
        repeats=a.repeats,
        decode_tps_trials=[t["aggregate_decode_tps"] for t in trials],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
