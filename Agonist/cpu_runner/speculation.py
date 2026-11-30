"""Temporal speculative decoding on a live, fixed-depth native Aleph session.

Fast mode uses target-model causal block verification. Numerical identity with
single-token kernels must be established for each engine/precision/ISA.
Shadow mode retains ordinary tokenwise KV and logits for a strict audit.
"""
from __future__ import annotations

import ctypes
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import native_backend as nb

MAX_SUFFIX = 32


class TemporalSession:
    """Single owner, one row, fixed schedule, one cache per logical visit."""

    def __init__(self, model, pool, capacity, word, *, kv_dtype="fp32", isa="auto", mlp_v2=False):
        if not 1 <= capacity <= model.cfg.context:
            raise ValueError("invalid capacity")
        if not word or any(type(x) is not int or not 0 <= x < model.cfg.num_physical_blocks for x in word):
            raise ValueError("invalid schedule")
        self.model, self.pool = model, pool
        self.model_ptr, self.pool_ptr = model.ptr, pool.ptr
        self.owner = threading.get_ident()
        self.lib = model.lib
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        self.lib.aleph_session_suffix_logits.argtypes = [
            vp, vp, vp, ctypes.POINTER(ctypes.c_int64), i32, ctypes.POINTER(ctypes.c_float), i32,
        ]
        self.lib.aleph_session_suffix_logits.restype = i32
        self.lib.aleph_session_rewind.argtypes = [vp, i32]
        self.lib.aleph_session_rewind.restype = i32
        self.inner = nb.NativeSessionHandle(
            model, 1, capacity, word, pool=pool, kv_dtype=kv_dtype, isa=isa,
            shared_kv_by_block=False, adaptive_kv_mode="fixed",
        )
        if mlp_v2:
            self.inner.enable_mlp_v2()

    @property
    def length(self):
        return self.inner.length

    @property
    def capacity(self):
        return self.inner.capacity

    @property
    def vocab(self):
        return self.model.cfg.vocab

    def _check(self):
        if (
            threading.get_ident() != self.owner or not self.inner._ptr
            or self.model.ptr != self.model_ptr or self.pool.ptr != self.pool_ptr
        ):
            raise RuntimeError("wrong owner or closed session/model/pool")

    def _ids(self, ids):
        self._check()
        ids = list(ids)
        if not ids or any(type(x) is not int or not 0 <= x < self.vocab for x in ids):
            raise ValueError("invalid token IDs")
        if self.length + len(ids) > self.capacity:
            raise ValueError("capacity exceeded")
        return ids

    def advance(self, ids):
        """Ordinary prefill or one-token advance; returns [1, vocab]."""
        ids = self._ids(ids)
        if self.length and len(ids) != 1:
            raise ValueError("use suffix_logits for a multi-token append")
        return self.inner.advance(torch.tensor([ids], dtype=torch.long, device="cpu"))

    def suffix_logits(self, ids):
        """Append a bounded causal suffix and return [positions, vocab]."""
        ids = self._ids(ids)
        if len(ids) > MAX_SUFFIX:
            raise ValueError("suffix too long")
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        out = np.empty((len(ids), self.vocab), dtype=np.float32)
        rc = self.lib.aleph_session_suffix_logits(
            self.pool_ptr, self.model_ptr, self.inner._ptr,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), len(ids),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), self.inner.isa,
        )
        if rc:
            raise ValueError(f"native suffix rejected ({rc})")
        self.inner.length += len(ids)
        return torch.from_numpy(out)

    def verify_greedy(self, ids):
        """Compact native transaction: append, argmax, accept prefix and rollback."""
        ids = self._ids(ids)
        if len(ids) > MAX_SUFFIX:
            raise ValueError("suffix too long")
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip, fp = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float)
        fn = self.lib.aleph_session_verify_greedy
        fn.argtypes = [vp, vp, vp, ip, i32, fp, ctypes.c_size_t, ip, i32]
        fn.restype = i32
        size = len(ids)*self.vocab
        work = getattr(self, "_greedy_workspace", None)
        if work is None or work.size < size:
            work = np.empty(size, dtype=np.float32)
            self._greedy_workspace = work
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        result = (ctypes.c_int64*2)()
        rc = fn(self.pool_ptr, self.model_ptr, self.inner._ptr, arr.ctypes.data_as(ip),
                len(ids), work.ctypes.data_as(fp), work.size, result, self.inner.isa)
        if rc == -5:
            raise FloatingPointError("nonfinite target logits; transaction rolled back")
        if rc:
            raise ValueError(f"native greedy transaction rejected ({rc})")
        committed, next_token = int(result[0]), int(result[1])
        if not 1 <= committed <= len(ids) or not 0 <= next_token < self.vocab:
            raise RuntimeError("invalid compact verifier receipt")
        self.inner.length += committed
        return committed, next_token

    def verify_greedy_fused(self, ids):
        """Q4 P16 only: reduce output tiles to greedy IDs inside Rust."""
        ids = self._ids(ids)
        if len(ids) > MAX_SUFFIX:
            raise ValueError("suffix too long")
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip = ctypes.POINTER(ctypes.c_int64)
        fn = self.lib.aleph_session_verify_greedy_fused
        fn.argtypes = [vp, vp, vp, ip, i32, ip, i32]
        fn.restype = i32
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        result = (ctypes.c_int64*2)()
        rc = fn(self.pool_ptr, self.model_ptr, self.inner._ptr, arr.ctypes.data_as(ip),
                len(ids), result, self.inner.isa)
        if rc == -5:
            raise FloatingPointError("nonfinite fused logits; transaction rolled back")
        if rc:
            raise ValueError(f"native fused greedy transaction rejected ({rc})")
        committed, next_token = int(result[0]), int(result[1])
        if not 1 <= committed <= len(ids) or not 0 <= next_token < self.vocab:
            raise RuntimeError("invalid fused verifier receipt")
        self.inner.length += committed
        return committed, next_token

    def serial_burst(self, known, count):
        """Run finite-checked ordinary target steps; return successor IDs."""
        self._ids([known])
        if (type(count) is not int or not 1 <= count <= MAX_SUFFIX
                or self.length == 0 or self.length+count > self.capacity):
            raise ValueError("invalid serial burst")
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip = ctypes.POINTER(ctypes.c_int64)
        fn = self.lib.aleph_session_serial_burst
        fn.argtypes = [vp, vp, vp, ctypes.c_int64, i32, ip, i32]
        fn.restype = i32
        result = (ctypes.c_int64*count)()
        rc = fn(self.pool_ptr, self.model_ptr, self.inner._ptr,
                known, count, result, self.inner.isa)
        if rc == -5:
            raise FloatingPointError("nonfinite serial burst; transaction rolled back")
        if rc:
            raise ValueError(f"native serial burst rejected ({rc})")
        ids = list(map(int, result))
        if any(not 0 <= t < self.vocab for t in ids):
            raise RuntimeError("invalid serial burst receipt")
        self.inner.length += count
        return ids

    def profile_verify_greedy(self, ids, *, fused=False):
        """Instrumented native suffix diagnostic, separate from timed benchmark arms."""
        ids = self._ids(ids)
        if len(ids) > MAX_SUFFIX:
            raise ValueError("suffix too long")
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip, up = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint64)
        fn = self.lib.aleph_session_profile_verify_greedy
        fn.argtypes = [vp, vp, vp, ip, i32, ip, up, i32, i32]
        fn.restype = i32
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        result = (ctypes.c_int64*2)()
        times = (ctypes.c_uint64*6)()
        rc = fn(self.pool_ptr, self.model_ptr, self.inner._ptr, arr.ctypes.data_as(ip),
                len(ids), result, times, self.inner.isa, int(fused))
        if rc:
            raise RuntimeError(f"profiled native verifier rejected ({rc})")
        committed, next_token = int(result[0]), int(result[1])
        if not 1 <= committed <= len(ids) or not 0 <= next_token < self.vocab:
            raise RuntimeError("invalid profiled verifier receipt")
        self.inner.length += committed
        keys = ("validity_scan", "recurrent_and_norm", "readout", "separate_argmax", "commit_rollback", "total")
        return committed, next_token, dict(zip(keys, map(int, times), strict=True))

    def rewind(self, length):
        """Retain exactly the committed prefix; discard validity of later slots."""
        self._check()
        if type(length) is not int or not 0 <= length <= self.length:
            raise ValueError("invalid rewind length")
        if self.lib.aleph_session_rewind(self.inner._ptr, length):
            raise ValueError("native rewind rejected")
        self.inner.length = length

    def close(self):
        self._check()
        self.inner.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def lookup_draft(history, limit, *, min_ngram=2, max_ngram=8):
    """Copy a continuation of the longest matching previous suffix.

    Uses only tokens already present in the committed history. No teacher,
    future output, extra model, or hidden reference is consulted.
    """
    if limit <= 0 or len(history) <= min_ngram:
        return []
    n = len(history)
    for size in range(min(max_ngram, n - 1), min_ngram - 1, -1):
        key = history[-size:]
        for start in range(n - size - 1, -1, -1):
            if history[start:start + size] == key:
                end = start + size
                return history[end:min(n, end + limit)]
    return []


@dataclass
class SpecStats:
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    draft_seconds: float = 0.0
    target_seconds: float = 0.0
    shadow_seconds: float = 0.0
    rounds: int = 0
    multi_rounds: int = 0
    serial_burst_rounds: int = 0
    serial_burst_rows: int = 0
    target_rows: int = 0
    committed_rows: int = 0
    proposed_guesses: int = 0
    accepted_guesses: int = 0
    rejected_suffix_rows: int = 0
    shadow_rows: int = 0
    shadow_argmax_mismatches: int = 0
    shadow_max_abs_logit_error: float = 0.0

    def receipt(self, n):
        out = asdict(self)
        out.update(
            emitted_tokens=n,
            decode_tps=n / max(self.decode_seconds, 1e-9),
            guess_acceptance=self.accepted_guesses / max(1, self.proposed_guesses),
            mean_committed_rows_per_round=self.committed_rows / max(1, self.rounds),
            end_to_end_tps=n / max(self.prefill_seconds + self.decode_seconds, 1e-9),
        )
        return out


def greedy_id(z):
    if not bool(torch.isfinite(z).all()):
        raise FloatingPointError("nonfinite target logits")
    return int(z.argmax(-1).item())


def greedy_speculate(
    session, prompt, new_tokens, *, block_size=8, draft=lookup_draft, shadow=False,
    compact=False, fused=False, serial_burst=1,
):
    """Emit greedy tokens, accepting only a contiguous target-verified prefix.

    A known next token is always fed first. After a mismatch, the target's
    replacement becomes the known next token. The final emitted token need not
    be fed, matching ordinary autoregressive decoding's work accounting.

    In shadow mode, each multi-position call is rewound and replayed one token
    at a time before commitment. That mode is an audit, not a speedup.
    """
    if (compact and shadow) or (fused and not compact):
        raise ValueError("fused requires compact; shadow is separate")
    prompt = list(prompt)
    if session.length or not 1 <= new_tokens <= session.capacity - len(prompt):
        raise ValueError("fresh session and bounded generation required")
    if not 1 <= block_size <= MAX_SUFFIX:
        raise ValueError("invalid verification block size")
    if (type(serial_burst) is not int or not 1 <= serial_burst <= MAX_SUFFIX
            or (shadow and serial_burst != 1)):
        raise ValueError("invalid serial burst size or shadow combination")
    stats = SpecStats()
    t0 = time.perf_counter()
    next_token = greedy_id(session.advance(prompt))
    stats.prefill_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    history, output = list(prompt), []
    while len(output) < new_tokens:
        remaining = new_tokens - len(output)
        if remaining == 1:
            output.append(next_token)
            break
        limit = min(block_size, remaining - 1)
        t = time.perf_counter()
        guesses = list(draft([*history, next_token], limit - 1)) if limit > 1 else []
        stats.draft_seconds += time.perf_counter() - t
        if len(guesses) > limit - 1 or any(type(x) is not int or not 0 <= x < session.vocab for x in guesses):
            raise ValueError("draft exceeded token or length bound")
        if not guesses and serial_burst > 1:
            # Feed only n already-determined serial positions; retain the
            # final successor as next_token (same accounting as ordinary).
            n = min(serial_burst, remaining-1)
            t = time.perf_counter()
            tail = session.serial_burst(next_token, n)
            stats.target_seconds += time.perf_counter()-t
            emitted = [next_token, *tail[:-1]]
            history.extend(emitted)
            output.extend(emitted)
            next_token = tail[-1]
            stats.rounds += 1
            stats.serial_burst_rounds += 1
            stats.serial_burst_rows += n
            stats.target_rows += n
            stats.committed_rows += n
            continue
        block = [next_token, *guesses]
        start = session.length
        t = time.perf_counter()
        # Keep ordinary one-token arithmetic; compact only actual suffixes.
        transaction = compact and bool(guesses)
        if transaction:
            verify = session.verify_greedy_fused if fused else session.verify_greedy
            accepted, next_id = verify(block)
        else:
            z = session.suffix_logits(block) if guesses else session.advance(block)
        stats.target_seconds += time.perf_counter() - t
        stats.rounds += 1
        stats.multi_rounds += bool(guesses)
        stats.target_rows += len(block)
        stats.proposed_guesses += len(guesses)
        if shadow and guesses:
            t = time.perf_counter()
            session.rewind(start)
            ref = torch.cat([session.advance([token]) for token in block], dim=0)
            stats.shadow_rows += len(block)
            stats.shadow_argmax_mismatches += int((z.argmax(-1) != ref.argmax(-1)).sum().item())
            stats.shadow_max_abs_logit_error = max(
                stats.shadow_max_abs_logit_error, float((z - ref).abs().max()),
            )
            stats.shadow_seconds += time.perf_counter() - t
            z = ref
        if not transaction:
            if not bool(torch.isfinite(z).all()):
                raise FloatingPointError("nonfinite target logits")
            target = z.argmax(-1).tolist()
            accepted = 1
            while accepted < len(block) and target[accepted - 1] == block[accepted]:
                accepted += 1
            if accepted < len(block):
                session.rewind(start + accepted)
            next_id = target[accepted - 1]
        stats.accepted_guesses += accepted - 1
        stats.committed_rows += accepted
        stats.rejected_suffix_rows += len(block) - accepted
        history.extend(block[:accepted])
        output.extend(block[:accepted])
        next_token = next_id
    stats.decode_seconds = time.perf_counter() - t0
    return output, stats.receipt(len(output))


def ordinary_greedy(model, pool, word, prompt, n, *, kv_dtype="fp32", isa="auto", mlp_v2=False):
    """Fused existing runner baseline; identical prompt, schedule and budget."""
    if not prompt or not 1 <= n <= model.cfg.context - len(prompt):
        raise ValueError("invalid baseline context")
    session = nb.NativeSessionHandle(
        model, 1, len(prompt) + n, word, pool=pool, kv_dtype=kv_dtype, isa=isa,
        shared_kv_by_block=False, adaptive_kv_mode="fixed",
    )
    try:
        if mlp_v2:
            session.enable_mlp_v2()
        t0 = time.perf_counter()
        first = session.advance(torch.tensor([prompt], dtype=torch.long)).argmax(-1)
        t1 = time.perf_counter()
        output = first.tolist()
        if n > 1:
            tail, _ = session.decode_loop(first, n - 1)
            output.extend(tail[0].tolist())
        t2 = time.perf_counter()
        return output, {
            "emitted_tokens": len(output), "prefill_seconds": t1 - t0,
            "decode_seconds": t2 - t1,
            "decode_tps": len(output) / max(t2 - t1, 1e-9),
            "end_to_end_tps": len(output) / max(t2 - t0, 1e-9),
        }
    finally:
        session.close()
