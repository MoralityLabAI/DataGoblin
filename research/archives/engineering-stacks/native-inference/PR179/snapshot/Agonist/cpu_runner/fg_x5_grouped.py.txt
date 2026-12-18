"""Grouped speculative head verification, with last-readout prefill."""

from __future__ import annotations

import ctypes
import time
from collections import Counter

import numpy as np

from . import fg_x5_rerank as rr
from .fg_x5_last_prefill import LastReadoutSession
from .speculation import MAX_SUFFIX


class GroupedSession(LastReadoutSession):
    def __init__(self, model, pool, capacity, word, basis=None, *, group=4, **kwargs):
        if type(group) is not int or not 1 <= group <= MAX_SUFFIX:
            raise ValueError("invalid head group size")
        fn = model.lib.aleph_session_verify_grouped
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip = ctypes.POINTER(ctypes.c_int64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        cp = ctypes.POINTER(i32)
        fn.argtypes = [vp, vp, vp, ip, i32, i32, fp, fp, dp, i32, cp, cp, ip, dp, i32]
        fn.restype = i32
        super().__init__(model, pool, capacity, word, basis=basis, **kwargs)
        self._verify_fn = fn
        self.group = group

    def verify(self, block):
        """Known first token; native returns only the committed prefix and next state."""
        if not self.length:
            raise ValueError("verify requires a committed prefix")
        ids = self._ids(block)
        if len(ids) > MAX_SUFFIX:
            raise ValueError("suffix too long")
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        accepted, head_rows = ctypes.c_int32(), ctypes.c_int32()
        ip = ctypes.POINTER(ctypes.c_int64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        rc = self._verify_fn(
            self.pool_ptr, self.model_ptr, self.inner._ptr, arr.ctypes.data_as(ip),
            len(ids), self.group, self._logits.ctypes.data_as(fp), self._frontier.ctypes.data_as(fp),
            self.weights.ctypes.data_as(dp), self.rank, ctypes.byref(accepted), ctypes.byref(head_rows),
            self._greedy.ctypes.data_as(ip), self._projected.ctypes.data_as(dp), self.inner.isa,
        )
        if rc == -5:
            raise FloatingPointError("nonfinite verifier output; native state rewound")
        if rc:
            raise RuntimeError(f"grouped verifier rejected ({rc})")
        self.inner.length += accepted.value
        return accepted.value, int(self._greedy[0]), self._projected[0, :self.rank].copy(), head_rows.value


def verify_full(session, block):
    """Matched original compact verification, including Python rollback."""
    old = session.length
    ids, projected = session.compact(block)
    accepted = 1+rr.accepted(block[1:], ids[:-1])
    if accepted < len(block):
        session.rewind(old+accepted)
    return accepted, ids[accepted-1], projected[accepted-1], len(block)


def decode(session, prompt, steps, bank, ranker, costs, threshold):
    start = time.perf_counter()
    token, state = session.prefill_compact(prompt)
    prefill = time.perf_counter()-start
    start = time.perf_counter()
    out, sources = [], Counter()
    proposed = matched = rounds = target_rows = head_rows = 0
    draft_s = verify_s = 0.0
    while len(out) < steps:
        if len(out)+1 == steps:
            out.append(token)
            break
        limit = min(rr.H, steps-len(out)-2)
        t = time.perf_counter()
        path, source = rr.choose(bank, ranker, [*prompt, *out, token], limit, state, costs, threshold)
        draft_s += time.perf_counter()-t
        sources[source] += 1
        block = [token, *path]
        t = time.perf_counter()
        n, token, state, read_rows = session.verify(block)
        verify_s += time.perf_counter()-t
        out.extend(block[:n])
        proposed += len(path)
        matched += n-1
        rounds += 1
        target_rows += len(block)
        head_rows += read_rows
    return out, {
        "prefill_seconds": prefill, "decode_seconds": time.perf_counter()-start,
        "draft_seconds": draft_s, "verification_seconds": verify_s,
        "proposed_guesses": proposed, "accepted_guesses": matched,
        "rounds": rounds, "target_rows": target_rows, "head_rows": head_rows,
    }, sources
