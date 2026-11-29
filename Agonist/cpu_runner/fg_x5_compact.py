"""Compact native greedy return and projected-frontier decoding.

The full target verifier and its scratch arithmetic stay unchanged.
Only compact outputs are consumed by the Python policy.
"""

from __future__ import annotations

import ctypes
import time
from collections import Counter

import numpy as np

from . import fg_x5_rerank as rr
from .fg_x5_packed import PackedRanker
from .speculation import MAX_SUFFIX, TemporalSession


class ProjectedRanker(PackedRanker):
    def predict(self, cs, known, state):
        return self.predict_projected(cs, known, state)


class CompactSession(TemporalSession):
    def __init__(self, model, pool, capacity, word, basis=None, **kwargs):
        d = model.cfg.width
        if basis is None:
            rank = 0
            weights = np.zeros((1, d), dtype=np.float64)
        else:
            basis = np.asarray(basis, dtype=np.float64)
            if basis.ndim != 2 or basis.shape[0] != d or not 1 <= basis.shape[1] <= min(d, 64):
                raise ValueError("invalid basis shape")
            if not np.isfinite(basis).all():
                raise ValueError("nonfinite basis")
            rank = basis.shape[1]
            weights = np.ascontiguousarray(basis.T)
        fn = model.lib.aleph_session_suffix_compact
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip = ctypes.POINTER(ctypes.c_int64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        fn.argtypes = [vp, vp, vp, ip, i32, fp, fp, dp, i32, ip, dp, i32]
        fn.restype = i32
        super().__init__(model, pool, capacity, word, **kwargs)
        self._fn = fn
        self.rank, self.weights = rank, weights
        self._logits = np.empty((MAX_SUFFIX, self.vocab), dtype=np.float32)
        self._frontier = np.empty((MAX_SUFFIX, 2*d), dtype=np.float32)
        self._greedy = np.empty(MAX_SUFFIX, dtype=np.int64)
        self._projected = np.empty((MAX_SUFFIX, max(1, rank)), dtype=np.float64)

    def compact(self, ids):
        ids = self._ids(ids)
        if len(ids) > MAX_SUFFIX:
            raise ValueError("suffix too long")
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        ip = ctypes.POINTER(ctypes.c_int64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        rc = self._fn(
            self.pool_ptr, self.model_ptr, self.inner._ptr, arr.ctypes.data_as(ip),
            len(ids), self._logits.ctypes.data_as(fp), self._frontier.ctypes.data_as(fp),
            self.weights.ctypes.data_as(dp), self.rank, self._greedy.ctypes.data_as(ip),
            self._projected.ctypes.data_as(dp), self.inner.isa,
        )
        if rc == -5:
            raise FloatingPointError("nonfinite suffix; native state rewound")
        if rc:
            raise RuntimeError(f"compact verifier rejected ({rc})")
        self.inner.length += len(ids)
        return self._greedy[:len(ids)].tolist(), self._projected[:len(ids), :self.rank].copy()

    def prefill_compact(self, prompt):
        if not prompt:
            raise ValueError("empty prompt")
        for i in range(0, len(prompt), MAX_SUFFIX):
            tokens, projected = self.compact(prompt[i:i+MAX_SUFFIX])
        return tokens[-1], projected[-1]


def decode(session, prompt, steps, bank, ranker, costs, threshold):
    start = time.perf_counter()
    token, state = session.prefill_compact(prompt)
    prefill = time.perf_counter()-start
    start = time.perf_counter()
    out, sources = [], Counter()
    proposed = matched = rounds = target_rows = 0
    draft_s = 0.0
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
        old = session.length
        ids, projected = session.compact(block)
        n = 1+rr.accepted(path, ids[:-1])
        if n < len(block):
            session.rewind(old+n)
        out.extend(block[:n])
        token, state = ids[n-1], projected[n-1]
        proposed += len(path)
        matched += n-1
        rounds += 1
        target_rows += len(block)
    return out, {
        "prefill_seconds": prefill, "decode_seconds": time.perf_counter()-start,
        "draft_seconds": draft_s, "proposed_guesses": proposed, "accepted_guesses": matched,
        "rounds": rounds, "target_rows": target_rows,
    }, sources
