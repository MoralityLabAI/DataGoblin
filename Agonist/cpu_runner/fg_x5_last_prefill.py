"""Read only the final prompt token after unchanged causal native prefill."""

from __future__ import annotations

import ctypes

import numpy as np

from .fg_x5_compact import CompactSession


class LastReadoutSession(CompactSession):
    """Uses existing compact decoding; only the fresh prefill path changes."""

    def __init__(self, model, pool, capacity, word, basis=None, **kwargs):
        fn = model.lib.aleph_session_prefill_last_compact
        vp, i32 = ctypes.c_void_p, ctypes.c_int32
        ip = ctypes.POINTER(ctypes.c_int64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        fn.argtypes = [vp, vp, vp, ip, i32, fp, fp, dp, i32, ip, dp, i32]
        fn.restype = i32
        super().__init__(model, pool, capacity, word, basis=basis, **kwargs)
        self._prefill_fn = fn

    def prefill_compact(self, prompt):
        if self.length:
            raise ValueError("last-readout prefill requires a fresh session")
        ids = self._ids(prompt)
        arr = np.ascontiguousarray(ids, dtype=np.int64)
        ip = ctypes.POINTER(ctypes.c_int64)
        fp = ctypes.POINTER(ctypes.c_float)
        dp = ctypes.POINTER(ctypes.c_double)
        rc = self._prefill_fn(
            self.pool_ptr, self.model_ptr, self.inner._ptr, arr.ctypes.data_as(ip),
            len(ids), self._logits.ctypes.data_as(fp), self._frontier.ctypes.data_as(fp),
            self.weights.ctypes.data_as(dp), self.rank, self._greedy.ctypes.data_as(ip),
            self._projected.ctypes.data_as(dp), self.inner.isa,
        )
        if rc == -5:
            raise FloatingPointError("nonfinite prefill; native session rewound")
        if rc:
            raise RuntimeError(f"last-readout prefill rejected ({rc})")
        self.inner.length += len(ids)
        return int(self._greedy[0]), self._projected[0, :self.rank].copy()
