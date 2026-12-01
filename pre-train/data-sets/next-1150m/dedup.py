"""Token-level dedup primitives for the Aleph next-450M intake.

* exact key: first 8 bytes of SHA-256 over the uint32 token-id array (as uint64).
* passage key: content-sampled 64-token windows. Each window is the wrapped uint64 sum of
  splitmix64(bigram) over its 63 bigrams, re-mixed; a window is kept iff (h & 15) == 0, so the
  same passage yields the same kept windows in any document (winnowing-style, offset free).
  An L-token shared passage yields ~(L-63)/16 shared kept windows.
"""
from __future__ import annotations

import hashlib

import numpy as np

K = 64
KEEP_MASK = np.uint64(15)
VOCAB = np.uint64(49152)
_C1 = np.uint64(0xBF58476D1CE4E5B9)
_C2 = np.uint64(0x94D049BB133111EB)
_G = np.uint64(0x9E3779B97F4A7C15)


def mix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x + _G
        z = (z ^ (z >> np.uint64(30))) * _C1
        z = (z ^ (z >> np.uint64(27))) * _C2
        return z ^ (z >> np.uint64(31))


def exact_key(ids: np.ndarray) -> int:
    return int.from_bytes(hashlib.sha256(np.ascontiguousarray(ids, dtype=np.uint32).tobytes()).digest()[:8], "little")


def window_keys(ids: np.ndarray) -> np.ndarray:
    """Unique kept window hashes (uint64) for a token-id array; empty if shorter than K."""
    a = np.asarray(ids, dtype=np.uint64)
    if a.size < K:
        return np.empty(0, dtype=np.uint64)
    with np.errstate(over="ignore"):
        g = mix64(a[:-1] * VOCAB + a[1:])
        c = np.empty(g.size + 1, dtype=np.uint64)
        c[0] = 0
        np.cumsum(g, dtype=np.uint64, out=c[1:])
        m = K - 1
        h = mix64(c[m:] - c[:-m])
    return np.unique(h[(h & KEEP_MASK) == 0])


def count_in_sorted(keys: np.ndarray, sorted_ref: np.ndarray) -> int:
    if keys.size == 0 or sorted_ref.size == 0:
        return 0
    pos = np.searchsorted(sorted_ref, keys)
    pos[pos >= sorted_ref.size] = sorted_ref.size - 1
    return int(np.count_nonzero(sorted_ref[pos] == keys))
