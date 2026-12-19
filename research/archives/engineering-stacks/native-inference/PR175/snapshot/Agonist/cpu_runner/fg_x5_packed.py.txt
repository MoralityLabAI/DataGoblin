"""Fold a frozen frontier ranker's candidate interactions into cached coefficients."""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

HASH_DIM = 12
H = 8
LENGTHS = (1, 2, 4, 8)
BASE_DIM = 13 + 2 * HASH_DIM


class PackedRanker:
    """Same fitted scores with a bounded, label-free candidate-set cache.

    Cache lifetime belongs to this wrapper; callers can reset between requests.
    Cached arrays contain only immutable candidate metadata and frozen weights.
    """

    def __init__(self, ranker, max_entries=256):
        if max_entries < 0:
            raise ValueError("negative cache capacity")
        self.ranker = ranker
        self.max_entries = max_entries
        self.cache = OrderedDict()
        self.hits = self.misses = 0
        w = np.asarray(ranker.w, dtype=np.float64)
        rank = 0 if ranker.basis is None else ranker.basis.shape[1]
        if len(w) != BASE_DIM + rank * (1 + HASH_DIM):
            raise ValueError("incompatible ranker feature layout")
        self.w = w.copy()
        self.rank = rank
        self.bias = float(ranker.bias)
        if rank:
            self.interactions = w[BASE_DIM + rank:].reshape(rank, HASH_DIM)

    @staticmethod
    def code(path):
        code = np.zeros(HASH_DIM, dtype=np.float64)
        mass = 1 / math.sqrt(len(path))
        for j, tok in enumerate(path):
            code[(int(tok) * 131 + j * 17) % HASH_DIM] += mass
        return code

    def _compile(self, key):
        static, coeff = [], []
        for c in key:
            size = len(c.path)
            code = self.code(c.path)
            offset = (
                self.bias + self.w[c.order] + self.w[5 + LENGTHS.index(size)]
                + self.w[9] * c.prior + self.w[10] * math.log1p(c.support)
                + self.w[11] * size / H + self.w[13:13 + HASH_DIM] @ code
            )
            static.append(offset)
            if self.rank:
                coeff.append(self.w[BASE_DIM:BASE_DIM + self.rank] + self.interactions @ code)
        return (
            np.asarray(static), np.asarray(coeff), np.asarray([c.path[0] for c in key]),
            np.asarray([len(c.path) for c in key]),
        )

    def predict(self, cs, known, state):
        raw = None
        if self.rank and cs:
            if state is None:
                raise ValueError("frontier required")
            delta = np.asarray(state, dtype=np.float64)[len(state)//2:]
            raw = delta @ self.ranker.basis
        return self.predict_projected(cs, known, raw)

    def predict_projected(self, cs, known, raw):
        """Score from unnormalized rank coordinates, with the same fitted weights."""
        if not cs:
            return np.empty(0)
        key = tuple(cs)
        data = self.cache.get(key)
        if data is None:
            self.misses += 1
            data = self._compile(key)
            if self.max_entries:
                self.cache[key] = data
                if len(self.cache) > self.max_entries:
                    self.cache.popitem(last=False)
        else:
            self.hits += 1
            self.cache.move_to_end(key)
        static, coeff, first, lengths = data
        known_offset = self.w[13 + HASH_DIM + (int(known) * 131) % HASH_DIM]
        scores = static + known_offset + self.w[12] * (first == known)
        if self.rank:
            if raw is None or np.shape(raw) != (self.rank,):
                raise ValueError("invalid projected frontier")
            z = (raw - self.ranker.center)/self.ranker.scale
            scores = scores + coeff @ z
        return np.clip(scores, 0, lengths)
