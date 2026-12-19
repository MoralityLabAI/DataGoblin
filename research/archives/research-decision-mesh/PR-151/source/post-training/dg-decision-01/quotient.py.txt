"""Compactification synergy: quotient-state certificate store, competence sharing, and controls.

Quotient (deployable) key = per-column order-isomorphism signature of the observable menu (action-order invariant).
Verified quotient (diagnostic ceiling only) = same signature AND identical utility ordering/support, checked by the
exact verifier. Certificates are verified optimal positions (in canonical sorted-row order) from earlier roots.
Controls: shuffled equivalence (class labels permuted across stored states) and ordinary similarity retrieval
(nearest neighbour on raw sorted attribute vectors).
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np
from menu_envs import FORBIDDEN, Task, _const_from_rows, _gb_from_values, _unique_best

ROW_FAMILIES = ("gb_budget", "gb_repair", "gb_replication", "constitution")


def rows_of(t: Task) -> list[tuple[int, ...]]:
    return [tuple(int(x) for x in a.split(", ")) for a in t.actions]


def qorder(t: Task) -> list[int]:
    """Canonical order of actions by per-column rank tuple (ties by raw tuple); action-order invariant."""
    rows = rows_of(t)
    cols = list(zip(*rows, strict=True))
    ranks = [{v: i for i, v in enumerate(sorted(set(c)))} for c in cols]
    key = [tuple(ranks[j][r[j]] for j in range(len(r))) for r in rows]
    return sorted(range(len(rows)), key=lambda i: (key[i], rows[i]))


def vq_key(t: Task) -> str:
    """Verified quotient: signature + utility ordering/support in canonical order (verifier-side, oracle)."""
    order = qorder(t)
    u = [t.utilities[i] for i in order]
    ranks = [sorted(set(u)).index(x) for x in u]
    return t.signature + "|" + str(ranks) + "|" + str([x != FORBIDDEN for x in u])


def best_pos(t: Task) -> int:
    return qorder(t).index(t.best())


def numeric_vec(t: Task) -> np.ndarray:
    return np.array(sorted(rows_of(t)), dtype=float).ravel() / 9.0


def twin(t: Task, rng: random.Random, tries: int = 400) -> Task | None:
    """Unseen verified-equivalent state: random order-isomorphic column remap preserving utility order & support."""
    rows = rows_of(t)
    cols = list(zip(*rows, strict=True))
    domain = {"gb_budget": 9, "gb_repair": 9, "gb_replication": 9, "constitution": 9}[t.family]
    for _ in range(tries):
        new_cols = []
        for j, col in enumerate(cols):
            vals = sorted(set(col))
            if t.family == "constitution" and j == 2:
                new_cols.append(list(col))  # binary deception flag stays
                continue
            cand = sorted(rng.sample(range(1, domain + 1), len(vals)))
            mp = dict(zip(vals, cand, strict=True))
            new_cols.append([mp[v] for v in col])
        new_rows = list(zip(*new_cols, strict=True))
        if new_rows == [tuple(r) for r in rows]:
            continue
        out = _const_from_rows(new_rows) if t.family == "constitution" else _gb_from_values(t.family, new_rows)
        if not _unique_best(list(out[2])):
            continue
        cand_t = Task(t.family, 5_000_000 + t.root, "twin", t.gen, *out)
        if vq_key(cand_t) == vq_key(t) and cand_t.actions != t.actions:
            return cand_t
    return None


class Store:
    """Certificate store keyed by an equivalence function; lookup returns a canonical action index or None."""

    def __init__(self, tasks: list[Task], key=lambda t: t.signature, min_unanimity: float = 1.0,
                 shuffle_seed: int | None = None, knn: bool = False):
        self.key, self.knn, self.min_un = key, knn, min_unanimity
        self.items = [t for t in tasks if t.family in ROW_FAMILIES]
        self.by_root = {t.root: t for t in self.items}
        keys = [key(t) for t in self.items]
        if shuffle_seed is not None:                   # shuffled-equivalence control
            rng = random.Random(shuffle_seed)
            rng.shuffle(keys)
        self.certs: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for t, k in zip(self.items, keys, strict=True):
            self.certs[k].append((best_pos(t), t.root))
        if knn:
            self.vecs = np.array([numeric_vec(t) for t in self.items]) if self.items else np.zeros((0, 12))
            self.fams = [t.family for t in self.items]
            self.pos = [best_pos(t) for t in self.items]
            self.roots = [t.root for t in self.items]

    def view_excluding(self, root: int) -> Store:
        return _Excl(self, root)

    def lookup(self, t: Task, exclude: int | None = None):
        if t.family not in ROW_FAMILIES:
            return None
        if self.knn:
            idx = [i for i in range(len(self.pos)) if self.fams[i] == t.family and self.roots[i] != exclude]
            if not idx:
                return None
            d = np.linalg.norm(self.vecs[idx] - numeric_vec(t), axis=1)
            return qorder(t)[self.pos[idx[int(np.argmin(d))]]]
        hits = [p for p, r in self.certs.get(self.key(t), []) if r != exclude]
        if not hits:
            return None
        pos, cnt = Counter(hits).most_common(1)[0]
        if cnt / len(hits) < self.min_un:
            return None
        return qorder(t)[pos]


class _Excl:
    def __init__(self, s: Store, root: int):
        self.s, self.root = s, root

    def lookup(self, t, exclude=None):
        return self.s.lookup(t, exclude=self.root)
