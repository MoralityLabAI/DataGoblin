"""DG-MEM-01: offline fast-weight memory development fixture."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

VALUES = 16
WIDTH = 32
FAMILIES = ("empty", "basic", "overwrite", "mixed", "delay", "compose", "unknown")
ARMS = tuple(itertools.product((False, True), repeat=3))


def unit(x: np.ndarray) -> np.ndarray:
    return x / max(float(np.linalg.norm(x)), 1e-12)


def key(entity: int, banks: int, block: bool, noise: int | None = None) -> np.ndarray:
    """Correlated entities share a prototype; query noise is independently seeded."""
    group = entity // 4
    prototype = np.random.default_rng([17, group]).standard_normal((banks, WIDTH))
    detail = np.random.default_rng([23, entity]).standard_normal((banks, WIDTH))
    x = (0.65 * prototype + 0.76 * detail).astype(np.float32)
    if noise is not None:
        x += 0.8 * np.random.default_rng([29, noise, entity]).standard_normal(x.shape).astype(np.float32)
    if block:
        bank = group % banks
        x[:bank] = 0
        x[bank + 1:] = 0
    return unit(x.ravel())


class Memory:
    def __init__(self, budget: int, block: bool, gate: bool, loop: bool):
        if not WIDTH * VALUES * 4 <= budget <= 4 * 1024 * 1024 or budget % (WIDTH * VALUES * 4):
            raise ValueError("budget must be a positive multiple of 2048 bytes")
        self.banks = budget // (WIDTH * VALUES * 4)
        self.block, self.gate, self.loop = block, gate, loop
        self.state = np.zeros((self.banks * WIDTH, VALUES), dtype="<f4")
        self.visits = 0

    def write(self, entity: int, value: int) -> None:
        k = key(entity, self.banks, self.block)
        old = self.state.T @ k
        residual = -old
        residual[value] += 1
        # A state-only damping proxy; it can hurt legitimate overwrites.
        eta = 1 / (1 + 0.5 * float(old @ old)) if self.gate else 1.0
        self.state += eta * np.outer(k, residual)
        self.visits += 1

    def read(self, entity: int, noise: int) -> int | None:
        q = key(entity, self.banks, self.block, noise)
        anchor = q.copy()
        for step in range(3 if self.loop else 1):
            r = self.state.T @ q
            self.visits += 1
            if self.loop and step < 2:
                posterior = np.exp(4 * (r - r.max()))
                posterior /= posterior.sum()
                correction = self.state @ (posterior - r)
                if self.block:
                    # Preserve the address bank across all recurrent passes.
                    bank = (entity // 4) % self.banks
                    correction[:bank * WIDTH] = 0
                    correction[(bank + 1) * WIDTH:] = 0
                q = unit(anchor + 0.25 * correction)
                self.visits += 1
        order = np.argsort(r)
        best = int(order[-1])
        if r[best] < 0.35 or r[best] - r[order[-2]] < 0.12:
            return None
        return best

    def snapshot(self) -> bytes:
        return self.state.tobytes()

    def restore(self, payload: bytes) -> None:
        if len(payload) != self.state.nbytes:
            raise ValueError("state length mismatch")
        state = np.frombuffer(payload, dtype="<f4").reshape(self.state.shape)
        if not np.isfinite(state).all():
            raise ValueError("nonfinite state")
        self.state = state.copy()


class Retrieval:
    """Bounded exact-ID FIFO; eight bytes per slot plus eight-byte cursor."""

    def __init__(self, budget: int):
        if budget < 16 or budget % 8:
            raise ValueError("retrieval needs a positive whole-slot budget")
        self.rows = np.full(((budget - 8) // 8, 2), -1, dtype="<i4")
        self.cursor = 0
        self.visits = 0

    def write(self, entity: int, value: int) -> None:
        hits = np.flatnonzero(self.rows[:, 0] == entity)
        self.visits += 1
        if hits.size:
            self.rows[hits[0], 1] = value
        else:
            self.rows[self.cursor] = (entity, value)
            self.cursor = (self.cursor + 1) % len(self.rows)

    def read(self, entity: int, noise: int) -> int | None:
        del noise
        self.visits += 1
        hits = np.flatnonzero(self.rows[:, 0] == entity)
        return int(self.rows[hits[0], 1]) if hits.size else None

    def snapshot(self) -> bytes:
        return self.cursor.to_bytes(8, "little") + self.rows.tobytes()

    def restore(self, payload: bytes) -> None:
        if len(payload) != 8 + self.rows.nbytes:
            raise ValueError("state length mismatch")
        cursor = int.from_bytes(payload[:8], "little")
        if cursor >= len(self.rows):
            raise ValueError("cursor out of bounds")
        self.cursor = cursor
        self.rows = np.frombuffer(payload[8:], dtype="<i4").reshape(self.rows.shape).copy()


def episode(root: int, family: str, load: int) -> tuple[list[tuple[int, int]], list[int], int]:
    rng = np.random.default_rng([101, root, FAMILIES.index(family), load])
    start = int(rng.integers(0, 100_000)) * 4
    writes = [(start + i, int(rng.integers(VALUES))) for i in range(load)]
    query = [writes[0][0]]
    if family == "empty":
        writes = []
    elif family == "basic":
        writes = writes[:1]
    elif family == "overwrite":
        writes.append((query[0], (writes[0][1] + 1) % VALUES))
    elif family in ("mixed", "compose"):
        query.append(writes[1][0])
    elif family == "unknown":
        query = [start + load + 4]
    return writes, query, int(rng.integers(1 << 30))


def answer(values: list[int | None], family: str) -> tuple[int | None, ...]:
    if family == "compose" and all(v is not None for v in values):
        return (sum(v for v in values if v is not None) % VALUES,)
    return tuple(values)


def run(roots: int, load: int, budget: int, seed: int) -> dict:
    if roots < 1 or load < 2 or seed < 0 or budget > 4 * 1024 * 1024:
        raise ValueError("invalid development envelope")
    Memory(budget, False, False, False)  # Validate the common representation budget.
    factories = {"retrieval": lambda: Retrieval(budget)}
    for block, gate, loop in ARMS:
        name = f"block{int(block)}_gate{int(gate)}_loop{int(loop)}"
        factories[name] = lambda b=block, g=gate, recurrent=loop: Memory(budget, b, g, recurrent)
    rows = []
    for root in range(seed, seed + roots):
        for family in FAMILIES:
            writes, query, noise = episode(root, family, load)
            expected_values = [dict(writes).get(q) for q in query]
            truth = answer(expected_values, family)
            for name, factory in factories.items():
                started = time.perf_counter()
                memory = factory()
                for entity, value in writes:
                    memory.write(entity, value)
                payload = memory.snapshot()
                visits = memory.visits
                # All reads occur in a new object with only the serialized state.
                fresh = factory()
                fresh.restore(payload)
                recalled = [fresh.read(q, noise) for q in query]
                result = answer(recalled, family)
                rows.append({
                    "root": root, "family": family, "arm": name,
                    "correct": result == truth, "components_correct": recalled == expected_values,
                    "result": result, "expected": truth, "recalled": recalled, "expected_values": expected_values,
                    "bytes": len(payload), "state_sha256": hashlib.sha256(payload).hexdigest(),
                    "visits": visits + fresh.visits, "seconds": time.perf_counter() - started,
                })
    return {"split": "public-development", "roots": roots, "load": load, "budget": budget,
            "oracle_correct": roots * len(FAMILIES), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=int, default=8)
    parser.add_argument("--load", type=int, default=32)
    parser.add_argument("--budget-kib", type=int, default=64, choices=(2, 8, 64, 256, 1024, 4096))
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.roots, args.load, args.budget_kib * 1024, args.seed)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
