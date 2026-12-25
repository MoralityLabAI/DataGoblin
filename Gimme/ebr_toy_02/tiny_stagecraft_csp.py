#!/usr/bin/env python3
"""Tiny transparent Stagecraft CSP fixture for EBR-TOY-02.

Problem family:
  - G = 6 scenes, K = 3 staging choices per scene (3^6 = 729 total assignments).
  - Exact exhaustive symbolic enumeration and verification Phi_exact(x, y_hat) runs
    in < 0.5 ms per world via vectorized NumPy evaluation over all 729 states.
  - Explicit structural separation between:
      * Local constraints (unary scene givens + adjacent pairwise constraints |i-j|=1),
        measuring local violation deficit V_C(x, y_hat) in [0, 1].
      * Global cross-scene constraints (long-range cast/prop mutual exclusions,
        ordering, and dependency constraints |i-j| >= 2, plus a global staging prop
        cardinality cap count(c) <= cap_max), measuring global violation deficit V_G(x, y_hat).
  - Explicit decoy local-consistency traps: every generated world is guaranteed to
    contain at least 2 decoy assignments with V_C = 0 (100% locally consistent)
    yet V_G > 0 (globally wrong, Phi_exact = 0).
  - Strictly disjoint independent roots across train (256), dev (64), and heldout (64),
    each balanced 50/50 between unique-solution (|Y*| = 1) and multi-solution (|Y*| >= 2)
    SAT worlds, with canonical SHA-256 fingerprint deduplication across all splits.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

NUM_SCENES = 6
NUM_CHOICES = 3
NUM_ASSIGNMENTS = NUM_CHOICES ** NUM_SCENES  # 729

# Exact table of all 729 discrete assignments in lexicographic order: shape [729, 6]
ALL_ASSIGNMENTS = np.array(
    list(itertools.product(range(NUM_CHOICES), repeat=NUM_SCENES)),
    dtype=np.int64,
)

# Node feature dims:
#   6 (scene one-hot) + 3 (unary forbidden mask) +
#   3 (cap choice one-hot) + 3 (cap value one-hot in {1, 2, 3})
NODE_FEAT_DIM = 15

# Edge feature dims per directed pair (i, j):
#   9 (local forbidden 3x3 flattened) + 9 (global forbidden 3x3 flattened) +
#   2 ([has_local_constraint, has_global_constraint])
EDGE_FEAT_DIM = 20

# Disjoint root seed bands per split
SPLIT_SEED_BANDS: dict[str, tuple[int, int]] = {
    "train": (100_000, 199_999),
    "dev": (200_000, 299_999),
    "heldout": (300_000, 399_999),
}


@dataclass(frozen=True)
class PairConstraint:
    i: int
    j: int
    kind: str  # "neq", "eq", "lt", "leq", "imply", "forbid_pair"
    param_a: int = 0
    param_b: int = 0
    is_global: bool = False

    def forbidden_matrix(self) -> np.ndarray:
        """Return 3x3 binary matrix M[a, b] == 1 iff (y_i=a, y_j=b) violates this constraint."""
        m = np.zeros((NUM_CHOICES, NUM_CHOICES), dtype=np.float32)
        for a in range(NUM_CHOICES):
            for b in range(NUM_CHOICES):
                if self.kind == "neq":
                    viol = a == b
                elif self.kind == "eq":
                    viol = a != b
                elif self.kind == "lt":
                    viol = not (a < b)
                elif self.kind == "leq":
                    viol = not (a <= b)
                elif self.kind == "imply":
                    # y_i == param_a => y_j == param_b
                    viol = (a == self.param_a) and (b != self.param_b)
                elif self.kind == "forbid_pair":
                    viol = (a == self.param_a) and (b == self.param_b)
                else:
                    raise ValueError(f"Unknown pair constraint kind: {self.kind}")
                if viol:
                    m[a, b] = 1.0
        return m

    def canonical_tuple(self) -> tuple[Any, ...]:
        return (self.i, self.j, self.kind, self.param_a, self.param_b, self.is_global)


@dataclass(frozen=True)
class StagecraftWorld:
    root_id: str
    split: str
    seed: int
    unary_forbidden: tuple[tuple[int, ...], ...]  # shape [6, 3] in {0, 1}
    local_pairs: tuple[PairConstraint, ...]
    global_pairs: tuple[PairConstraint, ...]
    cap_choice: int  # choice c in {0, 1, 2}
    cap_max: int  # max allowed count of cap_choice across all 6 scenes (in {1, 2, 3})
    valid_solutions: tuple[tuple[int, ...], ...]
    decoy_assignments: tuple[tuple[int, ...], ...]
    fingerprint: str

    @property
    def n_solutions(self) -> int:
        return len(self.valid_solutions)

    @property
    def is_multi_solution(self) -> bool:
        return len(self.valid_solutions) >= 2

    @property
    def n_decoys(self) -> int:
        return len(self.decoy_assignments)


def _eval_world_all_729(
    unary_forb: np.ndarray,
    local_pairs: list[PairConstraint],
    global_pairs: list[PairConstraint],
    cap_choice: int,
    cap_max: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Vectorized exact evaluation of all 729 assignments.

    Returns (local_viol_counts [729], global_viol_counts [729], n_local_total, n_global_total).
    """
    A = ALL_ASSIGNMENTS
    local_v = np.zeros(NUM_ASSIGNMENTS, dtype=np.int32)
    n_local = 0

    for s in range(NUM_SCENES):
        if unary_forb[s].any():
            n_local += 1
            local_v += (unary_forb[s, A[:, s]] > 0.5).astype(np.int32)

    for pc in local_pairs:
        mat = pc.forbidden_matrix()
        n_local += 1
        local_v += (mat[A[:, pc.i], A[:, pc.j]] > 0.5).astype(np.int32)

    global_v = np.zeros(NUM_ASSIGNMENTS, dtype=np.int32)
    n_global = 0
    for pc in global_pairs:
        mat = pc.forbidden_matrix()
        n_global += 1
        global_v += (mat[A[:, pc.i], A[:, pc.j]] > 0.5).astype(np.int32)

    # Global cardinality cap constraint: count(y == cap_choice) <= cap_max
    n_global += 1
    cnt = (A == cap_choice).sum(axis=1)
    global_v += (cnt > cap_max).astype(np.int32)

    return local_v, global_v, max(1, n_local), max(1, n_global)


def canonical_world_fingerprint(
    unary_forb: np.ndarray,
    local_pairs: list[PairConstraint],
    global_pairs: list[PairConstraint],
    cap_choice: int,
    cap_max: int,
) -> str:
    payload = {
        "u": unary_forb.astype(int).tolist(),
        "lp": sorted(pc.canonical_tuple() for pc in local_pairs),
        "gp": sorted(pc.canonical_tuple() for pc in global_pairs),
        "cc": int(cap_choice),
        "cm": int(cap_max),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_assignment(world: StagecraftWorld, y_hat: list[int] | tuple[int, ...] | np.ndarray) -> dict[str, Any]:
    """Exact symbolic verifier Phi_exact(x, y_hat) and local/global violation deficits."""
    y = [int(v) for v in y_hat]
    if len(y) != NUM_SCENES or any(v < 0 or v >= NUM_CHOICES for v in y):
        raise ValueError(f"Assignment must have length {NUM_SCENES} with values in 0..{NUM_CHOICES - 1}")

    local_viol = 0
    n_local = 0
    for s in range(NUM_SCENES):
        row = world.unary_forbidden[s]
        if any(row):
            n_local += 1
            if row[y[s]]:
                local_viol += 1

    for pc in world.local_pairs:
        n_local += 1
        if pc.forbidden_matrix()[y[pc.i], y[pc.j]] > 0.5:
            local_viol += 1

    global_viol = 0
    n_global = 0
    for pc in world.global_pairs:
        n_global += 1
        if pc.forbidden_matrix()[y[pc.i], y[pc.j]] > 0.5:
            global_viol += 1

    n_global += 1
    if sum(1 for v in y if v == world.cap_choice) > world.cap_max:
        global_viol += 1

    local_deficit = float(local_viol) / float(max(1, n_local))
    global_deficit = float(global_viol) / float(max(1, n_global))
    exact_ok = (local_viol == 0) and (global_viol == 0)
    is_decoy = (local_viol == 0) and (global_viol > 0)

    return {
        "exact_solved": bool(exact_ok),
        "local_satisfied": bool(local_viol == 0),
        "is_decoy_false_consistent": bool(is_decoy),
        "local_violations": int(local_viol),
        "n_local_constraints": int(n_local),
        "local_deficit_vc": local_deficit,
        "global_violations": int(global_viol),
        "n_global_constraints": int(n_global),
        "global_deficit_vg": global_deficit,
        "total_violations": int(local_viol + global_viol),
    }


def exact_symbolic_solve(world: StagecraftWorld) -> dict[str, Any]:
    """Exact exhaustive symbolic CSP solver (ORACLE_exact_symbolic_csp) with wall-clock timing."""
    t0 = time.perf_counter()
    u_arr = np.asarray(world.unary_forbidden, dtype=np.float32)
    lv, gv, n_loc, n_glob = _eval_world_all_729(
        u_arr,
        list(world.local_pairs),
        list(world.global_pairs),
        world.cap_choice,
        world.cap_max,
    )
    valid_mask = (lv == 0) & (gv == 0)
    decoy_mask = (lv == 0) & (gv > 0)
    valid_sols = [tuple(int(v) for v in row) for row in ALL_ASSIGNMENTS[valid_mask]]
    decoy_sols = [tuple(int(v) for v in row) for row in ALL_ASSIGNMENTS[decoy_mask]]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "best_solution": valid_sols[0] if valid_sols else None,
        "all_solutions": valid_sols,
        "n_solutions": len(valid_sols),
        "n_decoys": len(decoy_sols),
        "n_local_constraints": int(n_loc),
        "n_global_constraints": int(n_glob),
        "elapsed_ms": float(elapsed_ms),
    }


def check_mode_coverage(
    world: StagecraftWorld,
    candidate_assignments: list[tuple[int, ...] | list[int]],
) -> dict[str, Any]:
    """Check multi-solution mode coverage among a batch of candidate predictions."""
    valid_set = set(world.valid_solutions)
    discovered = set()
    n_valid_hits = 0
    for cand in candidate_assignments:
        tup = tuple(int(v) for v in cand)
        if tup in valid_set:
            n_valid_hits += 1
            discovered.add(tup)
    total_modes = len(valid_set)
    return {
        "n_candidates": len(candidate_assignments),
        "n_valid_hits": int(n_valid_hits),
        "n_distinct_modes_found": len(discovered),
        "n_total_modes": int(total_modes),
        "mode_coverage_fraction": float(len(discovered) / max(1, total_modes)),
        "hit_any_valid": bool(n_valid_hits > 0),
    }


def encode_world(world: StagecraftWorld) -> tuple[np.ndarray, np.ndarray]:
    """Lossless tensor encoding (node_feats [6, 15], edge_feats [6, 6, 20]) for all neural models."""
    node_feats = np.zeros((NUM_SCENES, NODE_FEAT_DIM), dtype=np.float32)
    u_arr = np.asarray(world.unary_forbidden, dtype=np.float32)

    cap_choice_oh = np.zeros(NUM_CHOICES, dtype=np.float32)
    cap_choice_oh[world.cap_choice] = 1.0
    cap_max_oh = np.zeros(3, dtype=np.float32)
    cap_max_oh[max(0, min(2, world.cap_max - 1))] = 1.0

    for s in range(NUM_SCENES):
        node_feats[s, s] = 1.0  # scene ID one-hot [0..5]
        node_feats[s, 6:9] = u_arr[s]  # unary forbidden [6..8]
        node_feats[s, 9:12] = cap_choice_oh  # cap choice [9..11]
        node_feats[s, 12:15] = cap_max_oh  # cap max [12..14]

    edge_feats = np.zeros((NUM_SCENES, NUM_SCENES, EDGE_FEAT_DIM), dtype=np.float32)
    for pc in world.local_pairs:
        mat = pc.forbidden_matrix()
        edge_feats[pc.i, pc.j, 0:9] = np.maximum(edge_feats[pc.i, pc.j, 0:9], mat.reshape(-1))
        edge_feats[pc.j, pc.i, 0:9] = np.maximum(edge_feats[pc.j, pc.i, 0:9], mat.T.reshape(-1))
        edge_feats[pc.i, pc.j, 18] = 1.0
        edge_feats[pc.j, pc.i, 18] = 1.0

    for pc in world.global_pairs:
        mat = pc.forbidden_matrix()
        edge_feats[pc.i, pc.j, 9:18] = np.maximum(edge_feats[pc.i, pc.j, 9:18], mat.reshape(-1))
        edge_feats[pc.j, pc.i, 9:18] = np.maximum(edge_feats[pc.j, pc.i, 9:18], mat.T.reshape(-1))
        edge_feats[pc.i, pc.j, 19] = 1.0
        edge_feats[pc.j, pc.i, 19] = 1.0

    return node_feats, edge_feats


def _sample_candidate_world(rng: np.random.Generator, want_multi: bool) -> tuple[
    np.ndarray,
    list[PairConstraint],
    list[PairConstraint],
    int,
    int,
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
] | None:
    """Sample a structured Stagecraft CSP world with local vs global constraints and decoy traps."""
    y_star = rng.integers(0, NUM_CHOICES, size=NUM_SCENES)

    # 1. Unary scene givens: fix 1-2 anchor scenes + forbid 1 option on 1-2 additional scenes
    unary_forb = np.zeros((NUM_SCENES, NUM_CHOICES), dtype=np.float32)
    n_pinned = 1 if want_multi else 2
    pinned_scenes = rng.choice(NUM_SCENES, size=n_pinned, replace=False)
    for s in pinned_scenes:
        for c in range(NUM_CHOICES):
            if c != int(y_star[s]):
                unary_forb[s, c] = 1.0

    rem_scenes = [s for s in range(NUM_SCENES) if s not in set(int(x) for x in pinned_scenes)]
    n_forb = int(rng.integers(1, 3))
    for s in rng.choice(rem_scenes, size=n_forb, replace=False):
        others = [c for c in range(NUM_CHOICES) if c != int(y_star[s])]
        unary_forb[s, int(rng.choice(others))] = 1.0

    # 2. Local adjacent chain constraints along (0,1)..(4,5): mutual exclusions, ordering, continuity
    local_pairs: list[PairConstraint] = []
    n_local_edges = 4 if want_multi else 5
    adj_indices = sorted(int(i) for i in rng.choice(NUM_SCENES - 1, size=n_local_edges, replace=False))
    for i in adj_indices:
        j = i + 1
        a, b = int(y_star[i]), int(y_star[j])
        compat_kinds: list[PairConstraint] = []
        if a != b:
            compat_kinds.append(PairConstraint(i, j, "neq", is_global=False))
        else:
            compat_kinds.append(PairConstraint(i, j, "eq", is_global=False))
        if a < b:
            compat_kinds.append(PairConstraint(i, j, "lt", is_global=False))
        if a <= b:
            compat_kinds.append(PairConstraint(i, j, "leq", is_global=False))
        compat_kinds.append(PairConstraint(i, j, "imply", a, b, is_global=False))
        local_pairs.append(compat_kinds[int(rng.integers(0, len(compat_kinds)))])

    # 3. Cross-scene global constraints (|i - j| >= 2): mutual exclusions, equality, ordering, dependencies
    # Focus on clean recurring Stagecraft cross-scene couplings (acts 0-3, 1-4, 2-5, 0-5, 0-4, 1-5)
    cross_pool = [(0, 3), (1, 4), (2, 5), (0, 5), (0, 4), (1, 5), (0, 2), (3, 5)]
    n_global_edges = int(rng.integers(2, 4)) if want_multi else int(rng.integers(3, 5))
    chosen_g_idx = rng.choice(len(cross_pool), size=n_global_edges, replace=False)
    global_pairs: list[PairConstraint] = []
    for idx in sorted(int(k) for k in chosen_g_idx):
        i, j = cross_pool[idx]
        a, b = int(y_star[i]), int(y_star[j])
        compat_g: list[PairConstraint] = []
        if a != b:
            compat_g.append(PairConstraint(i, j, "neq", is_global=True))
        else:
            compat_g.append(PairConstraint(i, j, "eq", is_global=True))
        if a < b:
            compat_g.append(PairConstraint(i, j, "lt", is_global=True))
        compat_g.append(PairConstraint(i, j, "imply", a, b, is_global=True))
        global_pairs.append(compat_g[int(rng.integers(0, len(compat_g)))])

    # 4. Global cardinality cap constraint: count(y == cap_choice) <= cap_max
    cap_choice = int(rng.integers(0, NUM_CHOICES))
    star_cnt = int((y_star == cap_choice).sum())
    if star_cnt > 3:
        return None
    cap_max = int(max(1, min(3, star_cnt)))

    lv, gv, _, _ = _eval_world_all_729(unary_forb, local_pairs, global_pairs, cap_choice, cap_max)
    valid_mask = (lv == 0) & (gv == 0)
    decoy_mask = (lv == 0) & (gv > 0)
    n_sol = int(valid_mask.sum())
    n_dec = int(decoy_mask.sum())

    if n_dec < 2:
        return None
    if want_multi:
        if not (2 <= n_sol <= 6):
            return None
    else:
        if n_sol != 1:
            return None

    valid_sols = tuple(tuple(int(v) for v in row) for row in ALL_ASSIGNMENTS[valid_mask])
    decoy_sols = tuple(tuple(int(v) for v in row) for row in ALL_ASSIGNMENTS[decoy_mask])
    return unary_forb, local_pairs, global_pairs, cap_choice, cap_max, valid_sols, decoy_sols


def build_stagecraft_splits(
    n_train: int = 256,
    n_dev: int = 64,
    n_heldout: int = 64,
) -> dict[str, list[StagecraftWorld]]:
    """Build strictly disjoint train / dev / heldout independent Stagecraft roots."""
    counts = {"train": n_train, "dev": n_dev, "heldout": n_heldout}
    seen_fingerprints: set[str] = set()
    splits: dict[str, list[StagecraftWorld]] = {}

    for split_name in ("train", "dev", "heldout"):
        n_target = counts[split_name]
        if n_target % 2 != 0:
            raise ValueError(f"{split_name} count must be even for 50/50 unique/multi balance")
        n_unique_target = n_target // 2
        n_multi_target = n_target // 2

        seed_lo, seed_hi = SPLIT_SEED_BANDS[split_name]
        cur_seed = seed_lo
        unique_worlds: list[StagecraftWorld] = []
        multi_worlds: list[StagecraftWorld] = []

        while len(unique_worlds) < n_unique_target or len(multi_worlds) < n_multi_target:
            if cur_seed > seed_hi:
                raise RuntimeError(f"Exhausted seed band for split {split_name}")
            want_multi = len(multi_worlds) < n_multi_target and (
                len(unique_worlds) >= n_unique_target or (cur_seed % 2 == 1)
            )
            rng = np.random.default_rng(cur_seed)
            res = _sample_candidate_world(rng, want_multi=want_multi)
            cur_seed += 1
            if res is None:
                continue
            unary_forb, local_pairs, global_pairs, cap_choice, cap_max, valid_sols, decoy_sols = res
            fp = canonical_world_fingerprint(unary_forb, local_pairs, global_pairs, cap_choice, cap_max)
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
            bucket = multi_worlds if want_multi else unique_worlds
            bucket.append(
                StagecraftWorld(
                    root_id=f"{split_name}_tmp",
                    split=split_name,
                    seed=cur_seed - 1,
                    unary_forbidden=tuple(tuple(int(x) for x in row) for row in unary_forb),
                    local_pairs=tuple(local_pairs),
                    global_pairs=tuple(global_pairs),
                    cap_choice=cap_choice,
                    cap_max=cap_max,
                    valid_solutions=valid_sols,
                    decoy_assignments=decoy_sols,
                    fingerprint=fp,
                )
            )

        ordered: list[StagecraftWorld] = []
        for idx in range(n_unique_target):
            for raw_w in (unique_worlds[idx], multi_worlds[idx]):
                ordered.append(
                    StagecraftWorld(
                        root_id=f"{split_name}_{len(ordered):03d}",
                        split=raw_w.split,
                        seed=raw_w.seed,
                        unary_forbidden=raw_w.unary_forbidden,
                        local_pairs=raw_w.local_pairs,
                        global_pairs=raw_w.global_pairs,
                        cap_choice=raw_w.cap_choice,
                        cap_max=raw_w.cap_max,
                        valid_solutions=raw_w.valid_solutions,
                        decoy_assignments=raw_w.decoy_assignments,
                        fingerprint=raw_w.fingerprint,
                    )
                )
        splits[split_name] = ordered

    return splits


def summarize_splits(splits: dict[str, list[StagecraftWorld]]) -> dict[str, Any]:
    """Audit split disjointness, balance, decoy coverage, and exact symbolic solver latency."""
    all_fps: set[str] = set()
    all_seeds: set[int] = set()
    summary: dict[str, Any] = {}
    for name, worlds in splits.items():
        fps = {w.fingerprint for w in worlds}
        seeds = {w.seed for w in worlds}
        assert len(fps) == len(worlds), f"Duplicate fingerprint within {name}"
        assert not (fps & all_fps), f"Cross-split fingerprint overlap on {name}"
        assert not (seeds & all_seeds), f"Cross-split seed overlap on {name}"
        all_fps |= fps
        all_seeds |= seeds

        times_ms = []
        for w in worlds:
            res = exact_symbolic_solve(w)
            assert res["n_solutions"] == w.n_solutions
            times_ms.append(res["elapsed_ms"])

        summary[name] = {
            "n_roots": len(worlds),
            "n_unique_solution": sum(1 for w in worlds if w.n_solutions == 1),
            "n_multi_solution": sum(1 for w in worlds if w.n_solutions >= 2),
            "mean_solutions": float(np.mean([w.n_solutions for w in worlds])),
            "max_solutions": int(max(w.n_solutions for w in worlds)),
            "min_decoys": int(min(w.n_decoys for w in worlds)),
            "mean_decoys": float(np.mean([w.n_decoys for w in worlds])),
            "mean_exact_solve_ms": float(np.mean(times_ms)),
            "max_exact_solve_ms": float(np.max(times_ms)),
            "seed_range": [int(min(seeds)), int(max(seeds))],
        }
    summary["all_splits_fingerprint_disjoint"] = True
    summary["total_unique_roots"] = len(all_fps)
    return summary


if __name__ == "__main__":
    t0 = time.perf_counter()
    splits = build_stagecraft_splits(256, 64, 64)
    dt = time.perf_counter() - t0
    info = summarize_splits(splits)
    info["build_seconds"] = round(dt, 4)
    print(json.dumps(info, indent=2))
