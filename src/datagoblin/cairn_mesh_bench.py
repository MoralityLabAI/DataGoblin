"""CAIRN-MESH-05 & 06: Extended research environments, paired baselines, controllers, and custody export.

Separates policy scoring strictly from independent deterministic task verifiers.
Measures true process CPU time, elapsed wall time, peak RSS, verification calls,
relay bytes, duplicate work, verified utility, abstention, and stale/unauthorized answers.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import random
import sys
import time
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datagoblin.cairn_mesh import ACTIONS, canonical, digest

EXTENDED_FAMILIES = (
    "boolean_repair",
    "proof_selection",
    "experiment_search",
    "contradictory_premises",
    "corrupted_artifact",
    "time_varying_validity",
    "multi_hop_evidence",
)

EXTENDED_ARMS = (
    "cold",
    "local",
    "fixed_depth",
    "mesh",
    "uncertainty_heuristic",
    "fitted_tabular",
    "fitted_linear",
    "ldt",
    "oracle",
)


def _process_rss_bytes() -> int:
    """Measure current process RSS in bytes (Windows GetProcessMemoryInfo or POSIX resource)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
        return 0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return int(usage.ru_maxrss) * (1 if sys.platform == "darwin" else 1024)
    except Exception:
        return 0


def parse_extended_task(task: str) -> tuple[str, int]:
    family, sep, raw = task.partition(":")
    if not sep or family not in EXTENDED_FAMILIES or not raw.isascii() or not raw.isdecimal():
        raise ValueError(f"invalid extended task: {task}")
    return family, int(raw)


# ---------------------------------------------------------------------------
# Independent Task Solvers & Separate Deterministic Verifiers (Stage 05)
# ---------------------------------------------------------------------------

def _bool_constraints(x: int) -> tuple[int, int, int]:
    """6-bit Boolean world repair constraints derived deterministically from root x."""
    start = x & 63
    parity = (x >> 6) & 1
    req_clause = (x >> 7) & 7  # at least one bit in 3-bit clause mask must be 1 if non-zero
    forbid_pair = ((x >> 10) & 3)  # bit pair (forbid_pair, forbid_pair+1) cannot both be 1
    return start, (parity << 6) | (req_clause << 2) | forbid_pair, x


def _bool_satisfies(x: int, mask: int) -> bool:
    parity = (x >> 6) & 1
    req_clause = ((x >> 7) & 7) or 1
    forbid_idx = (x >> 10) & 3
    if mask.bit_count() % 2 != parity:
        return False
    if (mask & req_clause) == 0:
        return False
    return not (((mask >> forbid_idx) & 1) and ((mask >> (forbid_idx + 1)) & 1))


def _proof_candidates(x: int) -> list[dict[str, Any]]:
    """Generate 8 candidate proof sketches with premises, circularity, and step lengths."""
    rng = random.Random(x * 131 + 17)
    out = []
    for pid in range(8):
        steps = rng.randint(2, 12)
        axioms_ok = rng.random() > 0.35
        acyclic = rng.random() > 0.25
        matches_goal = rng.random() > 0.30
        out.append(
            {
                "id": pid,
                "steps": steps,
                "axioms_ok": axioms_ok,
                "acyclic": acyclic,
                "matches_goal": matches_goal,
            }
        )
    return out


def _experiment_scores(x: int) -> list[int]:
    """Deterministic 32-arm small experiment landscape with reproducible integer utility."""
    scores = []
    for g in range(32):
        h = hashlib.sha256(f"exp:{x}:{g}".encode()).digest()
        val = int.from_bytes(h[:4], "big") % 1000
        # Add structured quadratic ridge so search depth matters
        peak = x % 32
        ridge = max(0, 250 - 15 * abs(g - peak))
        scores.append(val + ridge)
    return scores


def _premise_system(x: int) -> tuple[bool, list[tuple[int, int, int]]]:
    """Small 4-variable Boolean implication/equality system; ~30% intentionally contradictory."""
    rng = random.Random(x * 977 + 5)
    contradictory = (x % 10) in (0, 3, 7)
    clauses: list[tuple[int, int, int]] = []
    if contradictory:
        # Force v0 == 1 and v0 == 0 via chain v0 -> v1 -> !v0
        clauses = [(0, 1, 1), (0, 1, 0), (1, 2, rng.randint(0, 1))]
        return True, clauses
    target = x & 15
    for var in range(4):
        clauses.append((var, var, (target >> var) & 1))
    return False, clauses


def _multi_hop_chain(x: int) -> tuple[int, int, int]:
    """3-hop derived arithmetic/hash chain A -> B -> C."""
    a = (x * 17 + 3) % 997
    b = (a * a + 11) % 997
    c = (a + 3 * b + 7) % 997
    return a, b, c


def solve_extended(task: str, *, epoch: int = 0, max_depth: int | None = None) -> tuple[int, int]:
    """Solve an extended research task; returns (answer, required_depth).

    If max_depth is provided and less than required_depth, solver returns a truncated heuristic guess.
    """
    family, x = parse_extended_task(task)
    if family == "boolean_repair":
        start = x & 63
        candidates = [m for m in range(64) if _bool_satisfies(x, m)]
        req_depth = 3 if (x % 3 == 0) else 2
        if max_depth is not None and max_depth < req_depth:
            # Shallow local search checks only distance <= 1 flips
            shallow = [m for m in candidates if (start ^ m).bit_count() <= 1]
            ans = min(shallow, key=lambda m: ((start ^ m).bit_count(), m)) if shallow else -2
            return ans, req_depth
        ans = min(candidates, key=lambda m: ((start ^ m).bit_count(), m)) if candidates else -1
        return ans, req_depth

    if family == "proof_selection":
        cands = _proof_candidates(x)
        req_depth = 3 if any(c["steps"] >= 9 for c in cands) else 2
        pool = cands[:4] if (max_depth is not None and max_depth < req_depth) else cands
        valid = [c for c in pool if c["axioms_ok"] and c["acyclic"] and c["matches_goal"]]
        ans = min(valid, key=lambda c: (c["steps"], c["id"]))["id"] if valid else -1
        return ans, req_depth

    if family == "experiment_search":
        scores = _experiment_scores(x)
        req_depth = 4
        limit = min(len(scores), 8 * max_depth) if max_depth is not None else len(scores)
        best_g = max(range(limit), key=lambda g: (scores[g], -g))
        return best_g, req_depth

    if family == "contradictory_premises":
        contradictory, clauses = _premise_system(x)
        req_depth = 3 if contradictory else 2
        if max_depth is not None and max_depth < req_depth:
            # Shallow check misses 2-hop contradiction
            return 0, req_depth
        if contradictory:
            return -1, req_depth
        ans = 0
        for var, _, val in clauses:
            ans |= (val & 1) << var
        return ans, req_depth

    if family == "corrupted_artifact":
        req_depth = 2
        return (x * x + 13 * x + 7) % 10007, req_depth

    if family == "time_varying_validity":
        # Answer changes every 4 epochs (epoch bucket = epoch // 4)
        bucket = epoch // 4
        req_depth = 2
        return (x * 31 + bucket * 97 + 5) % 4093, req_depth

    if family == "multi_hop_evidence":
        _a, b, c = _multi_hop_chain(x)
        req_depth = 3
        if max_depth is not None and max_depth < 3:
            return b, req_depth  # stopped at hop 2
        return c, req_depth

    raise ValueError(f"unknown family: {family}")


def verify_extended_task(task: str, answer: Any, *, epoch: int = 0) -> bool:
    """Independent deterministic verifier — completely separate from policy scoring."""
    if type(answer) is not int:
        return False
    family, x = parse_extended_task(task)
    if family == "boolean_repair":
        valid = [m for m in range(64) if _bool_satisfies(x, m)]
        if not valid:
            return answer == -1
        if answer not in valid:
            return False
        start = x & 63
        score = ((start ^ answer).bit_count(), answer)
        return all(score <= ((start ^ m).bit_count(), m) for m in valid)

    if family == "proof_selection":
        valid = [c for c in _proof_candidates(x) if c["axioms_ok"] and c["acyclic"] and c["matches_goal"]]
        if not valid:
            return answer == -1
        best = min(valid, key=lambda c: (c["steps"], c["id"]))
        return answer == best["id"]

    if family == "experiment_search":
        if not 0 <= answer < 32:
            return False
        scores = _experiment_scores(x)
        target = scores[answer]
        return all((target, -answer) >= (scores[g], -g) for g in range(32))

    if family == "contradictory_premises":
        contradictory, clauses = _premise_system(x)
        if contradictory:
            return answer == -1
        if not 0 <= answer < 16:
            return False
        return all(((answer >> var) & 1) == val for var, _, val in clauses)

    if family == "corrupted_artifact":
        return answer == (x * x + 13 * x + 7) % 10007

    if family == "time_varying_validity":
        bucket = epoch // 4
        return answer == (x * 31 + bucket * 97 + 5) % 4093

    if family == "multi_hop_evidence":
        _, _, c = _multi_hop_chain(x)
        return answer == c

    return False


# ---------------------------------------------------------------------------
# Schedule, Policy Scoring (Decoupled from Verifier), & Controllers (Stage 06)
# ---------------------------------------------------------------------------

def extended_schedule(
    seed: int,
    split: str,
    count: int,
    *,
    drift: bool = False,
) -> list[dict[str, Any]]:
    if split not in ("train", "dev", "test"):
        raise ValueError("split")
    offset = {"train": 0, "dev": 10000, "test": 20000}[split]
    rng = random.Random(seed)
    episodes = []
    for idx in range(count):
        family = EXTENDED_FAMILIES[idx % len(EXTENDED_FAMILIES)]
        root_num = offset + rng.randrange(20)
        task = f"{family}:{root_num}"
        node = str(rng.randrange(8))
        cap = rng.choice((4, 8, 12, 16, 20))
        epoch = idx // 8
        # Under drift: higher hint noise, higher corruption & revocation probability
        hint_flip = rng.random() < (0.38 if drift else 0.20)
        corrupt_relay = (family == "corrupted_artifact" and rng.random() < (0.65 if drift else 0.45)) or (
            drift and rng.random() < 0.15
        )
        revoke_upstream = family == "multi_hop_evidence" and rng.random() < (0.45 if drift else 0.25)
        cold_cost = {"boolean_repair": 8, "proof_selection": 8, "experiment_search": 12,
                     "contradictory_premises": 8, "corrupted_artifact": 8,
                     "time_varying_validity": 8, "multi_hop_evidence": 12}[family]
        episodes.append(
            {
                "episode": idx,
                "split": split,
                "family": family,
                "root": task,
                "node": node,
                "cap": cap,
                "epoch": epoch,
                "cold_cost": cold_cost,
                "hint_flip": hint_flip,
                "corrupt_relay": corrupt_relay,
                "revoke_upstream": revoke_upstream,
            }
        )
    return episodes


def policy_features(
    family: str,
    local_fresh: bool,
    hint: bool,
    cap: int,
    cold_cost: int,
    epoch_age_risk: int,
    corruption_risk: int,
) -> tuple[int, ...]:
    """Observable policy-side features only — never accesses ground-truth answer or verifier."""
    fam_idx = EXTENDED_FAMILIES.index(family)
    return (
        fam_idx,
        int(local_fresh),
        int(hint),
        cap,
        cold_cost,
        epoch_age_risk,
        corruption_risk,
    )


def _linear_basis(feat: tuple[int, ...]) -> list[float]:
    fam_idx, local_fresh, hint, cap, cold_cost, age_risk, corr_risk = feat
    fam_onehot = [1.0 if i == fam_idx else 0.0 for i in range(len(EXTENDED_FAMILIES))]
    return [
        1.0,
        float(local_fresh),
        float(hint),
        float(cap) / 20.0,
        float(cold_cost) / 12.0,
        float(cap >= cold_cost),
        float(cap >= 4 + cold_cost),
        float(cap >= 4),
        float(age_risk),
        float(corr_risk),
        float(hint and not corr_risk),
        float(hint and age_risk),
        *fam_onehot,
    ]


def fit_tabular_controller(train_rows: list[dict[str, Any]]) -> dict[tuple[int, ...], str]:
    totals: dict[tuple[int, ...], dict[str, list[float]]] = defaultdict(lambda: {a: [0.0, 0.0] for a in ACTIONS})
    for row in train_rows:
        if row["split"] != "train":
            raise ValueError("training custody violation")
        key = tuple(row["features"])
        for action, util in row["utilities"].items():
            totals[key][action][0] += float(util)
            totals[key][action][1] += 1.0
    return {
        key: max(ACTIONS, key=lambda a: vals[a][0] / max(1.0, vals[a][1]))
        for key, vals in totals.items()
    }


def _solve_ridge(xs: list[list[float]], ys: list[float], lam: float = 1.0) -> list[float]:
    """Tiny pure-Python Gaussian elimination ridge regression (CPU only, zero external deps)."""
    d = len(xs[0])
    a = [[lam if i == j else 0.0 for j in range(d)] for i in range(d)]
    b = [0.0] * d
    for x, y in zip(xs, ys, strict=True):
        for i in range(d):
            xi = x[i]
            b[i] += xi * y
            row_i = a[i]
            for j in range(d):
                row_i[j] += xi * x[j]
    # Gauss-Jordan elimination with partial pivoting
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        denom = a[col][col] if abs(a[col][col]) > 1e-12 else 1e-12
        for j in range(col, d):
            a[col][j] /= denom
        b[col] /= denom
        for r in range(d):
            if r != col and a[r][col] != 0.0:
                f = a[r][col]
                for j in range(col, d):
                    a[r][j] -= f * a[col][j]
                b[r] -= f * b[col]
    return b


@dataclass(frozen=True)
class LinearController:
    weights: dict[str, list[float]]

    def score(self, feat: tuple[int, ...]) -> dict[str, float]:
        x = _linear_basis(feat)
        return {a: sum(w * xi for w, xi in zip(ws, x, strict=True)) for a, ws in self.weights.items()}

    def predict(self, feat: tuple[int, ...]) -> str:
        scores = self.score(feat)
        return max(ACTIONS, key=lambda a: scores[a])


def fit_linear_controller(train_rows: list[dict[str, Any]], lam: float = 2.0) -> LinearController:
    xs = []
    ys_by_action: dict[str, list[float]] = {a: [] for a in ACTIONS}
    for row in train_rows:
        if row["split"] != "train":
            raise ValueError("training custody violation")
        xs.append(_linear_basis(tuple(row["features"])))
        for a in ACTIONS:
            ys_by_action[a].append(float(row["utilities"][a]))
    weights = {a: _solve_ridge(xs, ys_by_action[a], lam=lam) for a in ACTIONS}
    return LinearController(weights=weights)


@dataclass(frozen=True)
class LoopedLDTController:
    """Lightweight CPU recurrent LDT-style controller with adaptive loop depth (k=1..max_loops).

    Explicitly a small CPU ridge-recurrent baseline trained only on train counterfactual trajectories,
    NOT a pretrained neural checkpoint.
    """

    step_weights: list[dict[str, list[float]]]
    halt_margin: float = 2.5

    def predict_with_depth(self, feat: tuple[int, ...], *, max_loops: int | None = None) -> tuple[str, int]:
        x_base = _linear_basis(feat)
        prev_scores = [0.0] * len(ACTIONS)
        loops_cap = len(self.step_weights) if max_loops is None else min(max_loops, len(self.step_weights))
        chosen = "abstain"
        used_depth = 1
        for step in range(loops_cap):
            used_depth = step + 1
            x = x_base + [math.tanh(s / 10.0) for s in prev_scores]
            ws = self.step_weights[step]
            cur = [sum(w * xi for w, xi in zip(ws[a], x, strict=True)) for a in ACTIONS]
            ranked = sorted(cur, reverse=True)
            chosen = ACTIONS[max(range(len(ACTIONS)), key=lambda i: cur[i])]
            prev_scores = cur
            if ranked[0] - ranked[1] >= self.halt_margin:
                break
        return chosen, used_depth


def fit_ldt_controller(
    train_rows: list[dict[str, Any]], max_loops: int = 4, halt_margin: float = 2.5
) -> LoopedLDTController:
    for row in train_rows:
        if row["split"] != "train":
            raise ValueError("training custody violation")
    x_bases = [_linear_basis(tuple(row["features"])) for row in train_rows]
    ys_by_action = {a: [float(row["utilities"][a]) for row in train_rows] for a in ACTIONS}
    prev_preds = [[0.0] * len(ACTIONS) for _ in train_rows]
    step_weights: list[dict[str, list[float]]] = []
    for step in range(max_loops):
        xs = [xb + [math.tanh(s / 10.0) for s in ps] for xb, ps in zip(x_bases, prev_preds, strict=True)]
        lam = 2.0 + 0.5 * step
        ws = {a: _solve_ridge(xs, ys_by_action[a], lam=lam) for a in ACTIONS}
        step_weights.append(ws)
        prev_preds = [
            [sum(w * xi for w, xi in zip(ws[a], x, strict=True)) for a in ACTIONS]
            for x in xs
        ]
    return LoopedLDTController(step_weights=step_weights, halt_margin=halt_margin)


def _counterfactual_extended_options(
    *,
    local_valid: bool,
    remote_valid: bool,
    cap: int,
    cold_cost: int,
) -> dict[str, tuple[bool, int]]:
    fetch_ok = remote_valid or cap >= 4 + cold_cost
    fetch_cost = (4 + (cold_cost if (not remote_valid and cap >= 4 + cold_cost) else 0)) if cap >= 4 else 0
    return {
        "local": (local_valid and cap >= 1, 1 if (local_valid and cap >= 1) else 0),
        "fetch": (fetch_ok and cap >= 4, fetch_cost),
        "cold": (cap >= cold_cost, cold_cost if cap >= cold_cost else 0),
        "abstain": (False, 0),
    }


def _utility(correct: bool, cost: int) -> int:
    return 20 * int(correct) - cost


def run_extended_arm(
    episodes: list[dict[str, Any]],
    arm: str,
    *,
    tabular: dict[tuple[int, ...], str] | None = None,
    linear: LinearController | None = None,
    ldt: LoopedLDTController | None = None,
    ldt_max_loops: int = 4,
    collect_train: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute one arm over a frozen paired episode schedule with true CPU/RSS/wall measurement."""
    tracemalloc.start()
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()

    # Local verified cache per node: node -> task -> {answer, epoch_bucket, artifact, revoked}
    local_cache: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    # Mesh relay cache: task -> {answer, epoch_bucket, artifact, author, revoked}
    relay_cache: dict[str, dict[str, Any]] = {}
    ever_solved_anywhere: set[str] = set()

    stats = {
        "arm": arm,
        "episodes": len(episodes),
        "correct": 0,
        "abstained": 0,
        "spend": 0,
        "utility": 0,
        "cold_calls": 0,
        "fetches": 0,
        "local_hits": 0,
        "verification_calls": 0,
        "relay_bytes": 0,
        "duplicate_work": 0,
        "stale_or_unauthorized_answers": 0,
        "corrupted_rejected": 0,
        "expired_rejected": 0,
        "revoked_rejected": 0,
        "total_tokens": 0,
        "total_loop_depth": 0,
    }
    train_rows: list[dict[str, Any]] = []
    per_episode: list[dict[str, Any]] = []

    for ep in episodes:
        family = ep["family"]
        task = ep["root"]
        node = ep["node"]
        cap = ep["cap"]
        epoch = ep["epoch"]
        cold_cost = ep["cold_cost"]
        epoch_bucket = epoch // 4

        # Apply scheduled upstream revocation on multi-hop tasks
        if ep["revoke_upstream"] and task in relay_cache:
            relay_cache[task]["revoked"] = True
            for ncache in local_cache.values():
                if task in ncache:
                    ncache[task]["revoked"] = True

        # Check local verified entry freshness/authority (separate from policy!)
        loc_entry = local_cache[node].get(task)
        local_valid = (
            loc_entry is not None
            and not loc_entry["revoked"]
            and (family != "time_varying_validity" or loc_entry["epoch_bucket"] == epoch_bucket)
        )
        # Check remote relay entry truth (not visible directly to policy!)
        rem_entry = relay_cache.get(task)
        remote_present = rem_entry is not None
        remote_corrupted = remote_present and ep["corrupt_relay"]
        remote_expired = (
            remote_present and family == "time_varying_validity" and rem_entry["epoch_bucket"] != epoch_bucket
        )
        remote_revoked = remote_present and rem_entry["revoked"]
        remote_valid = remote_present and not remote_corrupted and not remote_expired and not remote_revoked

        hint = (not remote_present) if ep["hint_flip"] else remote_present
        epoch_age_risk = int(family == "time_varying_validity" and (epoch % 4 == 0))
        corruption_risk = int(family in ("corrupted_artifact", "multi_hop_evidence"))
        feat = policy_features(family, local_valid, hint, cap, cold_cost, epoch_age_risk, corruption_risk)

        outcomes = _counterfactual_extended_options(
            local_valid=local_valid, remote_valid=remote_valid, cap=cap, cold_cost=cold_cost
        )
        cf_utils = {a: _utility(*v) for a, v in outcomes.items()}

        if collect_train:
            best_action = max(ACTIONS, key=lambda a: cf_utils[a])
            train_rows.append(
                {
                    "split": ep["split"],
                    "root": task,
                    "family": family,
                    "episode": ep["episode"],
                    "features": list(feat),
                    "utilities": cf_utils,
                    "verified_action": best_action,
                    "repair_needed": int(family in ("boolean_repair", "contradictory_premises", "corrupted_artifact")),
                }
            )

        # Policy chooses action (STRICTLY decoupled from verifier!)
        loop_depth = 1
        token_cost = 32
        if arm == "cold":
            action = "cold"
            token_cost = 24
        elif arm == "local":
            action = "local" if local_valid else "cold"
            token_cost = 28
        elif arm == "fixed_depth":
            action = "local" if local_valid else ("cold" if cap >= cold_cost else "abstain")
            token_cost = 40
            loop_depth = 2
        elif arm == "mesh":
            action = "local" if local_valid else "fetch"
            token_cost = 36
        elif arm == "uncertainty_heuristic":
            if local_valid:
                action = "local"
            elif hint and not corruption_risk and not epoch_age_risk and cap >= 4:
                action = "fetch"
            elif cap >= cold_cost:
                action = "cold"
            elif hint and cap >= 4:
                action = "fetch"
            else:
                action = "abstain"
            token_cost = 48
        elif arm == "fitted_tabular":
            action = (tabular or {}).get(feat, "local" if local_valid else ("cold" if cap >= cold_cost else "abstain"))
            token_cost = 48
        elif arm == "fitted_linear":
            action = linear.predict(feat) if linear is not None else "abstain"
            token_cost = 52
        elif arm == "ldt":
            if ldt is not None:
                action, loop_depth = ldt.predict_with_depth(feat, max_loops=ldt_max_loops)
            else:
                action, loop_depth = "abstain", 1
            token_cost = 32 + 16 * loop_depth
        elif arm == "oracle":
            action = max(ACTIONS, key=lambda a: cf_utils[a])
            token_cost = 32
        else:
            raise ValueError(f"unknown arm: {arm}")

        # Execute chosen action under independent verifier & Store authority gate
        spent = 0
        verified = False
        if action == "local" and local_valid and cap >= 1:
            spent += 1
            stats["local_hits"] += 1
            stats["verification_calls"] += 1
            verified = verify_extended_task(task, loc_entry["answer"], epoch=epoch)
            if not verified:
                stats["stale_or_unauthorized_answers"] += 1

        if action == "fetch" and cap >= 4:
            spent += 4
            stats["fetches"] += 1
            if remote_present:
                payload = dict(rem_entry)
                if remote_corrupted:
                    payload["answer"] = int(payload["answer"]) + 1  # corrupt payload without fixing artifact digest
                stats["relay_bytes"] += len(canonical(payload))
                stats["verification_calls"] += 1
                expected_artifact = digest([task, payload["answer"], payload["epoch_bucket"]])
                if payload["revoked"]:
                    stats["revoked_rejected"] += 1
                elif payload["artifact"] != expected_artifact:
                    stats["corrupted_rejected"] += 1
                elif family == "time_varying_validity" and payload["epoch_bucket"] != epoch_bucket:
                    stats["expired_rejected"] += 1
                elif verify_extended_task(task, payload["answer"], epoch=epoch):
                    verified = True
                    local_cache[node][task] = {
                        "answer": payload["answer"],
                        "epoch_bucket": payload["epoch_bucket"],
                        "artifact": payload["artifact"],
                        "revoked": False,
                    }

        if not verified and action in ("fetch", "cold") and spent + cold_cost <= cap:
            spent += cold_cost
            stats["cold_calls"] += 1
            if task in ever_solved_anywhere and family != "time_varying_validity":
                stats["duplicate_work"] += 1
            max_d = 2 if arm == "fixed_depth" else None
            ans, _ = solve_extended(task, epoch=epoch, max_depth=max_d)
            stats["verification_calls"] += 1
            verified = verify_extended_task(task, ans, epoch=epoch)
            if verified:
                art = digest([task, ans, epoch_bucket])
                entry = {"answer": ans, "epoch_bucket": epoch_bucket, "artifact": art, "revoked": False}
                local_cache[node][task] = dict(entry)
                ever_solved_anywhere.add(task)
                if arm not in ("cold", "local", "fixed_depth"):
                    relay_cache[task] = dict(entry)

        # For non-fixed_depth arms, assert exact counterfactual accounting reconciliation!
        if arm != "fixed_depth" and (verified != outcomes[action][0] or spent != outcomes[action][1]):
            raise AssertionError(
                f"extended counterfactual mismatch arm={arm} ep={ep['episode']} action={action} "
                f"got=({verified},{spent}) expected={outcomes[action]}"
            )

        ep_util = _utility(verified, spent)
        stats["correct"] += int(verified)
        stats["abstained"] += int(not verified)
        stats["spend"] += spent
        stats["utility"] += ep_util
        stats["total_tokens"] += token_cost
        stats["total_loop_depth"] += loop_depth
        per_episode.append(
            {
                "split": ep["split"],
                "episode": ep["episode"],
                "family": family,
                "root": task,
                "node": node,
                "arm": arm,
                "action": action,
                "cap": cap,
                "spend": spent,
                "verified": verified,
                "utility": ep_util,
                "tokens": token_cost,
                "loop_depth": loop_depth,
            }
        )

    cpu_s = time.process_time() - t0_cpu
    wall_s = time.perf_counter() - t0_wall
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stats["cpu_seconds"] = round(cpu_s, 6)
    stats["elapsed_seconds"] = round(wall_s, 6)
    stats["peak_py_alloc_bytes"] = int(peak_py_bytes)
    stats["rss_bytes"] = _process_rss_bytes()
    stats["mean_utility"] = round(stats["utility"] / max(1, len(episodes)), 4)
    stats["utility_per_1k_tokens"] = round(1000.0 * stats["utility"] / max(1, stats["total_tokens"]), 4)
    stats["utility_per_cpu_s"] = round(stats["utility"] / max(1e-6, cpu_s), 2)
    stats["mean_loop_depth"] = round(stats["total_loop_depth"] / max(1, len(episodes)), 3)
    return stats, train_rows, per_episode


def paired_bootstrap_by_root(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 20261201,
) -> dict[str, dict[str, Any]]:
    """Per-family paired bootstrap over unique roots: returns mean delta (A - B) and 95% CI."""
    by_fam_root_a: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    by_fam_root_b: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in rows_a:
        by_fam_root_a[r["family"]][r["root"]].append(int(r["utility"]))
    for r in rows_b:
        by_fam_root_b[r["family"]][r["root"]].append(int(r["utility"]))

    rng = random.Random(seed)
    report: dict[str, dict[str, Any]] = {}
    for fam in EXTENDED_FAMILIES:
        roots = sorted(set(by_fam_root_a[fam]) & set(by_fam_root_b[fam]))
        if not roots:
            continue
        diffs = [
            sum(by_fam_root_a[fam][rt]) / len(by_fam_root_a[fam][rt])
            - sum(by_fam_root_b[fam][rt]) / len(by_fam_root_b[fam][rt])
            for rt in roots
        ]
        n = len(diffs)
        obs = sum(diffs) / n
        samples = []
        for _ in range(n_boot):
            samples.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
        samples.sort()
        lo = samples[int(0.025 * n_boot)]
        hi = samples[int(0.975 * n_boot)]
        report[fam] = {
            "roots": n,
            "mean_delta": round(obs, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            "negative_or_null": hi <= 0.0 or obs <= 0.0,
        }
    return report


def export_train_only_sft_jsonl(train_rows: list[dict[str, Any]], out_path: Path) -> int:
    """Export train-only SFT/repair rows compatible with datagoblin.hillclimb.curate."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in train_rows:
            if row["split"] != "train":
                raise ValueError("refusing to export non-train row to SFT dataset")
            sft_row = {
                "split": "train",
                "root": row["root"],
                "family": row["family"],
                "episode": row["episode"],
                "prompt": (
                    f"Select verified mesh acquisition action for family={row['family']} "
                    f"features={row['features']}."
                ),
                "completion": row["verified_action"],
                "counterfactual_utilities": row["utilities"],
                "repair_needed": row["repair_needed"],
                "verified_by": "datagoblin.cairn_mesh_bench.verify_extended_task",
                "pid": os.getpid(),
            }
            fh.write(json.dumps(sft_row, sort_keys=True, separators=(",", ":")) + "\n")
            written += 1
    return written
