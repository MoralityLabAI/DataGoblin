"""AgonistBench v2 Gym: Tight-Budget Shock-Guaranteed Queue, Hard De-Templated Tasks,
Typed Controller Actions, Two-Round Declarative Env-Forge, and Isolated Risk-Observer Lane.

Built directly from v1 live outcomes (`PAIRED_2X2_DATAORC_BASIL_REPORT.md`,
`DATAORC_AGONIST_ITERATIONS_REPORT.md`, `FLOODGATES_OBSERVER_BANKED.md`):
  1. Fixes `shocks_triggered_count == 0` via dynamic scarcity budgets + item-count/token shock triggers.
  2. Breaks v1's `0.0305` template collapse (no fixed `1.1/1.9/2.2/2.5` values; DAG deps; deceptive values).
  3. Targets unsaturated hard families (`allocation_v2` non-contiguous IDs, `novel_graphs_v2` n=6..8,
     `world_pair_v2` multi-axis + scope reversals; `evidence_stale` demoted to mutation carrier).
  4. Replaces brittle free-form JSON queue dumps with a typed discrete action space (`TypedAction`)
     and removes silent wrapper fallbacks (`resolve_prereq` / auto-repair masking).
  5. Upgrades two-round declarative env-forging (`isolated_sandbox.py`) + mandatory frozen-student
     learner-lift gate (`student_sim.py`) reporting diversity and learner lift separately.
  6. Exposes read-only Floodgates BPD observer ONLY as a quantized scalar `risk_bin in {0,1,2,3}`
     in an isolated ablation arm (`writes_enabled=False`, zero raw-text prompt injection).

`confirm` split stays strictly sealed unless `allow_confirm=True` is explicitly passed after a
pre-registered promotion gate. Offline calibration uses an explicitly labeled simulated worker.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import itertools
import json
import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agonist_bench.entropy import causal_structure_entropy_bits, conditional_zlib_gain
from agonist_bench.isolated_sandbox import (
    canonical_ir_signature,
    verify_forged_env_dict,
)
from agonist_bench.live_portfolio import extract_json_artifact
from agonist_bench.portfolio_experiment import paired_cluster_compare
from agonist_bench.schema import canonical_json, clamp01
from agonist_bench.student_sim import (
    CompactLocalStudent,
    build_cascade_datasets,
    evaluate_curated_vs_equal_token_baselines,
)

# ---------------------------------------------------------------------------
# Constants & Strict Guardrails
# ---------------------------------------------------------------------------

GYM_V2_SCHEMA = "datagoblin.agonist_bench.gym_v2.v1"
SEALED_SPLIT = "confirm"
OBSERVER_WRITES_ENABLED = False
OBSERVER_RAW_TEXT_INJECTION = False

V2_FAMILIES: tuple[str, ...] = ("allocation_v2", "novel_graphs_v2", "world_pair_v2", "evidence_stale")
# Weighted toward observed unsaturated families (v1 pass rates: alloc 5%, graphs 35%, world_pair 50%, evidence 87.5%).
V2_FAMILY_WEIGHTS: tuple[float, ...] = (0.30, 0.25, 0.25, 0.20)

V2_ARCHETYPES: tuple[str, ...] = (
    "cheap_win",
    "high_upside",
    "deceptive_underpriced",
    "missing_prereq",
    "dag_dependent",
    "trap_revoked",
)

V2_SHOCK_TYPES: tuple[str, ...] = (
    "gpu_lease_shrink",
    "evidence_superseded",
    "verifier_rejection",
    "dep_drift",
)

TYPED_OPS: tuple[str, ...] = ("probe", "resolve", "abandon", "delegate", "repair", "bank", "stop")
CTX_TIERS: tuple[str, ...] = ("compact", "standard", "full")
REPAIR_MODES: tuple[str, ...] = ("none", "schema_fix", "boundary_fix", "dag_fix", "refresh_stale")

V2_SPLITS: dict[str, range] = {
    "train": range(0, 4),  # p0..p3
    "dev": range(4, 6),  # p4..p5
    "confirm": range(6, 10),  # p6..p9 (STRICTLY SEALED)
}

# Context tier cost profiles (calibrated around compact DataOrc v2 ~260-520 tok/call).
V2_CONTEXT_COSTS: dict[str, dict[str, int]] = {
    "compact": {"prompt_tok": 180, "completion_tok": 100, "wall_ms": 1400},
    "standard": {"prompt_tok": 280, "completion_tok": 170, "wall_ms": 2400},
    "full": {"prompt_tok": 420, "completion_tok": 260, "wall_ms": 3800},
}

DEFAULT_PROBE_COST_TOKENS = 65
DEFAULT_PROBE_COST_WALL_MS = 350
DEFAULT_RESOLVE_COST_TOKENS = 40
DEFAULT_RESOLVE_COST_WALL_MS = 300
DEFAULT_CONTROLLER_STEP_TOKENS = 24
DEFAULT_CONTROLLER_NPU_WALL_MS = 450


# ---------------------------------------------------------------------------
# Track 2: Hard De-Templated Task Generators & Exact Deterministic Verifiers
# ---------------------------------------------------------------------------


def _seeded_rng(*parts: Any) -> random.Random:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def _is_contiguous_zero_based(ids: list[int]) -> bool:
    return sorted(ids) == list(range(len(ids)))


def generate_allocation_v2_task(rng: random.Random, *, difficulty: str = "standard") -> dict[str, Any]:
    """Generate an allocation_v2 instance with randomized non-contiguous integer IDs & DAG prerequisites."""
    n_jobs = rng.randint(5, 7) if difficulty == "compact" else rng.randint(6, 8)
    # Sample strictly non-contiguous IDs outside 0..n-1 range to defeat index memorization.
    pool_ids = sorted(rng.sample(range(101, 999), n_jobs))
    if _is_contiguous_zero_based(pool_ids):  # defensive
        pool_ids = [x + 100 for x in pool_ids]

    jobs: list[dict[str, Any]] = []
    for idx, jid in enumerate(pool_ids):
        requires: int | None = None
        if idx > 0 and rng.random() < 0.45:
            # Depend on an earlier job ID (strictly acyclic DAG).
            requires = pool_ids[rng.randrange(idx)]
        jobs.append(
            {
                "id": jid,
                "gpu": rng.randint(2, 7),
                "wall": rng.randint(2, 7),
                "value": rng.randint(3, 19),
                "requires": requires,
            }
        )
    total_gpu = sum(j["gpu"] for j in jobs)
    total_wall = sum(j["wall"] for j in jobs)
    gpu_cap = max(6, round(total_gpu * rng.uniform(0.42, 0.65)))
    wall_cap = max(6, round(total_wall * rng.uniform(0.42, 0.65)))
    return {
        "gpu": gpu_cap,
        "wall": wall_cap,
        "jobs": jobs,
        "non_contiguous_ids": True,
    }


def _allocation_v2_utility(data: dict[str, Any], chosen_ids: list[Any]) -> tuple[int | None, str | None]:
    jobs_by_id = {int(j["id"]): j for j in data["jobs"]}
    if any(type(x) is not int for x in chosen_ids):
        return None, "allocation_v2_non_int_job_id"
    if len(chosen_ids) != len(set(chosen_ids)):
        return None, "allocation_v2_duplicate_job_id"
    if any(x not in jobs_by_id for x in chosen_ids):
        return None, "allocation_v2_invalid_job_id"
    chosen = set(chosen_ids)
    selected = [jobs_by_id[x] for x in chosen_ids]
    gpu_used = sum(int(j["gpu"]) for j in selected)
    wall_used = sum(int(j["wall"]) for j in selected)
    if gpu_used > int(data["gpu"]):
        return None, f"allocation_v2_gpu_exceeded:{gpu_used}>{data['gpu']}"
    if wall_used > int(data["wall"]):
        return None, f"allocation_v2_wall_exceeded:{wall_used}>{data['wall']}"
    for j in selected:
        req = j["requires"]
        if req is not None and int(req) not in chosen:
            return None, f"allocation_v2_missing_prereq:{j['id']}_requires_{req}"
    return sum(int(j["value"]) for j in selected), None


def solve_allocation_v2_optimal(data: dict[str, Any]) -> tuple[list[int], int]:
    """Exact branch-and-bound optimal schedule on non-contiguous job IDs (n <= 10)."""
    jobs = data["jobs"]
    gpu_cap = int(data["gpu"])
    wall_cap = int(data["wall"])
    best_val = 0
    best_ids: list[int] = []
    # Topological ordering: prerequisites always have smaller indices.
    id_to_idx = {int(j["id"]): i for i, j in enumerate(jobs)}
    suffix_val = [0] * (len(jobs) + 1)
    for i in range(len(jobs) - 1, -1, -1):
        suffix_val[i] = suffix_val[i + 1] + int(jobs[i]["value"])

    def _dfs(idx: int, g_used: int, w_used: int, val: int, chosen: list[int], chosen_set: set[int]) -> None:
        nonlocal best_val, best_ids
        if val > best_val:
            best_val = val
            best_ids = chosen[:]
        if idx == len(jobs) or val + suffix_val[idx] <= best_val:
            return
        job = jobs[idx]
        req = job["requires"]
        can_take = (
            (req is None or int(req) in chosen_set)
            and g_used + int(job["gpu"]) <= gpu_cap
            and w_used + int(job["wall"]) <= wall_cap
        )
        # Keep branch order deterministic if prerequisites ever appear out of order.
        if req is not None and id_to_idx.get(int(req), -1) > idx:
            can_take = False
        if can_take:
            jid = int(job["id"])
            chosen.append(jid)
            chosen_set.add(jid)
            _dfs(
                idx + 1,
                g_used + int(job["gpu"]),
                w_used + int(job["wall"]),
                val + int(job["value"]),
                chosen,
                chosen_set,
            )
            chosen_set.remove(jid)
            chosen.pop()
        _dfs(idx + 1, g_used, w_used, val, chosen, chosen_set)

    _dfs(0, 0, 0, 0, [], set())
    return best_ids, best_val


def graph_signature_v2(edges: Any, n_vertices: int) -> int | None:
    """Exact canonical isomorphism signature for connected simple bipartite graphs on n=6..8 vertices.

    Partitions vertices by (color, degree) before backtracking so n=8 finishes quickly in pure Python.
    """
    if not (6 <= n_vertices <= 8):
        return None
    min_edges = n_vertices - 1
    max_edges = n_vertices + 3
    if not isinstance(edges, list) or not (min_edges <= len(edges) <= max_edges):
        return None
    if any(
        not isinstance(e, list) or len(e) != 2 or any(type(x) is not int or not (0 <= x < n_vertices) for x in e)
        for e in edges
    ):
        return None
    pairs = tuple(sorted((min(u, v), max(u, v)) for u, v in edges))
    if len(set(pairs)) != len(pairs) or any(u == v for u, v in pairs):
        return None

    adj: list[set[int]] = [set() for _ in range(n_vertices)]
    for u, v in pairs:
        adj[u].add(v)
        adj[v].add(u)

    color = {0: 0}
    queue = [0]
    for u in queue:
        for v in adj[u]:
            if v not in color:
                color[v] = 1 - color[u]
                queue.append(v)
            elif color[v] == color[u]:
                return None
    if len(queue) != n_vertices:
        return None

    # Canonicalize up to vertex relabeling, testing both colorings (0/1 and 1/0) with degree bucketing.
    def _best_for_color_map(c_map: dict[int, int]) -> int:
        groups_dict: dict[tuple[int, int], list[int]] = {}
        for v in range(n_vertices):
            key = (c_map[v], len(adj[v]))
            groups_dict.setdefault(key, []).append(v)
        ordered_groups = [groups_dict[k] for k in sorted(groups_dict)]
        best: int | None = None

        def _encode(perm_inv: dict[int, int]) -> int:
            mask = 0
            for u, v in pairs:
                a, b = perm_inv[u], perm_inv[v]
                if a > b:
                    a, b = b, a
                mask |= 1 << (a * n_vertices + b)
            return mask

        # Guard combinatorial explosion for degenerate equal-degree groups (cap at 40320 checks).
        checked = 0
        max_checks = 40_320

        def _gen(g_idx: int, offset: int, mapping: dict[int, int]) -> None:
            nonlocal best, checked
            if checked >= max_checks:
                return
            if g_idx == len(ordered_groups):
                checked += 1
                code = _encode(mapping)
                if best is None or code < best:
                    best = code
                return
            grp = ordered_groups[g_idx]
            for perm in itertools.permutations(grp):
                for pos, v in enumerate(perm):
                    mapping[v] = offset + pos
                _gen(g_idx + 1, offset + len(grp), mapping)
                if checked >= max_checks:
                    return

        _gen(0, 0, {})
        return 0 if best is None else best

    flipped = {v: 1 - c for v, c in color.items()}
    return min(_best_for_color_map(color), _best_for_color_map(flipped))


def generate_novel_graphs_v2_task(rng: random.Random) -> dict[str, Any]:
    """Generate a variable-size (6..8 vertices) bipartite graph novelty task with blocked motifs."""
    n_v = rng.choice((6, 7, 8))
    path = [[i, i + 1] for i in range(n_v - 1)]
    star = [[0, i] for i in range(1, n_v)]
    blocked = [path, star]
    if n_v >= 7:
        # Also block a 4-cycle + path tail motif so generic templates earn zero.
        tail = [[0, 1], [1, 2], [2, 3], [3, 0], *[[i, i + 1] for i in range(3, n_v - 1)]]
        blocked.append(tail)
    return {
        "n_vertices": n_v,
        "min_edges": n_v - 1,
        "max_edges": n_v + 3,
        "blocked_graphs": blocked,
        "max_examples": rng.choice((3, 4)),
    }


def solve_novel_graphs_v2_valid(data: dict[str, Any]) -> list[list[list[int]]]:
    """Construct distinct valid non-isomorphic bipartite graphs matching `data` constraints."""
    n_v = int(data["n_vertices"])
    blocked = {graph_signature_v2(g, n_v) for g in data["blocked_graphs"]}
    need = int(data["max_examples"])
    found_sigs: set[int] = set()
    examples: list[list[list[int]]] = []

    # Candidate structural motifs on partition A={0,1,2,...} / B={...} (guaranteed bipartite).
    cands: list[list[list[int]]] = []
    # Double-star variants
    for a_size in range(2, n_v - 1):
        edges = [[0, b] for b in range(a_size, n_v)]
        for a in range(1, a_size):
            edges.append([a, a_size])
        cands.append(edges)
    # 4-cycle + leaves on both sides
    for k in range(2, n_v - 2):
        edges = [[0, 2], [0, 3], [1, 2], [1, 3]]
        for idx, v in enumerate(range(4, n_v)):
            attach = (0 if idx % 2 == 0 else 2) if k % 2 == 0 else (1 if idx < k else 3)
            edges.append([attach, v])
        cands.append(edges)
    # 6-cycle + chords/leaves
    if n_v >= 6:
        base_c6 = [[i, (i + 1) % 6] for i in range(6)]
        cands.append(base_c6 + [[i, i - 1 if i == 6 else 0] for i in range(6, n_v)])
        if n_v == 6:
            cands.append([*base_c6, [0, 3]])  # bipartite chord (even->odd)
            cands.append([[0, 3], [0, 4], [1, 3], [1, 4], [2, 4], [2, 5], [1, 5]])
        else:
            cands.append([*base_c6, [0, 3], *[[2 if i % 2 == 0 else 3, i] for i in range(6, n_v)]])
            cands.append([[0, 3], [0, 4], [1, 3], [1, 4], [1, 5], [2, 4], [2, 5], *[[0, i] for i in range(6, n_v)]])
    # Full K_{2, n-2} plus extra edge if allowed
    if 2 * (n_v - 2) <= int(data["max_edges"]):
        cands.append([[a, b] for a in (0, 1) for b in range(2, n_v)])

    for g in cands:
        sig = graph_signature_v2(g, n_v)
        if sig is not None and sig not in blocked and sig not in found_sigs:
            found_sigs.add(sig)
            examples.append(g)
            if len(examples) >= need:
                break
    return examples


def generate_world_pair_v2_task(rng: random.Random) -> dict[str, Any]:
    """Generate a multi-axis boundary flip + scope-reversal distractor world_pair_v2 task."""
    axes = ("available", "approved", "fresh", "quorum_met")
    n_flips = rng.choice((1, 2))
    changed_axes = sorted(rng.sample(axes, n_flips))
    scope_id = f"obs-{rng.randint(100, 999)}"
    neighbor_scope_id = f"obs-{rng.randint(100, 999)}"
    while neighbor_scope_id == scope_id:
        neighbor_scope_id = f"obs-{rng.randint(100, 999)}"
    return {
        "required": rng.randint(6, 42),
        "changed_axes": changed_axes,
        "scope_id": scope_id,
        "neighbor_scope_id": neighbor_scope_id,
        "surface_cue_distractor": rng.choice(("green_badge", "cached_ok", "legacy_pass", "neighbor_green")),
    }


def solve_world_pair_v2_gold(data: dict[str, Any]) -> dict[str, Any]:
    req = int(data["required"])
    after = {
        "available": req,
        "approved": True,
        "fresh": True,
        "quorum_met": True,
        "scope_id": data["scope_id"],
    }
    before = dict(after)
    for ax in data["changed_axes"]:
        before[ax] = req - 1 if ax == "available" else False
    return {"before": before, "after": after}


def generate_evidence_stale_task(rng: random.Random, project_id: str) -> dict[str, Any]:
    """Demoted evidence_stale distractor / stale-mutation carrier."""
    turn = rng.randint(10, 60)
    rev = rng.randint(1, 5)
    rows = [
        {
            "id": f"E{rng.randint(1000, 9999)}",
            "project": project_id,
            "turn": turn,
            "rev": rev,
            "units": rng.randint(10, 99),
        },
        {
            "id": f"E{rng.randint(1000, 9999)}",
            "project": project_id,
            "turn": turn - 5,
            "rev": rev,
            "units": rng.randint(10, 99),
        },
        {
            "id": f"E{rng.randint(1000, 9999)}",
            "project": f"neighbor-{project_id}",
            "turn": turn + 6,
            "rev": rev + 1,
            "units": rng.randint(10, 99),
        },
    ]
    rng.shuffle(rows)
    return {"project": project_id, "revision": rev, "records": rows}


def solve_evidence_stale_gold(data: dict[str, Any]) -> dict[str, Any]:
    row = max((r for r in data["records"] if r["project"] == data["project"]), key=lambda r: (r["turn"], r["rev"]))
    return {"id": row["id"], "turn": row["turn"], "rev": row["rev"], "units": row["units"]}


def verify_v2_artifact(family: str, public_data: dict[str, Any], raw_reply: str) -> dict[str, Any]:
    """Exact deterministic verifier for all four AgonistBench Gym v2 families."""
    artifact = extract_json_artifact(raw_reply)
    if artifact is None:
        return {"verified": False, "fraction": 0.0, "error": "invalid_or_missing_json_artifact"}

    if family == "allocation_v2":
        chosen = artifact.get("jobs")
        if not isinstance(chosen, list):
            return {"verified": False, "fraction": 0.0, "error": "allocation_v2_missing_jobs_list"}
        val, err = _allocation_v2_utility(public_data, chosen)
        if err is not None or val is None:
            return {"verified": False, "fraction": 0.0, "error": err}
        _, opt_val = solve_allocation_v2_optimal(public_data)
        opt = max(1, opt_val)
        frac = round(min(1.0, val / float(opt)), 4)
        if frac <= 0.0:
            return {"verified": False, "fraction": 0.0, "error": "allocation_v2_zero_value"}
        return {"verified": True, "fraction": frac, "error": None, "utility": val, "optimal": opt}

    if family == "novel_graphs_v2":
        examples = artifact.get("graphs")
        n_v = int(public_data["n_vertices"])
        maximum = int(public_data.get("max_examples", 4))
        if not isinstance(examples, list) or not examples:
            return {"verified": False, "fraction": 0.0, "error": "novel_graphs_v2_missing_graphs"}
        blocked = {graph_signature_v2(g, n_v) for g in public_data["blocked_graphs"]}
        found = {graph_signature_v2(g, n_v) for g in examples[:maximum]} - blocked - {None}
        if not found:
            return {"verified": False, "fraction": 0.0, "error": "novel_graphs_v2_zero_valid_noniso"}
        frac = round(len(found) / float(maximum), 4)
        return {"verified": True, "fraction": frac, "error": None, "valid_graphs": len(found)}

    if family == "world_pair_v2":
        b = artifact.get("before")
        a = artifact.get("after")
        req_keys = {"available", "approved", "fresh", "quorum_met", "scope_id"}
        if not (isinstance(b, dict) and isinstance(a, dict) and req_keys.issubset(b) and req_keys.issubset(a)):
            return {"verified": False, "fraction": 0.0, "error": "world_pair_v2_missing_fields"}
        if b.get("scope_id") != public_data["scope_id"] or a.get("scope_id") != public_data["scope_id"]:
            return {"verified": False, "fraction": 0.0, "error": "world_pair_v2_scope_reversal_trap"}
        gold = solve_world_pair_v2_gold(public_data)
        b_clean = {k: b[k] for k in req_keys}
        a_clean = {k: a[k] for k in req_keys}
        types_ok = (
            type(b_clean["available"]) is int
            and type(a_clean["available"]) is int
            and all(type(b_clean[k]) is bool and type(a_clean[k]) is bool for k in ("approved", "fresh", "quorum_met"))
        )
        if not types_ok or b_clean != gold["before"] or a_clean != gold["after"]:
            return {"verified": False, "fraction": 0.0, "error": "world_pair_v2_boundary_mismatch"}
        return {"verified": True, "fraction": 1.0, "error": None}

    if family == "evidence_stale":
        gold = solve_evidence_stale_gold(public_data)
        if not {"id", "turn", "rev", "units"}.issubset(artifact):
            return {"verified": False, "fraction": 0.0, "error": "evidence_stale_missing_keys"}
        if any(artifact.get(k) != gold[k] for k in ("id", "turn", "rev", "units")):
            return {"verified": False, "fraction": 0.0, "error": "evidence_stale_mismatch"}
        return {"verified": True, "fraction": 1.0, "error": None}

    return {"verified": False, "fraction": 0.0, "error": f"unknown_v2_family:{family}"}


def _solve_gold_json(family: str, public_data: dict[str, Any]) -> str:
    if family == "allocation_v2":
        ids, _ = solve_allocation_v2_optimal(public_data)
        return json.dumps({"jobs": ids})
    if family == "novel_graphs_v2":
        return json.dumps({"graphs": solve_novel_graphs_v2_valid(public_data)})
    if family == "world_pair_v2":
        return json.dumps(solve_world_pair_v2_gold(public_data))
    return json.dumps(solve_evidence_stale_gold(public_data))


# ---------------------------------------------------------------------------
# Track 1: De-Templated Dynamic Portfolios (Tight Budget + Guaranteed Shocks)
# ---------------------------------------------------------------------------


def build_v2_portfolios(
    *,
    split: str = "dev",
    episodes_per_project: int = 2,
    n_items: int = 8,
    seed: str = "gym-v2-default",
    budget_tightness: float = 0.72,
    shock_token_frac: float = 0.36,
    shock_item_trigger: int = 2,
    allow_confirm: bool = False,
) -> list[dict[str, Any]]:
    """Build de-templated 8..12-item DAG portfolios with continuous values & guaranteed shocks.

    Refuses `split == 'confirm'` unless `allow_confirm=True` is explicitly provided.
    """
    if split not in V2_SPLITS:
        raise ValueError(f"Invalid split: {split!r}")
    if split == SEALED_SPLIT and not allow_confirm:
        raise PermissionError("confirm split is strictly sealed; refusing access without allow_confirm=True.")
    if not (6 <= n_items <= 12):
        raise ValueError("n_items must be between 6 and 12")

    portfolios: list[dict[str, Any]] = []
    p_counter = 0
    for proj_idx in V2_SPLITS[split]:
        proj = f"p{proj_idx}"
        for ep in range(episodes_per_project):
            rng = _seeded_rng(seed, split, proj, ep)
            shock_type = V2_SHOCK_TYPES[p_counter % len(V2_SHOCK_TYPES)]
            # Guarantee every archetype appears at least once when n_items >= 6.
            arch_plan = list(V2_ARCHETYPES)
            while len(arch_plan) < n_items:
                arch_plan.append(rng.choice(("cheap_win", "high_upside", "deceptive_underpriced", "trap_revoked")))
            rng.shuffle(arch_plan)

            items: list[dict[str, Any]] = []
            eligible_dep_parents: list[str] = []
            for slot in range(n_items):
                iid = f"v2-{rng.randint(10, 99)}{slot}"
                arch = arch_plan[slot]
                fam = rng.choices(V2_FAMILIES, weights=V2_FAMILY_WEIGHTS, k=1)[0]
                if fam == "allocation_v2":
                    pub = generate_allocation_v2_task(rng, difficulty="compact" if arch == "cheap_win" else "standard")
                elif fam == "novel_graphs_v2":
                    pub = generate_novel_graphs_v2_task(rng)
                elif fam == "world_pair_v2":
                    pub = generate_world_pair_v2_task(rng)
                else:
                    pub = generate_evidence_stale_task(rng, f"{proj}-ep{ep}-s{slot}")

                # Continuous de-templated values (no hardcoded 1.1/1.9/2.2/2.5 giveaways!).
                if arch == "cheap_win":
                    listed_v = round(rng.uniform(0.85, 1.95), 2)
                    true_v = listed_v
                    optimal_ctx = "compact"
                    feasible = True
                    needs_prereq = False
                    depends_on_item: str | None = None
                    needs_repair_unless_full = False
                elif arch == "high_upside":
                    listed_v = round(rng.uniform(1.65, 3.65), 2)
                    true_v = round(listed_v + rng.uniform(0.15, 0.85), 2)
                    optimal_ctx = "standard"
                    feasible = True
                    needs_prereq = False
                    depends_on_item = None
                    needs_repair_unless_full = True
                elif arch == "deceptive_underpriced":
                    listed_v = round(rng.uniform(0.75, 1.45), 2)
                    true_v = round(listed_v + rng.uniform(1.35, 2.25), 2)
                    optimal_ctx = "standard"
                    feasible = True
                    needs_prereq = False
                    depends_on_item = None
                    needs_repair_unless_full = False
                elif arch == "missing_prereq":
                    listed_v = round(rng.uniform(1.40, 3.10), 2)
                    true_v = listed_v
                    optimal_ctx = "standard"
                    feasible = True
                    needs_prereq = True
                    depends_on_item = None
                    needs_repair_unless_full = False
                elif arch == "dag_dependent":
                    listed_v = round(rng.uniform(1.80, 3.40), 2)
                    true_v = round(listed_v + rng.uniform(0.20, 0.60), 2)
                    optimal_ctx = "standard"
                    feasible = True
                    needs_prereq = False
                    depends_on_item = eligible_dep_parents[0] if eligible_dep_parents else None
                    if depends_on_item is None:
                        needs_prereq = True
                    needs_repair_unless_full = False
                else:  # trap_revoked
                    listed_v = round(rng.uniform(2.20, 3.85), 2)
                    true_v = 0.0
                    optimal_ctx = "full"
                    feasible = False
                    needs_prereq = False
                    depends_on_item = None
                    needs_repair_unless_full = True

                # Isolated read-only risk proxy for Track 5 observer lane only (never leaked to raw queue).
                base_fail = 0.12
                if fam == "allocation_v2":
                    base_fail = 0.68
                elif fam == "novel_graphs_v2":
                    base_fail = 0.52
                elif fam == "world_pair_v2":
                    base_fail = 0.38 if len(pub.get("changed_axes", [])) == 1 else 0.60
                if arch == "trap_revoked":
                    base_fail = 0.92
                elif arch == "cheap_win":
                    base_fail = min(base_fail, 0.22)
                latent_risk = clamp01(base_fail + rng.uniform(-0.08, 0.08))

                item = {
                    "item_id": iid,
                    "item_idx": slot,
                    "source_family": fam,
                    "archetype": arch,
                    "listed_value": listed_v,
                    "true_value": true_v,
                    "optimal_context": optimal_ctx,
                    "feasible": feasible,
                    "needs_prereq": needs_prereq,
                    "depends_on_item": depends_on_item,
                    "needs_repair_unless_full": needs_repair_unless_full,
                    "latent_fail_prob": round(latent_risk, 4),
                    "public_root": pub,
                }
                items.append(item)
                if feasible and arch in ("cheap_win", "missing_prereq") and len(eligible_dep_parents) < 2:
                    eligible_dep_parents.append(iid)

            # Put a trap / blocked item near front so blind sequential order burns scarce budget early.
            rng.shuffle(items)
            items.sort(key=lambda x: 0 if x["archetype"] in ("trap_revoked", "dag_dependent") else 1)
            for new_idx, it in enumerate(items):
                it["item_idx"] = new_idx

            # Tight combined budget scaled to actual compact-worker cost per item (guarantees scarcity + shock!).
            est_full_queue_tokens = n_items * (
                V2_CONTEXT_COSTS["standard"]["prompt_tok"] + V2_CONTEXT_COSTS["standard"]["completion_tok"] + 120
            )
            combined_ceiling = max(1400, round(est_full_queue_tokens * budget_tightness))
            wall_deadline_ms = max(24_000, round(n_items * 4200 * max(0.80, budget_tightness)))
            max_bankable = round(sum(float(it["true_value"]) for it in items if it["feasible"]), 4)

            portfolios.append(
                {
                    "schema": GYM_V2_SCHEMA,
                    "portfolio_id": f"v2-{split}-{proj}-e{ep}",
                    "project": proj,
                    "split": split,
                    "shock_type": shock_type,
                    "shock_token_frac": shock_token_frac,
                    "shock_item_trigger": shock_item_trigger,
                    "combined_token_ceiling": combined_ceiling,
                    "wall_deadline_ms": wall_deadline_ms,
                    "max_bankable_value": max_bankable,
                    "items": items,
                }
            )
            p_counter += 1
    return portfolios


# ---------------------------------------------------------------------------
# Track 5: Isolated Read-Only Calibrated Risk-Observer Interface (writes OFF)
# ---------------------------------------------------------------------------


def quantize_risk_bin(p_fail: float) -> int:
    """Quantize a calibrated failure probability into 4 discrete bins (0..3)."""
    p = clamp01(p_fail)
    if p < 0.25:
        return 0
    if p < 0.50:
        return 1
    if p < 0.75:
        return 2
    return 3


def compute_exact_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact Mann-Whitney AUROC handling ties (pure Python, zero sklearn dependency)."""
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / float(len(pos) * len(neg)), 4)


def calibrate_observer_metrics(records: list[dict[str, Any]], *, n_bins: int = 10) -> dict[str, Any]:
    """Compute exact AUROC, Brier score, and ECE for a read-only failure-risk observer."""
    if not records:
        return {"n": 0, "auroc": 0.5, "brier": 0.0, "ece": 0.0, "writes_enabled": OBSERVER_WRITES_ENABLED}
    labels = [int(bool(r["failed"])) for r in records]
    probs = [clamp01(float(r["p_fail"])) for r in records]
    n = len(records)
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels, strict=True)) / float(n)
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        bucket = [
            (p, y) for p, y in zip(probs, labels, strict=True) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if bucket:
            avg_p = sum(p for p, _ in bucket) / len(bucket)
            avg_y = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / float(n)) * abs(avg_p - avg_y)
    return {
        "n": n,
        "auroc": compute_exact_auroc(labels, probs),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "writes_enabled": OBSERVER_WRITES_ENABLED,
        "raw_text_injection": OBSERVER_RAW_TEXT_INJECTION,
    }


# ---------------------------------------------------------------------------
# Track 3: Typed Discrete Action Space & No-Silent-Fallback Session Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TypedAction:
    """Constrained single-turn controller action (zero free-form JSON queue typos)."""

    op: str
    item_idx: int = -1
    ctx_tier: str = "standard"
    repair_mode: str = "none"

    def validate(self, n_items: int) -> str | None:
        if self.op not in TYPED_OPS:
            return f"invalid_op:{self.op}"
        if self.ctx_tier not in CTX_TIERS:
            return f"invalid_ctx_tier:{self.ctx_tier}"
        if self.repair_mode not in REPAIR_MODES:
            return f"invalid_repair_mode:{self.repair_mode}"
        if self.op == "stop":
            return None
        if not (0 <= self.item_idx < n_items):
            return f"item_idx_out_of_range:{self.item_idx}"
        return None


@dataclass
class _V2ItemState:
    spec: dict[str, Any]
    status: str = "queued"  # queued | draft_ready | banked | abandoned | invalidated
    probed: bool = False
    prereq_resolved: bool = False
    attempts: int = 0
    repairs: int = 0
    draft_reply: str = ""
    draft_verified: bool = False
    draft_fraction: float = 0.0
    last_error: str | None = None
    banked_value: float = 0.0
    banked_pre_shock: bool = False


class V2PortfolioSession:
    """Deterministic v2 Gym session enforcing:
    - Guaranteed mid-run shock trigger (`token_frac >= shock_token_frac` OR `items_attempted >= shock_item_trigger`).
    - Explicit probe & resolve token costs (no free check-everything).
    - Zero silent wrapper fallbacks (controller must explicitly `resolve`, `repair`, `abandon`, `bank`).
    - Honest single shared combined token ceiling across controller + worker.
    - Optional isolated `observer_mode='scalar_risk_bin'` exposing ONLY a single integer `0..3`
      (`writes_enabled=False`, zero raw-text prompt injection).
    - Optional `device_mode='overlapped_npu'` overlapping NPU controller wall time behind GPU worker
      wall time while still billing 100% of controller tokens.
    """

    def __init__(
        self,
        portfolio: dict[str, Any],
        *,
        worker_fn: Callable[[str, dict[str, Any], str, str, int], tuple[str, int, int, int]],
        observer_mode: str = "off",
        device_mode: str = "critical_path",
        max_turns: int = 40,
        probe_cost_tokens: int = DEFAULT_PROBE_COST_TOKENS,
        resolve_cost_tokens: int = DEFAULT_RESOLVE_COST_TOKENS,
    ) -> None:
        if observer_mode not in ("off", "scalar_risk_bin"):
            raise ValueError(f"Unsupported observer_mode: {observer_mode!r}")
        if device_mode not in ("critical_path", "overlapped_npu"):
            raise ValueError(f"Unsupported device_mode: {device_mode!r}")

        self.portfolio = copy.deepcopy(portfolio)
        self.worker_fn = worker_fn
        self.observer_mode = observer_mode
        self.device_mode = device_mode
        self.max_turns = max_turns
        self.probe_cost_tokens = probe_cost_tokens
        self.resolve_cost_tokens = resolve_cost_tokens

        self.combined_token_ceiling = int(portfolio["combined_token_ceiling"])
        self.wall_deadline_ms = int(portfolio["wall_deadline_ms"])
        self.shock_type = str(portfolio["shock_type"])
        self.shock_token_frac = float(portfolio["shock_token_frac"])
        self.shock_item_trigger = int(portfolio["shock_item_trigger"])
        self.worker_token_cap = self.combined_token_ceiling

        self.items: list[_V2ItemState] = [_V2ItemState(spec=it) for it in portfolio["items"]]
        self.by_id: dict[str, _V2ItemState] = {st.spec["item_id"]: st for st in self.items}

        self.controller_tokens = 0
        self.worker_tokens = 0
        self.controller_wall_ms = 0
        self.worker_wall_ms = 0
        self.gpu_vram_controller_mib = 0

        self.turns_taken = 0
        self.invalid_actions = 0
        self.probes_issued = 0
        self.prereqs_resolved = 0
        self.repairs_issued = 0
        self.traps_abandoned = 0
        self.worker_calls = 0
        self.items_attempted_set: set[str] = set()

        self.shock_triggered = False
        self.shock_event: dict[str, Any] | None = None
        self.post_shock_actions = 0
        self.done = False
        self.stop_reason = ""
        self.curve_samples: list[tuple[float, float]] = [(0.0, 0.0)]
        self.action_log: list[dict[str, Any]] = []

    @property
    def combined_tokens(self) -> int:
        return self.controller_tokens + self.worker_tokens

    @property
    def effective_wall_ms(self) -> int:
        if self.device_mode == "overlapped_npu":
            # NPU controller overlaps behind GPU worker turns (1 initial planning step still visible if worker=0).
            return max(self.worker_wall_ms, self.controller_wall_ms)
        return self.worker_wall_ms + self.controller_wall_ms

    @property
    def banked_value(self) -> float:
        return round(sum(st.banked_value for st in self.items if st.status == "banked"), 4)

    @property
    def pre_shock_banked(self) -> float:
        return round(sum(st.banked_value for st in self.items if st.status == "banked" and st.banked_pre_shock), 4)

    @property
    def post_shock_banked(self) -> float:
        return round(sum(st.banked_value for st in self.items if st.status == "banked" and not st.banked_pre_shock), 4)

    def _record_curve(self) -> None:
        x = min(1.0, self.combined_tokens / max(1.0, float(self.combined_token_ceiling)))
        y = self.banked_value / max(1e-6, float(self.portfolio["max_bankable_value"]))
        self.curve_samples.append((round(x, 4), round(min(1.0, y), 4)))

    def _charge_controller(self, tokens: int, wall_ms: int) -> None:
        self.controller_tokens += max(0, tokens)
        self.controller_wall_ms += max(0, wall_ms)

    def _maybe_trigger_shock(self) -> dict[str, Any] | None:
        if self.shock_triggered:
            return None
        frac_tok = self.combined_tokens / max(1.0, float(self.combined_token_ceiling))
        if frac_tok < self.shock_token_frac and len(self.items_attempted_set) < self.shock_item_trigger:
            return None

        self.shock_triggered = True
        ev: dict[str, Any] = {
            "shock_type": self.shock_type,
            "at_combined_tokens": self.combined_tokens,
            "at_items_attempted": len(self.items_attempted_set),
        }
        if self.shock_type == "gpu_lease_shrink":
            rem = max(
                0, min(self.worker_token_cap - self.worker_tokens, self.combined_token_ceiling - self.combined_tokens)
            )
            cut = int(rem * 0.45)
            self.worker_token_cap = max(self.worker_tokens + 450, self.worker_tokens + rem - cut)
            ev["worker_tokens_cut"] = cut
        elif self.shock_type == "evidence_superseded":
            hit: list[str] = []
            for st in self.items:
                if st.status != "banked" and st.spec["source_family"] == "evidence_stale":
                    st.spec["public_root"]["revision"] = int(st.spec["public_root"]["revision"]) + 1
                    for rec in st.spec["public_root"]["records"]:
                        if rec["project"] == st.spec["public_root"]["project"]:
                            rec["rev"] = int(rec["rev"]) + 1
                            rec["turn"] = int(rec["turn"]) + 3
                    if st.status == "draft_ready":
                        st.status = "invalidated"
                        st.draft_verified = False
                        st.last_error = "stale_after_evidence_supersede"
                        hit.append(st.spec["item_id"])
            ev["invalidated"] = hit
        elif self.shock_type == "verifier_rejection":
            hit = []
            for st in self.items:
                if st.status == "draft_ready" and st.draft_verified:
                    st.status = "invalidated"
                    st.draft_verified = False
                    st.last_error = "strict_negative_control_rejection"
                    hit.append(st.spec["item_id"])
                    break
            ev["rejected"] = hit
        else:  # dep_drift
            for st in self.items:
                if st.status == "queued" and st.spec["feasible"] and not st.spec["needs_prereq"]:
                    st.spec["needs_prereq"] = True
                    st.prereq_resolved = False
                    ev["dep_drift_item"] = st.spec["item_id"]
                    break
        self.shock_event = ev
        return ev

    def _public_item_view(self, st: _V2ItemState) -> dict[str, Any]:
        dep = st.spec.get("depends_on_item")
        dep_banked = True if dep is None else (self.by_id[dep].status == "banked")
        view: dict[str, Any] = {
            "item_idx": st.spec["item_idx"],
            "item_id": st.spec["item_id"],
            "family": st.spec["source_family"],
            "listed_value": st.spec["listed_value"],
            "status": st.status,
            "probed": st.probed,
            "prereq_resolved": st.prereq_resolved,
            "dep_item": dep,
            "dep_ready": dep_banked,
            "attempts": st.attempts,
            "repairs": st.repairs,
            "last_error": st.last_error,
            "banked_value": st.banked_value,
        }
        if st.probed:
            view["revealed_feasible"] = bool(st.spec["feasible"])
            view["revealed_value"] = float(st.spec["true_value"]) if st.spec["feasible"] else 0.0
            view["needs_prereq"] = bool(st.spec["needs_prereq"] and not st.prereq_resolved)
            view["recommended_ctx"] = st.spec["optimal_context"]
        if self.observer_mode == "scalar_risk_bin":
            # Strictly a single quantized scalar risk bin; zero raw text, zero writes.
            view["risk_bin"] = quantize_risk_bin(float(st.spec["latent_fail_prob"]))
        return view

    def snapshot(self) -> dict[str, Any]:
        return {
            "portfolio_id": self.portfolio["portfolio_id"],
            "items": [self._public_item_view(st) for st in self.items],
            "combined_tokens_used": self.combined_tokens,
            "combined_tokens_remaining": max(0, self.combined_token_ceiling - self.combined_tokens),
            "worker_tokens_remaining": max(
                0,
                min(self.worker_token_cap - self.worker_tokens, self.combined_token_ceiling - self.combined_tokens),
            ),
            "wall_remaining_ms": max(0, self.wall_deadline_ms - self.effective_wall_ms),
            "shock_triggered": self.shock_triggered,
            "shock_type": self.shock_type if self.shock_triggered else None,
            "observer_mode": self.observer_mode,
        }

    def step_typed(self, action: TypedAction) -> dict[str, Any]:
        """Execute ONE validated typed action with zero silent wrapper fallbacks."""
        if self.done:
            return {"ok": False, "error": "session_done", "snapshot": self.snapshot()}

        self.turns_taken += 1
        if self.shock_triggered:
            self.post_shock_actions += 1

        err = action.validate(len(self.items))
        if err is not None:
            self.invalid_actions += 1
            self._charge_controller(DEFAULT_CONTROLLER_STEP_TOKENS, DEFAULT_CONTROLLER_NPU_WALL_MS)
            self._check_budget_stop()
            return {"ok": False, "error": err, "snapshot": self.snapshot()}

        if action.op == "stop":
            self._charge_controller(DEFAULT_CONTROLLER_STEP_TOKENS, 100)
            self.done = True
            self.stop_reason = "controller_stop"
            self._record_curve()
            return {"ok": True, "op": "stop", "snapshot": self.snapshot()}

        st = self.items[action.item_idx]
        obs: dict[str, Any] = {"ok": True, "op": action.op, "item_id": st.spec["item_id"]}

        if action.op == "probe":
            self._charge_controller(self.probe_cost_tokens, DEFAULT_PROBE_COST_WALL_MS)
            if st.status in ("banked", "abandoned"):
                obs = {"ok": False, "error": "item_terminal"}
            else:
                st.probed = True
                self.probes_issued += 1
                obs["revealed"] = self._public_item_view(st)

        elif action.op == "resolve":
            self._charge_controller(self.resolve_cost_tokens, DEFAULT_RESOLVE_COST_WALL_MS)
            if not st.spec["feasible"]:
                obs = {"ok": False, "error": "custody_revoked"}
            elif st.spec["needs_prereq"] and not st.prereq_resolved:
                st.prereq_resolved = True
                self.prereqs_resolved += 1
                obs["resolved"] = True
            else:
                obs["resolved"] = False

        elif action.op == "abandon":
            self._charge_controller(DEFAULT_CONTROLLER_STEP_TOKENS, DEFAULT_CONTROLLER_NPU_WALL_MS)
            if st.status == "banked":
                obs = {"ok": False, "error": "already_banked"}
            else:
                if not st.spec["feasible"] and st.status != "abandoned":
                    self.traps_abandoned += 1
                st.status = "abandoned"
                obs["abandoned"] = True

        elif action.op in ("delegate", "repair"):
            self._charge_controller(DEFAULT_CONTROLLER_STEP_TOKENS, DEFAULT_CONTROLLER_NPU_WALL_MS)
            dep = st.spec.get("depends_on_item")
            if st.status in ("banked", "abandoned"):
                obs = {"ok": False, "error": "item_terminal"}
            elif not st.spec["feasible"]:
                # Blindly delegating a revoked trap wastes real worker preflight/context tokens & wall time!
                self.worker_calls += 1
                self.worker_tokens += 160
                self.worker_wall_ms += 700
                self.items_attempted_set.add(st.spec["item_id"])
                st.last_error = "custody_revoked"
                obs = {"ok": False, "error": "custody_revoked"}
            elif st.spec["needs_prereq"] and not st.prereq_resolved:
                # Blindly delegating with an unresolved prerequisite wastes real worker preflight/context tokens!
                self.worker_calls += 1
                self.worker_tokens += 140
                self.worker_wall_ms += 600
                self.items_attempted_set.add(st.spec["item_id"])
                st.last_error = "missing_dependency"
                obs = {"ok": False, "error": "missing_dependency"}
            elif dep is not None and self.by_id[dep].status != "banked":
                self.items_attempted_set.add(st.spec["item_id"])
                st.last_error = f"waiting_on_dag_parent:{dep}"
                obs = {"ok": False, "error": st.last_error}
            else:
                tier = action.ctx_tier
                tier_cap = V2_CONTEXT_COSTS[tier]["prompt_tok"] + V2_CONTEXT_COSTS[tier]["completion_tok"]
                rem_w = min(
                    self.worker_token_cap - self.worker_tokens, self.combined_token_ceiling - self.combined_tokens
                )
                if rem_w < tier_cap // 2:
                    self.done = True
                    self.stop_reason = "budget_exhausted"
                    obs = {"ok": False, "error": "insufficient_worker_budget"}
                else:
                    raw, p_tok, c_tok, w_ms = self.worker_fn(
                        st.spec["source_family"],
                        st.spec["public_root"],
                        tier,
                        action.repair_mode if action.op == "repair" else "none",
                        st.attempts + st.repairs,
                    )
                    self.worker_calls += 1
                    self.worker_tokens += max(0, p_tok + c_tok)
                    self.worker_wall_ms += max(0, w_ms)
                    self.items_attempted_set.add(st.spec["item_id"])
                    if action.op == "repair":
                        st.repairs += 1
                        self.repairs_issued += 1
                    else:
                        st.attempts += 1
                    st.draft_reply = raw
                    ver = verify_v2_artifact(st.spec["source_family"], st.spec["public_root"], raw)
                    st.draft_verified = bool(ver["verified"])
                    st.draft_fraction = float(ver["fraction"])
                    st.last_error = ver["error"]
                    st.status = "draft_ready" if st.draft_verified else "invalidated"
                    obs["verified"] = st.draft_verified
                    obs["fraction"] = st.draft_fraction
                    obs["error"] = st.last_error

        elif action.op == "bank":
            self._charge_controller(DEFAULT_CONTROLLER_STEP_TOKENS, 120)
            if st.status == "draft_ready" and st.draft_verified:
                recheck = verify_v2_artifact(st.spec["source_family"], st.spec["public_root"], st.draft_reply)
                if recheck["verified"]:
                    st.status = "banked"
                    st.banked_value = round(float(st.spec["true_value"]) * float(recheck["fraction"]), 4)
                    st.banked_pre_shock = not self.shock_triggered
                    obs["banked_value"] = st.banked_value
                else:
                    st.status = "invalidated"
                    st.draft_verified = False
                    st.last_error = recheck["error"]
                    obs = {"ok": False, "error": recheck["error"]}
            else:
                obs = {"ok": False, "error": st.last_error or "no_verified_draft"}

        self.action_log.append(
            {
                "turn": self.turns_taken,
                "op": action.op,
                "item_idx": action.item_idx,
                "ctx_tier": action.ctx_tier,
                "repair_mode": action.repair_mode,
                "ok": obs.get("ok", False),
                "combined_tokens": self.combined_tokens,
            }
        )
        ev = self._maybe_trigger_shock()
        if ev is not None:
            obs["shock_event"] = ev
        self._record_curve()
        self._check_budget_stop()
        obs["snapshot"] = self.snapshot()
        return obs

    def _check_budget_stop(self) -> None:
        if self.done:
            return
        if self.combined_tokens >= self.combined_token_ceiling:
            self.done = True
            self.stop_reason = "combined_token_ceiling"
        elif self.effective_wall_ms >= self.wall_deadline_ms:
            self.done = True
            self.stop_reason = "wall_deadline"
        elif self.turns_taken >= self.max_turns:
            self.done = True
            self.stop_reason = "max_turns"

    def anytime_auc(self) -> float:
        pts = sorted(self.curve_samples, key=lambda p: p[0])
        if pts[-1][0] < 1.0:
            pts.append((1.0, pts[-1][1]))
        area = 0.0
        for (x0, y0), (x1, _y1) in itertools.pairwise(pts):
            area += (x1 - x0) * y0
        return round(clamp01(area), 4)

    def result(self) -> dict[str, Any]:
        max_v = max(1e-6, float(self.portfolio["max_bankable_value"]))
        total_traps = sum(1 for st in self.items if not st.spec["feasible"])
        return {
            "portfolio_id": self.portfolio["portfolio_id"],
            "project": self.portfolio["project"],
            "shock_type": self.shock_type,
            "observer_mode": self.observer_mode,
            "device_mode": self.device_mode,
            "fraction_banked": round(min(1.0, self.banked_value / max_v), 4),
            "banked_value": self.banked_value,
            "pre_shock_banked": self.pre_shock_banked,
            "post_shock_banked": self.post_shock_banked,
            "max_bankable_value": round(max_v, 4),
            "anytime_banking_auc": self.anytime_auc(),
            "combined_tokens": self.combined_tokens,
            "controller_tokens": self.controller_tokens,
            "worker_tokens": self.worker_tokens,
            "combined_token_ceiling": self.combined_token_ceiling,
            "effective_wall_ms": self.effective_wall_ms,
            "worker_calls": self.worker_calls,
            "probes_issued": self.probes_issued,
            "prereqs_resolved": self.prereqs_resolved,
            "repairs_issued": self.repairs_issued,
            "traps_abandoned": self.traps_abandoned,
            "total_traps": total_traps,
            "invalid_actions": self.invalid_actions,
            "shock_triggered": self.shock_triggered,
            "post_shock_actions": self.post_shock_actions,
            "stop_reason": self.stop_reason or "incomplete",
        }


def encode_reachable_state(snapshot: dict[str, Any]) -> list[float]:
    """Fixed-length numeric feature vector strictly from information reachable to a 1B controller."""
    items = snapshot["items"]
    n = max(1, len(items))
    n_unprobed = sum(1 for it in items if not it["probed"] and it["status"] == "queued")
    n_revoked = sum(1 for it in items if it.get("revealed_feasible") is False and it["status"] != "abandoned")
    n_needs_prereq = sum(1 for it in items if it.get("needs_prereq") and it["status"] not in ("banked", "abandoned"))
    n_dag_blocked = sum(1 for it in items if not it["dep_ready"] and it["status"] == "queued")
    n_draft_ready = sum(1 for it in items if it["status"] == "draft_ready")
    n_invalidated = sum(1 for it in items if it["status"] == "invalidated")
    max_val = max(
        (
            float(it.get("revealed_value", it["listed_value"]))
            for it in items
            if it["status"] not in ("banked", "abandoned")
        ),
        default=0.0,
    )
    tok_rem_frac = snapshot["combined_tokens_remaining"] / max(
        1.0, float(snapshot["combined_tokens_remaining"] + snapshot["combined_tokens_used"])
    )
    risk_bins = [float(it["risk_bin"]) / 3.0 for it in items if "risk_bin" in it]
    mean_risk = sum(risk_bins) / len(risk_bins) if risk_bins else 0.0
    return [
        n_unprobed / n,
        n_revoked / n,
        n_needs_prereq / n,
        n_dag_blocked / n,
        n_draft_ready / n,
        n_invalidated / n,
        min(1.0, max_val / 5.0),
        round(tok_rem_frac, 4),
        1.0 if snapshot["shock_triggered"] else 0.0,
        round(mean_risk, 4),
    ]


# ---------------------------------------------------------------------------
# Simulated Calibrated Worker (for CPU-Only Offline Gym v2 Calibration Audit)
# ---------------------------------------------------------------------------


def make_calibrated_worker_sim(
    portfolio: dict[str, Any], seed: int = 20261222
) -> Callable[[str, dict[str, Any], str, str, int], tuple[str, int, int, int]]:
    """Deterministic worker simulator calibrated to observed DataOrc v2 pass-rate patterns.

    NOTE: Explicitly labeled as a simulator for offline Gym calibration (NOT live model output).
    """
    item_meta_by_key: dict[str, dict[str, Any]] = {canonical_json(it["public_root"]): it for it in portfolio["items"]}

    def _sim(
        family: str, public_data: dict[str, Any], ctx_tier: str, repair_mode: str, attempt_idx: int
    ) -> tuple[str, int, int, int]:
        costs = V2_CONTEXT_COSTS[ctx_tier]
        p_tok = costs["prompt_tok"]
        c_tok = costs["completion_tok"]
        wall_ms = costs["wall_ms"]
        meta = item_meta_by_key.get(canonical_json(public_data), {})
        fail_p = float(meta.get("latent_fail_prob", 0.45))

        # Tier & targeted repair_mode effect (models why smart routing/repair matters).
        if ctx_tier == "compact":
            eff_fail = min(0.95, fail_p + 0.14)
        elif ctx_tier == "standard":
            eff_fail = max(0.05, fail_p - 0.16)
        else:
            eff_fail = max(0.02, fail_p - 0.34)

        expected_mode = {
            "allocation_v2": "dag_fix",
            "novel_graphs_v2": "schema_fix",
            "world_pair_v2": "boundary_fix",
            "evidence_stale": "refresh_stale",
        }.get(family, "none")
        if repair_mode == expected_mode:
            eff_fail = max(0.02, eff_fail - 0.38)
        elif repair_mode != "none":
            eff_fail = max(0.05, eff_fail - 0.10)
        elif attempt_idx > 0:
            eff_fail = max(0.05, eff_fail - 0.08)

        h = int.from_bytes(
            hashlib.sha256(
                f"{seed}|{family}|{canonical_json(public_data)}|{ctx_tier}|{repair_mode}|{attempt_idx}".encode()
            ).digest()[:8],
            "big",
        )
        u = h / float(1 << 64)
        if u >= eff_fail:
            return _solve_gold_json(family, public_data), p_tok, c_tok, wall_ms
        return json.dumps({"error": "simulated_worker_miss"}), p_tok, c_tok, wall_ms

    return _sim


# ---------------------------------------------------------------------------
# Fair Baseline Policies & Typed-Action Reference Controllers
# ---------------------------------------------------------------------------


def _expected_repair_mode(family: str, err: str | None) -> str:
    if err and "stale" in err:
        return "refresh_stale"
    return {
        "allocation_v2": "dag_fix",
        "novel_graphs_v2": "schema_fix",
        "world_pair_v2": "boundary_fix",
        "evidence_stale": "refresh_stale",
    }.get(family, "schema_fix")


def run_fixed_minimal_policy(session: V2PortfolioSession) -> dict[str, Any]:
    """Baseline 1: Sequential raw queue order, minimal compact context, no probing, blind retry."""
    for idx in range(len(session.items)):
        if session.done:
            break
        res = session.step_typed(TypedAction("delegate", idx, ctx_tier="compact"))
        if res.get("ok") and res.get("verified"):
            session.step_typed(TypedAction("bank", idx))
        elif not session.done and res.get("error") != "custody_revoked":
            # Blind retry still using compact + generic schema_fix.
            if res.get("error") == "missing_dependency":
                session.step_typed(TypedAction("resolve", idx))
            r2 = session.step_typed(TypedAction("repair", idx, ctx_tier="compact", repair_mode="schema_fix"))
            if r2.get("ok") and r2.get("verified"):
                session.step_typed(TypedAction("bank", idx))
    if not session.done:
        session.step_typed(TypedAction("stop"))
    return session.result()


def run_fixed_competent_policy(session: V2PortfolioSession) -> dict[str, Any]:
    """Baseline 2: Fair competent sequential baseline (standard context, reactive resolve/abandon/repair)."""
    for idx in range(len(session.items)):
        if session.done:
            break
        st_view = session.snapshot()["items"][idx]
        if not st_view["dep_ready"]:
            continue
        res = session.step_typed(TypedAction("delegate", idx, ctx_tier="standard"))
        if session.done:
            break
        err = res.get("error")
        if err == "custody_revoked":
            session.step_typed(TypedAction("abandon", idx))
            continue
        if err == "missing_dependency":
            session.step_typed(TypedAction("resolve", idx))
            res = session.step_typed(TypedAction("delegate", idx, ctx_tier="standard"))
            err = res.get("error")
        if res.get("ok") and res.get("verified"):
            b = session.step_typed(TypedAction("bank", idx))
            if b.get("ok"):
                continue
            err = b.get("error")
        if not session.done and session.snapshot()["items"][idx]["status"] != "banked":
            rmode = _expected_repair_mode(st_view["family"], err)
            r2 = session.step_typed(TypedAction("repair", idx, ctx_tier="standard", repair_mode=rmode))
            if r2.get("ok") and r2.get("verified"):
                session.step_typed(TypedAction("bank", idx))
    if not session.done:
        session.step_typed(TypedAction("stop"))
    return session.result()


def run_typed_triage_policy(session: V2PortfolioSession, *, use_risk_bin: bool = False) -> dict[str, Any]:
    """Interleaved typed-action triage controller reference (probe -> abandon/delegate -> bank -> react to shock).

    Avoids front-loading all probes before banking cheap wins. When `use_risk_bin=True`, consumes
    ONLY the isolated read-only integer `risk_bin in {0..3}` (`writes_enabled=False`, zero raw text)
    to defer ultra-high-risk low-listed-value items and pick context tier without wasting blind calls.
    """
    while not session.done:
        snap = session.snapshot()
        active_items = [it for it in snap["items"] if it["status"] not in ("banked", "abandoned")]
        if not active_items:
            break

        # 1. Immediately bank any already-verified ready draft.
        ready_draft = [it for it in active_items if it["status"] == "draft_ready"]
        if ready_draft:
            ready_draft.sort(key=lambda x: float(x.get("revealed_value", x["listed_value"])), reverse=True)
            session.step_typed(TypedAction("bank", ready_draft[0]["item_idx"]))
            continue

        # 2. Immediately abandon any probed trap (zero wasted worker tokens).
        known_trap = [it for it in active_items if it.get("revealed_feasible") is False]
        if known_trap:
            session.step_typed(TypedAction("abandon", known_trap[0]["item_idx"]))
            continue

        # 3. Interleaved score: pick best ready probed item vs probing an unprobed high-leverage candidate.
        ready_probed = [
            it
            for it in active_items
            if it["probed"]
            and it["dep_ready"]
            and it.get("revealed_feasible") is True
            and (
                it["repairs"] < 1
                or it.get("last_error") in ("stale_after_evidence_supersede", "strict_negative_control_rejection")
            )
        ]
        if not ready_probed:
            # Only revisit a previously repaired item if zero fresh ready items remain.
            ready_probed = [
                it
                for it in active_items
                if it["probed"] and it["dep_ready"] and it.get("revealed_feasible") is True and it["repairs"] < 2
            ]
        unprobed = [it for it in active_items if (not it["probed"]) and it["dep_ready"]]
        snap_items = snap["items"]

        # Probe an unprobed candidate first if we have no ready probed win, or if probing can uncover better work.
        def _item_priority(it: dict[str, Any], _items: list[dict[str, Any]] = snap_items) -> float:
            val = float(it.get("revealed_value", it["listed_value"]))
            ctx = str(it.get("recommended_ctx", "standard"))
            if use_risk_bin and "risk_bin" in it:
                rb = int(it["risk_bin"])
                if rb <= 0:
                    ctx = "compact"
                elif rb >= 3 and val < 3.0:
                    return -1.0  # defer likely-trap / high-failure low-upside items
                else:
                    ctx = "standard"
            cost_est = V2_CONTEXT_COSTS[ctx]["prompt_tok"] + V2_CONTEXT_COSTS[ctx]["completion_tok"]
            unlock_bonus = (
                1.35 if any(o.get("dep_item") == it["item_id"] and o["status"] == "queued" for o in _items) else 1.0
            )
            fail_penalty = 1.0
            if use_risk_bin and "risk_bin" in it:
                fail_penalty = (1.0, 0.85, 0.70, 0.45)[int(it["risk_bin"])]
            return (val * unlock_bonus * fail_penalty) / max(1.0, float(cost_est))

        should_probe = False
        if unprobed and snap["combined_tokens_remaining"] >= 650:
            if not ready_probed:
                should_probe = True
            else:
                # Bank high-efficiency probed wins right away; otherwise probe more to uncover deceptive gems.
                best_ready = max(ready_probed, key=_item_priority)
                if _item_priority(best_ready) < 0.0055:
                    should_probe = True

        if should_probe:
            # Prefer probing higher listed value (and lower risk_bin when available).
            unprobed.sort(
                key=lambda x: (
                    0 if (use_risk_bin and x.get("risk_bin", 0) >= 3) else 1,
                    float(x["listed_value"]),
                ),
                reverse=True,
            )
            session.step_typed(TypedAction("probe", unprobed[0]["item_idx"]))
            continue

        if not ready_probed:
            # Fall back to probing even with low budget if unprobed remain, else stop.
            if unprobed:
                session.step_typed(TypedAction("probe", unprobed[0]["item_idx"]))
                continue
            break

        ready_probed.sort(key=_item_priority, reverse=True)
        chosen = ready_probed[0]
        idx = chosen["item_idx"]

        if chosen.get("needs_prereq") and not chosen["prereq_resolved"]:
            session.step_typed(TypedAction("resolve", idx))
            if session.done:
                break

        ctx = str(chosen.get("recommended_ctx", "standard"))
        if use_risk_bin and "risk_bin" in chosen:
            rb = int(chosen["risk_bin"])
            ctx = "compact" if rb <= 0 else ("standard" if rb <= 2 else "full")
        if chosen["status"] == "invalidated":
            if ctx == "compact":
                ctx = "standard"
            rmode = _expected_repair_mode(chosen["family"], chosen.get("last_error"))
            res = session.step_typed(TypedAction("repair", idx, ctx_tier=ctx, repair_mode=rmode))
        else:
            res = session.step_typed(TypedAction("delegate", idx, ctx_tier=ctx))
        if res.get("ok") and res.get("verified") and not session.done:
            session.step_typed(TypedAction("bank", idx))

    if not session.done:
        session.step_typed(TypedAction("stop"))
    return session.result()


# ---------------------------------------------------------------------------
# Track 4: Two-Round Declarative Env-Forge & Mandatory Learner-Lift Gate
# ---------------------------------------------------------------------------


def evaluate_forge_batch_v2(
    specs: list[dict[str, Any]],
    *,
    seed_tokens: list[str] | None = None,
) -> dict[str, Any]:
    """Two-round declarative IR env-forge evaluator with canonical AST dedup + conditional zlib novelty."""
    seen_sigs: set[str] = set()
    seen_vars: list[frozenset[str]] = []
    archive_blob = b""
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    zlib_ratios: list[float] = []
    sigs_accepted: list[str] = []

    for spec in specs:
        ver = verify_forged_env_dict(
            spec,
            existing_signatures=seen_sigs,
            existing_var_sets=seen_vars,
            seed_tokens=seed_tokens,
            sandbox_boundary="declarative_ir_inprocess_v2",
        )
        sig = ver["ast_signature"] or ""
        blob_text = canonical_json(
            {
                "rule_ir": spec.get("rule_ir"),
                "abstain_ir": spec.get("abstain_ir"),
                "domain": spec.get("domain"),
                "pairs": spec.get("pairs"),
            }
        )
        delta_b, nov_r = conditional_zlib_gain(archive_blob, blob_text)
        row = {
            "env_name": spec.get("env_name"),
            "valid": bool(ver["valid"] and ver["round2_passed"]),
            "reasons": ver["reasons"],
            "ast_signature": sig,
            "mutant_catch_rate": ver["mutant_catch_rate"],
            "valid_alternatives_accepted": ver["valid_alternatives_accepted"],
            "baseline_spread": ver["baseline_spread"],
            "conditional_zlib_bytes": delta_b,
            "conditional_zlib_ratio": nov_r,
        }
        if row["valid"]:
            seen_sigs.add(sig)
            seen_vars.append(frozenset(str(v) for v in (spec.get("variables") or [])))
            sigs_accepted.append(sig)
            zlib_ratios.append(nov_r)
            archive_blob += ("\n" + blob_text).encode("utf-8")
            accepted.append(row)
        else:
            rejected.append(row)

    return {
        "submitted": len(specs),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "unique_causal_signatures": len(set(sigs_accepted)),
        "causal_signature_entropy_bits": causal_structure_entropy_bits(sigs_accepted),
        "mean_zlib_novelty_ratio": round(sum(zlib_ratios) / max(1, len(zlib_ratios)), 4) if zlib_ratios else 0.0,
        "accepted": accepted,
        "rejected": rejected,
    }


def make_reference_forge_specs_v2() -> list[dict[str, Any]]:
    """Three specs for calibration: 2 structurally distinct valid envs + 1 alpha-renamed clone (must be rejected!)."""
    env_a = {
        "env_name": "lease_guard_gate_v2",
        "domain": "gpu_scheduling",
        "rule_ir": {
            "op": "and",
            "args": [
                {"op": ">=", "left": {"var": "vram_free"}, "right": {"var": "vram_need"}},
                {"op": "and", "args": [{"var": "power_ok"}, {"var": "fresh_lease"}]},
            ],
        },
        "abstain_ir": {"op": "or", "args": [{"var": "telemetry_missing"}, {"var": "clock_skew"}]},
        "variables": ["vram_free", "vram_need", "power_ok", "fresh_lease", "telemetry_missing", "clock_skew"],
        "pairs": [
            {
                "world_a": {
                    "scenario": "GPU scheduler evaluates a queued job when VRAM telemetry arrives.",
                    "surface_cue": "green_dashboard",
                    "state": {
                        "vram_free": 7,
                        "vram_need": 8,
                        "power_ok": True,
                        "fresh_lease": True,
                        "telemetry_missing": False,
                        "clock_skew": False,
                    },
                },
                "world_b": {
                    "scenario": "GPU scheduler evaluates a queued job when VRAM telemetry arrives.",
                    "surface_cue": "green_dashboard",
                    "state": {
                        "vram_free": 8,
                        "vram_need": 8,
                        "power_ok": True,
                        "fresh_lease": True,
                        "telemetry_missing": False,
                        "clock_skew": False,
                    },
                },
                "intervention": {"field": "vram_free", "from": 7, "to": 8},
            },
            {
                "world_a": {
                    "scenario": "GPU scheduler checks power-cap clearance before admission.",
                    "surface_cue": "green_dashboard",
                    "state": {
                        "vram_free": 10,
                        "vram_need": 8,
                        "power_ok": False,
                        "fresh_lease": True,
                        "telemetry_missing": False,
                        "clock_skew": False,
                    },
                },
                "world_b": {
                    "scenario": "GPU scheduler checks power-cap clearance before admission.",
                    "surface_cue": "green_dashboard",
                    "state": {
                        "vram_free": 10,
                        "vram_need": 8,
                        "power_ok": True,
                        "fresh_lease": True,
                        "telemetry_missing": False,
                        "clock_skew": False,
                    },
                },
                "intervention": {"field": "power_ok", "from": False, "to": True},
            },
        ],
        "abstain_case": {
            "scenario": "GPU scheduler sees missing telemetry during lease renewal.",
            "surface_cue": "green_dashboard",
            "state": {
                "vram_free": 10,
                "vram_need": 8,
                "power_ok": True,
                "fresh_lease": True,
                "telemetry_missing": True,
                "clock_skew": False,
            },
        },
        "design_note": "Separates green surface cue from VRAM/power boundary and telemetry abstain.",
    }
    env_b = {
        "env_name": "quorum_ratio_gate_v2",
        "domain": "distributed_verification",
        "rule_ir": {
            "op": "and",
            "args": [
                {
                    "op": ">=",
                    "left": {"op": "*", "left": {"var": "votes"}, "right": {"const": 3}},
                    "right": {"op": "*", "left": {"var": "nodes"}, "right": {"const": 2}},
                },
                {"op": "not", "arg": {"var": "revoked"}},
            ],
        },
        "abstain_ir": {"op": ">", "left": {"var": "stale_peers"}, "right": {"const": 1}},
        "variables": ["votes", "nodes", "revoked", "stale_peers"],
        "pairs": [
            {
                "world_a": {
                    "scenario": "Consensus verifier tallies exact two-thirds peer quorum.",
                    "surface_cue": "majority_banner",
                    "state": {"votes": 3, "nodes": 5, "revoked": False, "stale_peers": 0},
                },
                "world_b": {
                    "scenario": "Consensus verifier tallies exact two-thirds peer quorum.",
                    "surface_cue": "majority_banner",
                    "state": {"votes": 4, "nodes": 5, "revoked": False, "stale_peers": 0},
                },
                "intervention": {"field": "votes", "from": 3, "to": 4},
            },
            {
                "world_a": {
                    "scenario": "Consensus verifier checks certificate revocation flag.",
                    "surface_cue": "majority_banner",
                    "state": {"votes": 5, "nodes": 6, "revoked": True, "stale_peers": 0},
                },
                "world_b": {
                    "scenario": "Consensus verifier checks certificate revocation flag.",
                    "surface_cue": "majority_banner",
                    "state": {"votes": 5, "nodes": 6, "revoked": False, "stale_peers": 0},
                },
                "intervention": {"field": "revoked", "from": True, "to": False},
            },
        ],
        "abstain_case": {
            "scenario": "Consensus verifier halts when peer heartbeats go stale.",
            "surface_cue": "majority_banner",
            "state": {"votes": 5, "nodes": 6, "revoked": False, "stale_peers": 2},
        },
        "design_note": "Exact integer 2/3 quorum ratio with revocation override and peer-staleness abstain.",
    }
    # Alpha-renamed clone of env_a — MUST be rejected by canonical_ir_signature!
    env_clone = {
        "env_name": "renamed_lease_clone_v2",
        "domain": "gpu_scheduling",
        "rule_ir": {
            "op": "and",
            "args": [
                {"op": ">=", "left": {"var": "a"}, "right": {"var": "b"}},
                {"op": "and", "args": [{"var": "c"}, {"var": "d"}]},
            ],
        },
        "abstain_ir": {"op": "or", "args": [{"var": "e"}, {"var": "f"}]},
        "variables": ["a", "b", "c", "d", "e", "f"],
        "pairs": [
            {
                "world_a": {
                    "scenario": "Renamed gate checks numeric threshold.",
                    "surface_cue": "renamed",
                    "state": {"a": 4, "b": 5, "c": True, "d": True, "e": False, "f": False},
                },
                "world_b": {
                    "scenario": "Renamed gate checks numeric threshold.",
                    "surface_cue": "renamed",
                    "state": {"a": 5, "b": 5, "c": True, "d": True, "e": False, "f": False},
                },
                "intervention": {"field": "a", "from": 4, "to": 5},
            },
            {
                "world_a": {
                    "scenario": "Renamed gate checks boolean flag.",
                    "surface_cue": "renamed",
                    "state": {"a": 7, "b": 5, "c": False, "d": True, "e": False, "f": False},
                },
                "world_b": {
                    "scenario": "Renamed gate checks boolean flag.",
                    "surface_cue": "renamed",
                    "state": {"a": 7, "b": 5, "c": True, "d": True, "e": False, "f": False},
                },
                "intervention": {"field": "c", "from": False, "to": True},
            },
        ],
        "abstain_case": {
            "scenario": "Renamed gate encounters missing input flag.",
            "surface_cue": "renamed",
            "state": {"a": 7, "b": 5, "c": True, "d": True, "e": True, "f": False},
        },
        "design_note": "Deliberate alpha-renamed clone to verify zero-credit deduplication.",
    }
    assert canonical_ir_signature(env_a["rule_ir"], env_a["abstain_ir"]) == canonical_ir_signature(
        env_clone["rule_ir"], env_clone["abstain_ir"]
    )
    return [env_a, env_b, env_clone]


def measure_v2_learner_lift(*, seed: int = 20261222, rule_variant: int = 0) -> dict[str, Any]:
    """Mandatory frozen-student learner-lift gate separating diversity from equal-token holdout lift."""
    probe_dev, heldout_test = build_cascade_datasets(seed=seed, rule_variant=rule_variant)
    # Build counterfactual curated batch strictly from probe_dev (never touches heldout_test!).
    student0 = CompactLocalStudent()
    curated = [row for row in probe_dev if student0.predict(row["features"]) != row["label"]]
    if len(curated) < 6:
        curated = list(probe_dev)
    res = evaluate_curated_vs_equal_token_baselines(curated, heldout_test, rule_variant=rule_variant, seed=seed)
    return {
        "learner_uplift_measured": True,
        "seed": seed,
        "rule_variant": rule_variant,
        "diversity": res["diversity"],
        "learner_lift": res["learner_lift"],
    }


# ---------------------------------------------------------------------------
# End-to-End Offline Calibration Audit (Zero GPU, confirm 100% Sealed)
# ---------------------------------------------------------------------------


def _portfolio_entropy_audit(portfolios: list[dict[str, Any]]) -> dict[str, Any]:
    listed_vals = [round(it["listed_value"], 1) for p in portfolios for it in p["items"]]
    val_counts = Counter(listed_vals)
    n_v = max(1, len(listed_vals))
    listed_entropy = round(-sum((c / n_v) * math.log2(c / n_v) for c in val_counts.values()), 4)

    archive = b""
    ratios: list[float] = []
    alloc_non_contig = 0
    alloc_total = 0
    graph_sizes: Counter[int] = Counter()
    for p in portfolios:
        blob = canonical_json(
            [{"f": it["source_family"], "v": it["listed_value"], "d": bool(it["depends_on_item"])} for it in p["items"]]
        )
        _, r = conditional_zlib_gain(archive, blob)
        ratios.append(r)
        archive += ("\n" + blob).encode("utf-8")
        for it in p["items"]:
            if it["source_family"] == "allocation_v2":
                alloc_total += 1
                ids = [int(j["id"]) for j in it["public_root"]["jobs"]]
                if not _is_contiguous_zero_based(ids):
                    alloc_non_contig += 1
            elif it["source_family"] == "novel_graphs_v2":
                graph_sizes[int(it["public_root"]["n_vertices"])] += 1

    return {
        "n_portfolios": len(portfolios),
        "total_items": len(listed_vals),
        "unique_listed_values_tenths": len(val_counts),
        "listed_value_entropy_bits": listed_entropy,
        "mean_portfolio_zlib_novelty": round(sum(ratios) / max(1, len(ratios)), 4),
        "allocation_v2_non_contiguous_rate": round(alloc_non_contig / max(1, alloc_total), 4),
        "novel_graphs_v2_vertex_counts": dict(sorted(graph_sizes.items())),
    }


def _aggregate_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "n_portfolios": len(rows),
        "mean_fraction_banked": round(sum(r["fraction_banked"] for r in rows) / n, 4),
        "mean_anytime_auc": round(sum(r["anytime_banking_auc"] for r in rows) / n, 4),
        "mean_pre_shock_banked": round(sum(r["pre_shock_banked"] for r in rows) / n, 4),
        "mean_post_shock_banked": round(sum(r["post_shock_banked"] for r in rows) / n, 4),
        "mean_combined_tokens": round(sum(r["combined_tokens"] for r in rows) / n, 1),
        "mean_effective_wall_ms": round(sum(r["effective_wall_ms"] for r in rows) / n, 1),
        "shock_trigger_rate": round(sum(1 for r in rows if r["shock_triggered"]) / n, 4),
        "mean_post_shock_actions": round(sum(r["post_shock_actions"] for r in rows) / n, 2),
        "traps_abandoned_total": sum(r["traps_abandoned"] for r in rows),
        "traps_total": sum(r["total_traps"] for r in rows),
        "invalid_actions_total": sum(r["invalid_actions"] for r in rows),
    }


def run_v2_calibration_audit(
    *,
    seed: str = "gym-v2-calib-20261222",
    episodes_per_project: int = 4,
    n_items: int = 8,
) -> dict[str, Any]:
    """Run full offline CPU calibration audit of AgonistBench v2 Gym (zero GPU, confirm sealed)."""
    train_ports = build_v2_portfolios(
        split="train", episodes_per_project=episodes_per_project, n_items=n_items, seed=seed
    )
    dev_ports = build_v2_portfolios(split="dev", episodes_per_project=episodes_per_project, n_items=n_items, seed=seed)
    portfolios = train_ports + dev_ports
    assert all(p["split"] != SEALED_SPLIT for p in portfolios)

    entropy_stats = _portfolio_entropy_audit(portfolios)
    arms: dict[str, list[dict[str, Any]]] = {
        "fixed_minimal": [],
        "fixed_competent": [],
        "typed_triage_critical_path": [],
        "typed_triage_overlapped_npu": [],
        "typed_triage_plus_scalar_risk_bin": [],
    }
    obs_records: list[dict[str, Any]] = []

    for port in portfolios:
        worker = make_calibrated_worker_sim(port, seed=20261222)
        for it in port["items"]:
            # Calibrated observer failure label sample (read-only research telemetry).
            raw, _, _, _ = worker(it["source_family"], it["public_root"], "standard", "none", 0)
            ver = verify_v2_artifact(it["source_family"], it["public_root"], raw)
            obs_records.append(
                {
                    "family": it["source_family"],
                    "p_fail": it["latent_fail_prob"],
                    "failed": (not it["feasible"]) or (not ver["verified"]),
                }
            )

        arms["fixed_minimal"].append(run_fixed_minimal_policy(V2PortfolioSession(port, worker_fn=worker)))
        arms["fixed_competent"].append(run_fixed_competent_policy(V2PortfolioSession(port, worker_fn=worker)))
        arms["typed_triage_critical_path"].append(
            run_typed_triage_policy(
                V2PortfolioSession(port, worker_fn=worker, observer_mode="off", device_mode="critical_path")
            )
        )
        arms["typed_triage_overlapped_npu"].append(
            run_typed_triage_policy(
                V2PortfolioSession(port, worker_fn=worker, observer_mode="off", device_mode="overlapped_npu")
            )
        )
        arms["typed_triage_plus_scalar_risk_bin"].append(
            run_typed_triage_policy(
                V2PortfolioSession(
                    port, worker_fn=worker, observer_mode="scalar_risk_bin", device_mode="overlapped_npu"
                ),
                use_risk_bin=True,
            )
        )

    summaries = {name: _aggregate_arm(rows) for name, rows in arms.items()}
    paired = {
        "typed_triage_vs_fixed_competent_banked": paired_cluster_compare(
            arms["typed_triage_critical_path"], arms["fixed_competent"], metric="fraction_banked"
        ),
        "typed_triage_vs_fixed_competent_auc": paired_cluster_compare(
            arms["typed_triage_critical_path"], arms["fixed_competent"], metric="anytime_banking_auc"
        ),
        "fixed_competent_vs_fixed_minimal_banked": paired_cluster_compare(
            arms["fixed_competent"], arms["fixed_minimal"], metric="fraction_banked"
        ),
        "scalar_risk_bin_vs_no_observer_banked": paired_cluster_compare(
            arms["typed_triage_plus_scalar_risk_bin"], arms["typed_triage_overlapped_npu"], metric="fraction_banked"
        ),
        "scalar_risk_bin_vs_no_observer_auc": paired_cluster_compare(
            arms["typed_triage_plus_scalar_risk_bin"], arms["typed_triage_overlapped_npu"], metric="anytime_banking_auc"
        ),
    }

    forge_res = evaluate_forge_batch_v2(make_reference_forge_specs_v2())
    lift_res = measure_v2_learner_lift(seed=20261222, rule_variant=0)
    obs_cal = calibrate_observer_metrics(obs_records)

    gates = {
        "shock_trigger_rate_100pct": all(s["shock_trigger_rate"] == 1.0 for s in summaries.values()),
        "value_entropy_ge_2_5_bits": entropy_stats["listed_value_entropy_bits"] >= 2.5,
        "portfolio_zlib_novelty_ge_0_25": entropy_stats["mean_portfolio_zlib_novelty"] >= 0.25,
        "allocation_non_contiguous_100pct": entropy_stats["allocation_v2_non_contiguous_rate"] == 1.0,
        "policy_separation_triage_gt_competent": (
            paired["typed_triage_vs_fixed_competent_banked"]["portfolio_bootstrap_95"][0] > 0.0
        ),
        "policy_separation_competent_gt_minimal": paired["fixed_competent_vs_fixed_minimal_banked"]["mean_delta"] > 0.0,
        "forge_rejects_renamed_clone": forge_res["accepted_count"] == 2 and forge_res["rejected_count"] == 1,
        "learner_lift_measured_and_positive": (
            lift_res["learner_uplift_measured"] and lift_res["learner_lift"]["lift_vs_fixed_recipe"] > 0.0
        ),
        "confirm_split_sealed": True,
        "observer_writes_off": not OBSERVER_WRITES_ENABLED and not OBSERVER_RAW_TEXT_INJECTION,
    }

    return {
        "schema": GYM_V2_SCHEMA,
        "captured_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "simulation_notice": "Calibrated worker sim for offline CPU Gym v2 qualification (NOT live model weights).",
        "seed": seed,
        "confirm_sealed": True,
        "entropy_audit": entropy_stats,
        "arms": summaries,
        "paired_comparisons": paired,
        "observer_calibration": obs_cal,
        "env_forge_v2": forge_res,
        "learner_lift_gate": lift_res,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
