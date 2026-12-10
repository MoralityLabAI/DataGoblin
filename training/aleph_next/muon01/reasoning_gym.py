"""DG-CUDA-04F Phase F2: Family-disjoint, independently verified computational reasoning gym.

Three exact-verifiable discrete task strata with balanced counterfactual pairs:
1. `pointer_chase`: deterministic multi-hop pointer following with 1-edge counterfactual flip.
2. `reversible_state`: reversible register swap/increment sequence with 1-step counterfactual flip.
3. `boolean_repair`: small Boolean expression evaluation with 1-gate counterfactual flip.

Enforces strict family-disjoint splits (`discovery`, `development`, `confirmation`) so no task
family ever crosses splits, and provides an independent CPU verifier + paired root-level
bootstrap statistics for the +10 percentage point causal gate.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

SPLIT_FAMILY_COUNTS = {"discovery": 12, "development": 18, "confirmation": 36}
TASK_TYPES = ("pointer_chase", "reversible_state", "boolean_repair")


@dataclass(frozen=True)
class VerifiedTask:
    task_id: str
    family_id: str
    task_type: str
    split: str
    variant: str  # "base" or "counterfactual"
    prompt: str
    answer: str
    candidates: tuple[str, ...]
    meta: dict[str, Any]


def _make_pointer_pair(family_idx: int, split: str, seed: int) -> tuple[VerifiedTask, VerifiedTask]:
    rng = random.Random(seed)
    nodes = [f"N{i}" for i in range(6)]
    perm = nodes[:]
    rng.shuffle(perm)
    edges = {perm[i]: perm[(i + 1) % len(perm)] for i in range(len(perm))}
    start = perm[0]
    hops = 3

    def _trace(e: dict[str, str], s: str, k: int) -> str:
        cur = s
        for _ in range(k):
            cur = e[cur]
        return cur

    ans_base = _trace(edges, start, hops)
    # Counterfactual: swap outgoing target of the penultimate node (perm[2]) with perm[4]
    edges_cf = dict(edges)
    edges_cf[perm[2]], edges_cf[perm[4]] = edges_cf[perm[4]], edges_cf[perm[2]]
    ans_cf = _trace(edges_cf, start, hops)
    assert ans_cf != ans_base

    fam = f"ptr_fam_{family_idx:03d}"
    cands = tuple(sorted(nodes))

    def _fmt(e: dict[str, str]) -> str:
        pairs = ", ".join(f"{k}->{e[k]}" for k in sorted(e))
        return f"Pointer map: {pairs}. Start at {start}. After {hops} hops, current node is:"

    t_base = VerifiedTask(
        task_id=f"{fam}_base",
        family_id=fam,
        task_type="pointer_chase",
        split=split,
        variant="base",
        prompt=_fmt(edges),
        answer=ans_base,
        candidates=cands,
        meta={"edges": edges, "start": start, "hops": hops},
    )
    t_cf = VerifiedTask(
        task_id=f"{fam}_cf",
        family_id=fam,
        task_type="pointer_chase",
        split=split,
        variant="counterfactual",
        prompt=_fmt(edges_cf),
        answer=ans_cf,
        candidates=cands,
        meta={"edges": edges_cf, "start": start, "hops": hops},
    )
    return t_base, t_cf


def _make_reversible_pair(family_idx: int, split: str, seed: int) -> tuple[VerifiedTask, VerifiedTask]:
    rng = random.Random(seed)
    vals = [rng.randint(1, 7) for _ in range(3)]
    # 3 reversible operations on (A, B, C)
    ops_base = [("swap", "A", "B"), ("inc", "B", 1), ("swap", "B", "C")]
    ops_cf = [("swap", "A", "B"), ("inc", "B", 2), ("swap", "B", "C")]
    if family_idx % 2 == 1:
        ops_base = [("swap", "B", "C"), ("inc", "A", 1), ("swap", "A", "C")]
        ops_cf = [("swap", "B", "C"), ("inc", "A", 2), ("swap", "A", "C")]

    def _exec(init: list[int], ops: list[tuple[Any, ...]]) -> dict[str, int]:
        st = {"A": init[0], "B": init[1], "C": init[2]}
        for op in ops:
            if op[0] == "swap":
                st[op[1]], st[op[2]] = st[op[2]], st[op[1]]
            elif op[0] == "inc":
                st[op[1]] = (st[op[1]] + op[2]) % 10
        return st

    query_reg = "C"
    ans_base = str(_exec(vals, ops_base)[query_reg])
    ans_cf = str(_exec(vals, ops_cf)[query_reg])
    assert ans_cf != ans_base

    fam = f"rev_fam_{family_idx:03d}"
    cands = tuple(str(i) for i in range(10))

    def _fmt(ops: list[tuple[Any, ...]]) -> str:
        desc = "; ".join(f"swap({o[1]},{o[2]})" if o[0] == "swap" else f"{o[1]}=({o[1]}+{o[2]}) mod 10" for o in ops)
        return (
            f"Registers A={vals[0]}, B={vals[1]}, C={vals[2]}. "
            f"Apply in order: {desc}. Final value of {query_reg} is:"
        )

    return (
        VerifiedTask(
            task_id=f"{fam}_base",
            family_id=fam,
            task_type="reversible_state",
            split=split,
            variant="base",
            prompt=_fmt(ops_base),
            answer=ans_base,
            candidates=cands,
            meta={"init": vals, "ops": ops_base, "query": query_reg},
        ),
        VerifiedTask(
            task_id=f"{fam}_cf",
            family_id=fam,
            task_type="reversible_state",
            split=split,
            variant="counterfactual",
            prompt=_fmt(ops_cf),
            answer=ans_cf,
            candidates=cands,
            meta={"init": vals, "ops": ops_cf, "query": query_reg},
        ),
    )


def _make_boolean_pair(family_idx: int, split: str, seed: int) -> tuple[VerifiedTask, VerifiedTask]:
    rng = random.Random(seed)
    a, b, c = rng.randint(0, 1), rng.randint(0, 1), rng.randint(0, 1)
    # Use XOR with a third variable so flipping c always flips the exact output
    val_base = (a ^ b) ^ c
    c_cf = 1 - c
    val_cf = (a ^ b) ^ c_cf
    assert val_base != val_cf

    fam = f"bool_fam_{family_idx:03d}"
    cands = ("0", "1")
    p_base = f"Boolean circuit: A={a}, B={b}, C={c}. Compute (A XOR B) XOR C. Output 0 or 1:"
    p_cf = f"Boolean circuit: A={a}, B={b}, C={c_cf}. Compute (A XOR B) XOR C. Output 0 or 1:"
    return (
        VerifiedTask(
            task_id=f"{fam}_base",
            family_id=fam,
            task_type="boolean_repair",
            split=split,
            variant="base",
            prompt=p_base,
            answer=str(val_base),
            candidates=cands,
            meta={"a": a, "b": b, "c": c},
        ),
        VerifiedTask(
            task_id=f"{fam}_cf",
            family_id=fam,
            task_type="boolean_repair",
            split=split,
            variant="counterfactual",
            prompt=p_cf,
            answer=str(val_cf),
            candidates=cands,
            meta={"a": a, "b": b, "c": c_cf},
        ),
    )


def verify_task_answer(task: VerifiedTask, predicted: str) -> bool:
    """Independent CPU exact verifier recomputing the task answer from structured metadata."""
    m = task.meta
    if task.task_type == "pointer_chase":
        cur = m["start"]
        for _ in range(m["hops"]):
            cur = m["edges"][cur]
        expected = cur
    elif task.task_type == "reversible_state":
        st = {"A": m["init"][0], "B": m["init"][1], "C": m["init"][2]}
        for op in m["ops"]:
            if op[0] == "swap":
                st[op[1]], st[op[2]] = st[op[2]], st[op[1]]
            elif op[0] == "inc":
                st[op[1]] = (st[op[1]] + op[2]) % 10
        expected = str(st[m["query"]])
    elif task.task_type == "boolean_repair":
        expected = str((m["a"] ^ m["b"]) ^ m["c"])
    else:
        raise ValueError(f"unknown task_type: {task.task_type}")
    if expected != task.answer:
        raise RuntimeError(f"task integrity error in {task.task_id}: {expected} != {task.answer}")
    return predicted.strip() == expected


def build_family_disjoint_gym(*, base_seed: int = 20261208) -> tuple[dict[str, list[VerifiedTask]], str]:
    """Generate family-disjoint discovery/development/confirmation splits with matched counterfactual pairs."""
    splits: dict[str, list[VerifiedTask]] = {s: [] for s in SPLIT_FAMILY_COUNTS}
    fam_counter = 0
    seen_families: set[str] = set()
    makers = (_make_pointer_pair, _make_reversible_pair, _make_boolean_pair)

    for split_name, n_fams in SPLIT_FAMILY_COUNTS.items():
        for i in range(n_fams):
            maker = makers[i % len(makers)]
            t_base, t_cf = maker(fam_counter, split_name, base_seed + fam_counter * 17)
            assert t_base.family_id not in seen_families
            seen_families.add(t_base.family_id)
            splits[split_name].extend([t_base, t_cf])
            fam_counter += 1

    # Verify strict family disjointness across all splits
    by_split_fams = {s: {t.family_id for t in tasks} for s, tasks in splits.items()}
    assert by_split_fams["discovery"].isdisjoint(by_split_fams["development"])
    assert by_split_fams["discovery"].isdisjoint(by_split_fams["confirmation"])
    assert by_split_fams["development"].isdisjoint(by_split_fams["confirmation"])

    digest_payload = [
        {"id": t.task_id, "fam": t.family_id, "split": t.split, "prompt": t.prompt, "ans": t.answer}
        for s in ("discovery", "development", "confirmation")
        for t in splits[s]
    ]
    gym_sha256 = hashlib.sha256(json.dumps(digest_payload, separators=(",", ":")).encode("utf-8")).hexdigest()
    return splits, gym_sha256


def paired_family_bootstrap(
    arm_correct_by_fam: dict[str, float],
    ref_correct_by_fam: dict[str, float],
    *,
    n_boot: int = 2000,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Paired family-level bootstrap CI for accuracy delta (arm - ref) with win/loss/tie counts."""
    fams = sorted(arm_correct_by_fam.keys())
    if fams != sorted(ref_correct_by_fam.keys()) or not fams:
        raise ValueError("mismatched or empty family keys")
    deltas = [arm_correct_by_fam[f] - ref_correct_by_fam[f] for f in fams]
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)
    mean_delta = sum(deltas) / float(len(deltas))

    rng = random.Random(seed)
    n = len(deltas)
    boot_means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / float(n) for _ in range(n_boot))
    lo = boot_means[int(0.025 * n_boot)]
    hi = boot_means[int(0.975 * n_boot)]
    return {
        "families": n,
        "mean_delta": mean_delta,
        "ci95_low": lo,
        "ci95_high": hi,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "passes_10pp_and_ci": (mean_delta >= 0.10) and (lo > 0.0),
    }
