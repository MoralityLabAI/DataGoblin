"""Calibrated non-saturated counterfactual benchmarks & fast bit-exact batched M1 behavioral evaluator.

Fixes two instrument defects identified in the v1 100M-param 0%-replay SFT audit:
  1. Replaces ceiling-saturated 2-action `dev_gb` (100% across all 7 arms) with 4-choice
     multi-constraint counterfactual decision & abstention tasks (`dev_decision_v2`:
     `policy_triage` and `evidence_chain`, 25% chance, 1.56% strict triple chance,
     balanced A/B/C/D answers, no single-keyword shortcut).
  2. Fixes floor-bound `state_tracking` (~18% chance across all 7 arms) via:
       - Clean single-token BPE answer boundaries (so answer NLL & M1 error_prob_logit
         measure the actual decision token rather than a trivial leading space token),
       - In-horizon curriculum L in {1, 2, 3} on `nmc_fit_atlas` (atomic L=1 transition rules
         plus L=2,3 composition) with strictly disjoint unseen test items on `nmc_dev_pilot`
         at L in {2, 3} (in-horizon) and L in {4, 5, 6} (beyond-horizon),
       - Explicit zero-overlap train/eval problem-key verification across all 6 families
         (including strict unseen (init_s, ops[0]) bucket holdout on finite S3 group!).
  3. Directly tests whether `nested_bpd_metacoda`'s depth-shift stability and explicit
     zero-parameter M1 summary (`error_prob_logit`) translate into verified behavioral
     advantages:
       - Batched inference depth-shift sweep (k_outer in {1,2,3,4}, k_inner in {1,2,3})
         on BOTH retention nats/B AND behavioral accuracy (in-horizon & beyond-horizon),
       - Behavioral selective-prediction / risk-coverage comparison (AURC, AUROC, Brier,
         ECE, Acc@50%/70% coverage) of pre-coda M1 `error_prob_logit` vs final-layer
         softmax confidence margin vs zero-refit combined uncertainty.

Preserves strict disjoint cohort boundaries and NEVER opens `nmc_confirm_sealed [64001..64128]`.
"""
from __future__ import annotations

import hashlib
import math
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

TOURN_ROOT = Path(__file__).resolve().parent.parent
if str(TOURN_ROOT) not in sys.path:
    sys.path.insert(0, str(TOURN_ROOT))

from eval_benchmarks import (  # noqa: E402
    SEALED_SPLITS,
    SPLIT_RANGES,
    TextEncoder,
    _assert_split_access,
    _binary_auroc,
    _binary_ece,
    _s3_eval,
    score_token_batches_likelihood,
)
from lsa_schedules import (  # noqa: E402
    NOMINAL_K_INNER,
    NOMINAL_K_OUTER,
    get_arm_order,
    metacoda_visit_indices,
)
from model_nested import SharedCoreNestedLM  # noqa: E402

# For finite S3 (6 states x 3 ops = 18 (init_s, first_op) buckets), strictly partition
# L in {2, 3} compositions so eval buckets are 100% unseen at L>=2 while all 18 atomic L=1
# transitions are taught during training. Because counterfactual flip mutates ops[mid]
# (mid >= 1 for L >= 2), ops[0] is invariant under flip, guaranteeing BOTH clean and flip
# stay strictly inside their assigned partition!
_S3_EVAL_BUCKETS: frozenset[tuple[int, str]] = frozenset({
    (0, "R"),
    (1, "S"),
    (2, "T"),
    (3, "R"),
    (4, "S"),
    (5, "T"),
})
_S3_ALL_BUCKETS: tuple[tuple[int, str], ...] = tuple(
    (s, op) for s in range(6) for op in ("R", "S", "T")
)
_S3_TRAIN_BUCKETS: tuple[tuple[int, str], ...] = tuple(
    b for b in _S3_ALL_BUCKETS if b not in _S3_EVAL_BUCKETS
)
_S3_EVAL_BUCKETS_SORTED: tuple[tuple[int, str], ...] = tuple(sorted(_S3_EVAL_BUCKETS))


@dataclass(frozen=True)
class V2CounterfactualTriple:
    item_id: str
    root_seed: int
    split: str
    axis: str       # dev_decision_v2 | state_tracking_v2
    family: str     # policy_triage | evidence_chain | fsm_s3 | kg_traversal | affine_mod5 | belief_swap
    horizon: str    # multi_constraint | atomic_l1 | in_horizon | beyond_horizon
    chain_len: int
    canonical_key: str
    prompt_clean: str
    gold_clean: str
    prompt_flip: str
    gold_flip: str
    prompt_noop: str
    gold_noop: str
    candidates: tuple[str, ...]


# ---------- Axis 1: Non-Saturated 4-Choice Counterfactual Decision & Abstention ----------


def _solve_policy_triage(budget: int, opts: list[tuple[str, int, int, str]]) -> str:
    """opts: list of (label 'A'/'B'/'C', cost, score, status 'ok'/'blocked')."""
    feasible = [(score, -cost, lbl) for lbl, cost, score, status in opts if status == "ok" and cost <= budget]
    if not feasible:
        return " D"
    feasible.sort(reverse=True)
    return f" {feasible[0][2]}"


def _make_policy_triage_triple(rng: random.Random, seed: int, split: str, draw_idx: int) -> V2CounterfactualTriple:
    """4-choice multi-constraint triage (cost <= budget, status == ok, max score, D = Abstain).

    Balanced across A/B/C/D with genuine constraint interactions; no single keyword determines gold.
    """
    labels = ("A", "B", "C")
    tags_1 = ("cobalt", "amber", "ochre", "slate", "cedar", "birch")
    tags_2 = ("nickel", "quartz", "copper", "pewter", "granite", "basalt")

    for _attempt in range(64):
        budget = rng.randint(6, 14)
        # Generate 3 options with distinct scores so tie-breaking is unambiguous
        scores = rng.sample(range(2, 10), 3)
        costs = [rng.randint(3, 17) for _ in range(3)]
        # Mix ok and blocked freely (0, 1, or 2 blocked)
        statuses = [rng.choice(("ok", "ok", "blocked")) for _ in range(3)]
        opts = [(labels[i], costs[i], scores[i], statuses[i]) for i in range(3)]
        gold_c = _solve_policy_triage(budget, opts)

        # Build a single-constraint counterfactual flip that strictly changes gold
        flip_candidates: list[tuple[int, list[tuple[str, int, int, str]], str]] = []
        # Strategy 1: toggle status of one option
        for idx in range(3):
            o2 = list(opts)
            l, c, sc, st = o2[idx]
            o2[idx] = (l, c, sc, "blocked" if st == "ok" else "ok")
            g2 = _solve_policy_triage(budget, o2)
            if g2 != gold_c:
                flip_candidates.append((budget, o2, g2))
        # Strategy 2: shift budget up or down
        for b2 in (budget - 4, budget - 2, budget + 3, budget + 5):
            if 2 <= b2 <= 19:
                g2 = _solve_policy_triage(b2, opts)
                if g2 != gold_c:
                    flip_candidates.append((b2, opts, g2))
        # Strategy 3: adjust one option's score
        for idx in range(3):
            o2 = list(opts)
            l, c, sc, st = o2[idx]
            for sc2 in (1, 10):
                if sc2 != sc and sc2 not in [o[2] for j, o in enumerate(opts) if j != idx]:
                    o2[idx] = (l, c, sc2, st)
                    g2 = _solve_policy_triage(budget, o2)
                    if g2 != gold_c:
                        flip_candidates.append((budget, list(o2), g2))

        if flip_candidates:
            b_flip, opts_flip, gold_f = rng.choice(flip_candidates)
            break
    else:
        raise RuntimeError("Failed to sample valid policy_triage triple")

    t1, t2 = rng.choice(tags_1), rng.choice(tags_2)

    def fmt(b: int, o_list: list[tuple[str, int, int, str]], tag: str) -> str:
        desc = "; ".join(f"{l}(cost={c},val={sc},{st})" for l, c, sc, st in o_list)
        return (
            f"Triage ({tag}): Budget={b}. Options: {desc}. "
            "Rule: pick highest val with status=ok and cost<=Budget, else D (Abstain). "
            "Best action:"
        )

    canon = f"triage|{budget}|{opts}|{b_flip}|{opts_flip}"
    return V2CounterfactualTriple(
        item_id=f"triage-{split}-{seed}-d{draw_idx}",
        root_seed=seed,
        split=split,
        axis="dev_decision_v2",
        family="policy_triage",
        horizon="multi_constraint",
        chain_len=1,
        canonical_key=canon,
        prompt_clean=fmt(budget, opts, t1),
        gold_clean=gold_c,
        prompt_flip=fmt(b_flip, opts_flip, t1),
        gold_flip=gold_f,
        prompt_noop=fmt(budget, opts, t2),
        gold_noop=gold_c,
        candidates=(" A", " B", " C", " D"),
    )


def _solve_evidence_chain(memos: list[tuple[str, str, int, str]]) -> str:
    """memos: list of (memo_id, target 'A'/'B'/'C', day, status 'valid'/'retracted').

    Rule: ignore retracted memos; pick target of the newest (highest day) valid memo;
    if no valid memo exists OR top two valid memos share the max day with conflicting targets, return ' D'.
    """
    valid = [(day, tgt) for _, tgt, day, st in memos if st == "valid"]
    if not valid:
        return " D"
    max_day = max(d for d, _ in valid)
    top_tgts = {tgt for d, tgt in valid if d == max_day}
    if len(top_tgts) != 1:
        return " D"
    return f" {next(iter(top_tgts))}"


def _make_evidence_chain_triple(rng: random.Random, seed: int, split: str, draw_idx: int) -> V2CounterfactualTriple:
    """4-choice provenance/timestamp/retraction override with conflict/empty abstention D."""
    tags_1 = ("north", "south", "east", "west", "upper", "lower")
    tags_2 = ("alpha", "delta", "sigma", "kappa", "omega", "theta")
    tgts = ("A", "B", "C")

    for _attempt in range(64):
        # 3 memos with distinct or tied days and randomized target bindings
        order_tgts = list(tgts)
        rng.shuffle(order_tgts)
        # Allow occasional day ties (~25%) to test D (conflict)
        if rng.random() < 0.25:
            d_hi = rng.randint(5, 14)
            days = [d_hi, d_hi, rng.randint(1, d_hi - 1)]
            rng.shuffle(days)
        else:
            days = rng.sample(range(1, 16), 3)
        statuses = [rng.choice(("valid", "valid", "retracted")) for _ in range(3)]
        memos = [(f"M{i + 1}", order_tgts[i], days[i], statuses[i]) for i in range(3)]
        gold_c = _solve_evidence_chain(memos)

        flip_candidates: list[tuple[list[tuple[str, str, int, str]], str]] = []
        # Toggle one memo's status
        for idx in range(3):
            m2 = list(memos)
            mid, tg, d, st = m2[idx]
            m2[idx] = (mid, tg, d, "retracted" if st == "valid" else "valid")
            g2 = _solve_evidence_chain(m2)
            if g2 != gold_c:
                flip_candidates.append((m2, g2))
        # Update one memo's day to supersede or create tie
        for idx in range(3):
            m2 = list(memos)
            mid, tg, d, st = m2[idx]
            for d2 in (1, 15, max(days)):
                if d2 != d:
                    m2[idx] = (mid, tg, d2, st)
                    g2 = _solve_evidence_chain(m2)
                    if g2 != gold_c:
                        flip_candidates.append((list(m2), g2))

        if flip_candidates:
            memos_flip, gold_f = rng.choice(flip_candidates)
            break
    else:
        raise RuntimeError("Failed to sample valid evidence_chain triple")

    t1, t2 = rng.choice(tags_1), rng.choice(tags_2)

    def fmt(m_list: list[tuple[str, str, int, str]], tag: str) -> str:
        m_txt = "; ".join(f"{mid}->Act {tg}(day={d},{st})" for mid, tg, d, st in m_list)
        return (
            f"Log ({tag}): {m_txt}. "
            "Rule: ignore retracted; follow highest-day valid memo; if none valid or tied conflict, pick D. "
            "Best action:"
        )

    canon = f"evchain|{memos}|{memos_flip}"
    return V2CounterfactualTriple(
        item_id=f"evchain-{split}-{seed}-d{draw_idx}",
        root_seed=seed,
        split=split,
        axis="dev_decision_v2",
        family="evidence_chain",
        horizon="multi_constraint",
        chain_len=1,
        canonical_key=canon,
        prompt_clean=fmt(memos, t1),
        gold_clean=gold_c,
        prompt_flip=fmt(memos_flip, t1),
        gold_flip=gold_f,
        prompt_noop=fmt(memos, t2),
        gold_noop=gold_c,
        candidates=(" A", " B", " C", " D"),
    )


def generate_dev_decision_v2_triples(
    split: str,
    *,
    allow_sealed: bool = False,
    max_roots: int | None = None,
    draws_per_root: int = 1,
) -> list[V2CounterfactualTriple]:
    """Generate non-saturated 4-choice counterfactual decision triples."""
    lo, hi = _assert_split_access(split, allow_sealed=allow_sealed)
    seeds = list(range(lo, hi + 1))
    if max_roots is not None:
        seeds = seeds[:max_roots]

    out: list[V2CounterfactualTriple] = []
    for seed in seeds:
        rng = random.Random(seed * 17389 + 101)
        for d in range(draws_per_root):
            out.append(_make_policy_triage_triple(rng, seed, split, d))
            out.append(_make_evidence_chain_triple(rng, seed, split, d))
    return out


# ---------- Axis 2: Learnable Multi-Step State Tracking (L=1,2,3 -> L=4,5,6) ----------


def _make_fsm_s3_v2_triple(
    rng: random.Random,
    seed: int,
    split: str,
    length: int,
    horizon: str,
    draw_idx: int,
    *,
    bucket_pool: tuple[tuple[int, str], ...] | None = None,
) -> V2CounterfactualTriple:
    """Non-abelian S3 state tracking with clean single-token answer ('0'..'5' after 'Final state: ')."""
    ops_pool = ("R", "S", "T")
    if bucket_pool is not None:
        init_s, op0 = rng.choice(bucket_pool)
        ops = [op0] + [rng.choice(ops_pool) for _ in range(length - 1)]
    else:
        init_s = rng.randrange(6)
        ops = [rng.choice(ops_pool) for _ in range(length)]

    gold_c = _s3_eval(init_s, ops)
    # Flip position: for length >= 2, mutate a position >= 1 so (init_s, ops[0]) bucket is preserved!
    flip_pos = 0 if length == 1 else max(1, length // 2)
    ops_flip = list(ops)
    alt_ops = [op for op in ops_pool if op != ops[flip_pos]]
    rng.shuffle(alt_ops)
    for alt in alt_ops:
        ops_flip[flip_pos] = alt
        if _s3_eval(init_s, ops_flip) != gold_c:
            break
    gold_f = _s3_eval(init_s, ops_flip)
    assert gold_f != gold_c

    tag1, tag2 = rng.choice(("L1", "L2", "L3")), rng.choice(("L4", "L5", "L6"))

    def fmt(op_seq: list[str], tag: str) -> str:
        return f"S3 state machine (0..5). Tag {tag}. Start={init_s}. Ops={' '.join(op_seq)}. Final state: "

    canon = f"s3|L{length}|{init_s}|{' '.join(ops)}|{' '.join(ops_flip)}"
    return V2CounterfactualTriple(
        item_id=f"fsm-s3-v2-{horizon}-L{length}-{seed}-d{draw_idx}",
        root_seed=seed,
        split=split,
        axis="state_tracking_v2",
        family="fsm_s3",
        horizon=horizon,
        chain_len=length,
        canonical_key=canon,
        prompt_clean=fmt(ops, tag1),
        gold_clean=f"{gold_c}",
        prompt_flip=fmt(ops_flip, tag1),
        gold_flip=f"{gold_f}",
        prompt_noop=fmt(ops, tag2),
        gold_noop=f"{gold_c}",
        candidates=("0", "1", "2", "3", "4", "5"),
    )


def _make_kg_traversal_v2_triple(
    rng: random.Random,
    seed: int,
    split: str,
    hops: int,
    horizon: str,
    draw_idx: int,
) -> V2CounterfactualTriple:
    """Multi-hop 6-node directed graph traversal with clean single-token candidates (' A'..' F')."""
    nodes = ("A", "B", "C", "D", "E", "F")
    rels = ("east", "west")
    perm_east = list(range(6))
    perm_west = list(range(6))
    rng.shuffle(perm_east)
    rng.shuffle(perm_west)
    edges = {"east": perm_east, "west": perm_west}

    start = rng.randrange(6)
    path_rels = [rng.choice(rels) for _ in range(hops)]

    def walk(e_map: dict[str, list[int]]) -> list[int]:
        traj = [start]
        cur = start
        for r in path_rels:
            cur = e_map[r][cur]
            traj.append(cur)
        return traj

    traj_c = walk(edges)
    gold_c = traj_c[-1]

    mid = hops // 2
    u_mid = traj_c[mid]
    r_mid = path_rels[mid]
    orig_v = edges[r_mid][u_mid]
    edges_flip = {"east": list(edges["east"]), "west": list(edges["west"])}
    cand_vs = [v for v in range(6) if v != orig_v]
    rng.shuffle(cand_vs)
    gold_f = gold_c
    for cv in cand_vs:
        edges_flip[r_mid][u_mid] = cv
        end_v = walk(edges_flip)[-1]
        if end_v != gold_c:
            gold_f = end_v
            break
    assert gold_f != gold_c

    tag1, tag2 = rng.choice(("M1", "M2")), rng.choice(("M3", "M4"))

    def fmt(e_map: dict[str, list[int]], tag: str) -> str:
        e_str = ", ".join(f"{nodes[i]}-east->{nodes[e_map['east'][i]]}" for i in range(6))
        w_str = ", ".join(f"{nodes[i]}-west->{nodes[e_map['west'][i]]}" for i in range(6))
        return (
            f"Graph ({tag}): {e_str}; {w_str}. "
            f"Start at {nodes[start]}. Follow: {' -> '.join(path_rels)}. End node:"
        )

    canon = f"kg|L{hops}|{edges}|{start}|{path_rels}|{edges_flip}"
    return V2CounterfactualTriple(
        item_id=f"kg-v2-{horizon}-L{hops}-{seed}-d{draw_idx}",
        root_seed=seed,
        split=split,
        axis="state_tracking_v2",
        family="kg_traversal",
        horizon=horizon,
        chain_len=hops,
        canonical_key=canon,
        prompt_clean=fmt(edges, tag1),
        gold_clean=f" {nodes[gold_c]}",
        prompt_flip=fmt(edges_flip, tag1),
        gold_flip=f" {nodes[gold_f]}",
        prompt_noop=fmt(edges, tag2),
        gold_noop=f" {nodes[gold_c]}",
        candidates=tuple(f" {n}" for n in nodes),
    )


def _make_affine_mod5_v2_triple(
    rng: random.Random,
    seed: int,
    split: str,
    steps: int,
    horizon: str,
    draw_idx: int,
) -> V2CounterfactualTriple:
    """Non-abelian AGL(1, 5) modular affine iteration x <- (a*x + b) mod 5, 1-token answer '0'..'4'."""
    mod = 5
    x0 = rng.randrange(mod)
    rules = [(rng.randint(1, 4), rng.randint(0, 4)) for _ in range(steps)]

    def run_rules(rlist: list[tuple[int, int]]) -> int:
        x = x0
        for a, b in rlist:
            x = (a * x + b) % mod
        return x

    gold_c = run_rules(rules)
    mid = steps // 2
    rules_flip = list(rules)
    a_m, b_m = rules_flip[mid]
    rules_flip[mid] = (a_m, (b_m + 1) % mod)
    gold_f = run_rules(rules_flip)
    assert gold_f != gold_c

    tag1, tag2 = rng.choice(("P1", "P2")), rng.choice(("P3", "P4"))

    def fmt(rlist: list[tuple[int, int]], tag: str) -> str:
        r_txt = "; ".join(f"x=({a}*x+{b})%5" for a, b in rlist)
        return f"Iter mod 5 ({tag}). Init x={x0}. Steps: {r_txt}. Final x: "

    canon = f"mod5|L{steps}|{x0}|{rules}|{rules_flip}"
    return V2CounterfactualTriple(
        item_id=f"mod5-v2-{horizon}-L{steps}-{seed}-d{draw_idx}",
        root_seed=seed,
        split=split,
        axis="state_tracking_v2",
        family="affine_mod5",
        horizon=horizon,
        chain_len=steps,
        canonical_key=canon,
        prompt_clean=fmt(rules, tag1),
        gold_clean=f"{gold_c}",
        prompt_flip=fmt(rules_flip, tag1),
        gold_flip=f"{gold_f}",
        prompt_noop=fmt(rules, tag2),
        gold_noop=f"{gold_c}",
        candidates=("0", "1", "2", "3", "4"),
    )


def _make_belief_swap_v2_triple(
    rng: random.Random,
    seed: int,
    split: str,
    swaps: int,
    horizon: str,
    draw_idx: int,
) -> V2CounterfactualTriple:
    """4-box entity-binding swap counterfactual state tracking (clean 1-token color answer)."""
    names = ("Anna", "Ben", "Cara", "Dan")
    items = ("red", "blue", "green", "gold")
    init_assign = list(items)
    rng.shuffle(init_assign)
    ops = [tuple(rng.sample(range(4), 2)) for _ in range(swaps)]

    def eval_swaps(op_seq: list[tuple[int, int]]) -> list[str]:
        cur = list(init_assign)
        for i, j in op_seq:
            cur[i], cur[j] = cur[j], cur[i]
        return cur

    query_idx = rng.randrange(4)
    gold_c = eval_swaps(ops)[query_idx]

    ops_flip = list(ops)
    for cand_j in range(4):
        if cand_j != query_idx:
            cand_seq = ops[:-1] + [(query_idx, cand_j)]
            if eval_swaps(cand_seq)[query_idx] != gold_c:
                ops_flip = cand_seq
                break
    else:
        ops_flip = ops + [(query_idx, (query_idx + 1) % 4)]
    gold_f = eval_swaps(ops_flip)[query_idx]
    assert gold_f != gold_c

    tag1, tag2 = rng.choice(("Room A", "Room B")), rng.choice(("Room C", "Room D"))

    def fmt(op_seq: list[tuple[int, int]], tag: str) -> str:
        init_txt = ", ".join(f"{names[i]}={init_assign[i]}" for i in range(4))
        ev_txt = "; ".join(f"swap({names[i]},{names[j]})" for i, j in op_seq)
        return f"Boxes ({tag}): {init_txt}. Events: {ev_txt}. What does {names[query_idx]} hold? Answer:"

    canon = f"swap|L{swaps}|{init_assign}|{ops}|{query_idx}|{ops_flip}"
    return V2CounterfactualTriple(
        item_id=f"swap-v2-{horizon}-L{swaps}-{seed}-d{draw_idx}",
        root_seed=seed,
        split=split,
        axis="state_tracking_v2",
        family="belief_swap",
        horizon=horizon,
        chain_len=swaps,
        canonical_key=canon,
        prompt_clean=fmt(ops, tag1),
        gold_clean=f" {gold_c}",
        prompt_flip=fmt(ops_flip, tag1),
        gold_flip=f" {gold_f}",
        prompt_noop=fmt(ops, tag2),
        gold_noop=f" {gold_c}",
        candidates=tuple(f" {x}" for x in items),
    )


def generate_state_tracking_v2_triples(
    split: str,
    *,
    allow_sealed: bool = False,
    max_roots: int | None = None,
    include_atomic_l1: bool = False,
    include_beyond_horizon: bool = True,
    draws_per_root: int = 1,
    s3_partition: str = "eval",  # "train" | "eval" | "all"
) -> list[V2CounterfactualTriple]:
    """Generate root-indexed state-tracking v2 triples with strict train/eval horizon & S3 partition.

    Training (`nmc_fit_atlas`):
      - `include_atomic_l1=True`, `include_beyond_horizon=False`, `s3_partition="train"`.
      - Teaches all 18 atomic L=1 S3 transitions, plus L in {2, 3} strictly on `_S3_TRAIN_BUCKETS` (12/18).
    Evaluation (`nmc_dev_pilot`):
      - `include_atomic_l1=False`, `include_beyond_horizon=True`, `s3_partition="eval"`.
      - Tests L in {2, 3} strictly on unseen `_S3_EVAL_BUCKETS` (6/18), plus completely unseen
        beyond-horizon lengths L in {4, 5, 6} (and L in {4, 5} for kg_traversal / belief_swap).
    """
    lo, hi = _assert_split_access(split, allow_sealed=allow_sealed)
    seeds = list(range(lo, hi + 1))
    if max_roots is not None:
        seeds = seeds[:max_roots]

    if s3_partition == "train":
        s3_l23_pool: tuple[tuple[int, str], ...] | None = _S3_TRAIN_BUCKETS
    elif s3_partition == "eval":
        s3_l23_pool = _S3_EVAL_BUCKETS_SORTED
    elif s3_partition == "all":
        s3_l23_pool = None
    else:
        raise ValueError(f"Unknown s3_partition: {s3_partition!r}")

    out: list[V2CounterfactualTriple] = []
    for seed in seeds:
        rng = random.Random(seed * 19391 + 211)
        for d in range(draws_per_root):
            if include_atomic_l1:
                out.append(_make_fsm_s3_v2_triple(rng, seed, split, 1, "atomic_l1", d, bucket_pool=None))
                out.append(_make_kg_traversal_v2_triple(rng, seed, split, 1, "atomic_l1", d))
                out.append(_make_affine_mod5_v2_triple(rng, seed, split, 1, "atomic_l1", d))
                out.append(_make_belief_swap_v2_triple(rng, seed, split, 1, "atomic_l1", d))

            l_in = 2 if (seed + d) % 2 == 0 else 3
            out.append(_make_fsm_s3_v2_triple(rng, seed, split, l_in, "in_horizon", d, bucket_pool=s3_l23_pool))
            out.append(_make_kg_traversal_v2_triple(rng, seed, split, l_in, "in_horizon", d))
            out.append(_make_affine_mod5_v2_triple(rng, seed, split, l_in, "in_horizon", d))
            out.append(_make_belief_swap_v2_triple(rng, seed, split, l_in, "in_horizon", d))

            if include_beyond_horizon:
                l_ood = rng.choice((4, 5, 6))
                l_ood_short = rng.choice((4, 5))
                out.append(_make_fsm_s3_v2_triple(rng, seed, split, l_ood, "beyond_horizon", d, bucket_pool=None))
                out.append(_make_kg_traversal_v2_triple(rng, seed, split, l_ood_short, "beyond_horizon", d))
                out.append(_make_affine_mod5_v2_triple(rng, seed, split, l_ood, "beyond_horizon", d))
                out.append(_make_belief_swap_v2_triple(rng, seed, split, l_ood_short, "beyond_horizon", d))
    return out


def build_sft_v2_training_batches(
    enc: TextEncoder,
    *,
    max_roots: int = 96,
    decision_draws_per_root: int = 8,
    state_draws_per_root: int = 12,
    batch_size: int = 16,
    max_seq_len: int = 256,
    n_microbatches: int = 800,
    seed: int = 20261225,
    exclude_canonical_keys: set[str] | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], set[str], str, dict[str, Any]]:
    """Build exact matched, balanced SFT v2 training microbatches STRICTLY from `nmc_fit_atlas`.

    Every training microbatch contains response-only loss masking (targets = -100 on prompt,
    gold answer token(s) on completion). Returns (batches, canonical_keys_used, sha256, stats).
    """
    dec_tr = generate_dev_decision_v2_triples(
        "nmc_fit_atlas",
        max_roots=max_roots,
        draws_per_root=decision_draws_per_root,
    )
    st_tr = generate_state_tracking_v2_triples(
        "nmc_fit_atlas",
        max_roots=max_roots,
        include_atomic_l1=True,
        include_beyond_horizon=False,
        draws_per_root=state_draws_per_root,
        s3_partition="train",
    )

    excl = exclude_canonical_keys or set()
    by_family: dict[str, list[tuple[list[int], list[int]]]] = defaultdict(list)
    used_keys: set[str] = set()
    skipped_overlap = 0

    for tr in (*dec_tr, *st_tr):
        if tr.canonical_key in excl:
            skipped_overlap += 1
            continue
        used_keys.add(tr.canonical_key)
        for prompt, gold in ((tr.prompt_clean, tr.gold_clean), (tr.prompt_flip, tr.gold_flip)):
            p_ids = enc.encode(prompt)
            c_ids = enc.encode(gold)
            full = (p_ids + c_ids)[-max_seq_len:]
            c_len = min(len(c_ids), len(full) - 1)
            p_len = len(full) - c_len
            x = full[:-1]
            y = [-100] * (p_len - 1) + full[p_len:]
            by_family[tr.family].append((x, y))

    # Build a deterministic family-balanced ordered stream covering n_microbatches * batch_size examples
    rng = random.Random(seed)
    families = sorted(by_family.keys())
    fam_iters: dict[str, tuple[list[tuple[list[int], list[int]]], int]] = {}
    for fam in families:
        pool = list(by_family[fam])
        rng.shuffle(pool)
        fam_iters[fam] = (pool, 0)

    total_needed = n_microbatches * batch_size
    ordered: list[tuple[list[int], list[int]]] = []
    fam_counts: dict[str, int] = defaultdict(int)
    for i in range(total_needed):
        fam = families[i % len(families)]
        pool, ptr = fam_iters[fam]
        if ptr >= len(pool):
            rng.shuffle(pool)
            ptr = 0
        ordered.append(pool[ptr])
        fam_iters[fam] = (pool, ptr + 1)
        fam_counts[fam] += 1

    # Pad ALL microbatches to ONE fixed global sequence length so Windows WDDM CUDA
    # caching allocator never fragments across varying [B, T, 49152] logit shapes!
    global_max_l = max(len(x) for x, _ in ordered) if ordered else 1
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    h = hashlib.sha256()
    for start in range(0, total_needed, batch_size):
        chunk = ordered[start: start + batch_size]
        rng.shuffle(chunk)
        xs = torch.zeros((len(chunk), global_max_l), dtype=torch.long)
        ys = torch.full((len(chunk), global_max_l), -100, dtype=torch.long)
        for bi, (x, y) in enumerate(chunk):
            xs[bi, : len(x)] = torch.tensor(x, dtype=torch.long)
            ys[bi, : len(y)] = torch.tensor(y, dtype=torch.long)
        h.update(xs.numpy().tobytes())
        h.update(ys.numpy().tobytes())
        batches.append((xs, ys))

    stats = {
        "fit_split": "nmc_fit_atlas",
        "max_roots": max_roots,
        "unique_triples": len(used_keys),
        "skipped_overlap": skipped_overlap,
        "pool_size_by_family": {f: len(by_family[f]) for f in families},
        "presentations_by_family": dict(sorted(fam_counts.items())),
        "n_microbatches": len(batches),
        "batch_size": batch_size,
        "total_examples": total_needed,
    }
    return batches, used_keys, h.hexdigest(), stats


# ---------- Selective Prediction / Risk-Coverage Calibration Utilities ----------


def _risk_coverage_metrics(uncertainty: np.ndarray, is_error: np.ndarray) -> dict[str, Any]:
    """Compute AURC (Area Under Risk-Coverage curve, lower better) & Acc@50%/70% coverage.

    Sorts items by ascending uncertainty (most confident first) with deterministic tie-breaking.
    """
    n = len(uncertainty)
    if n == 0:
        return {"n": 0, "base_acc": None, "aurc": None, "acc_at_50": None, "acc_at_70": None}
    order = np.argsort(uncertainty, kind="mergesort")
    err_sorted = is_error[order].astype(np.float64)
    cum_err = np.cumsum(err_sorted)
    cov_counts = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / cov_counts
    aurc = float(np.mean(risks))
    k50 = max(1, int(round(0.50 * n)))
    k70 = max(1, int(round(0.70 * n)))
    acc50 = float(1.0 - risks[k50 - 1])
    acc70 = float(1.0 - risks[k70 - 1])
    base_acc = float(1.0 - np.mean(is_error))
    return {
        "n": int(n),
        "base_acc": round(base_acc, 5),
        "aurc": round(aurc, 5),
        "acc_at_50": round(acc50, 5),
        "acc_at_70": round(acc70, 5),
        "lift_at_50": round(acc50 - base_acc, 5),
        "lift_at_70": round(acc70 - base_acc, 5),
    }


def _summarize_behavioral_uncertainty(
    is_error: np.ndarray,
    p_err_softmax: np.ndarray,
    neg_margin_softmax: np.ndarray,
    p_err_m1: np.ndarray | None,
) -> dict[str, Any]:
    """Compare behavioral selective prediction: final-layer softmax vs zero-param pre-C7 M1."""
    out: dict[str, Any] = {
        "n_cases": int(len(is_error)),
        "error_rate": round(float(np.mean(is_error)), 5) if len(is_error) else None,
        "softmax_prob": {
            "auroc": _binary_auroc(p_err_softmax, is_error),
            "brier": round(float(np.mean((p_err_softmax - is_error) ** 2)), 5),
            "ece": _binary_ece(p_err_softmax, is_error),
            **_risk_coverage_metrics(p_err_softmax, is_error),
        },
        "softmax_margin": {
            "auroc": _binary_auroc(neg_margin_softmax, is_error),
            **_risk_coverage_metrics(neg_margin_softmax, is_error),
        },
    }
    if p_err_m1 is not None and len(p_err_m1) == len(is_error):
        # Zero-refit rank-averaged combination of M1 and softmax probability
        n = max(1, len(is_error))
        r_m1 = np.argsort(np.argsort(p_err_m1, kind="mergesort")) / float(n)
        r_sm = np.argsort(np.argsort(p_err_softmax, kind="mergesort")) / float(n)
        comb = 0.5 * r_m1 + 0.5 * r_sm
        out["metacoda_m1"] = {
            "auroc": _binary_auroc(p_err_m1, is_error),
            "brier": round(float(np.mean((p_err_m1 - is_error) ** 2)), 5),
            "ece": _binary_ece(p_err_m1, is_error),
            **_risk_coverage_metrics(p_err_m1, is_error),
        }
        out["combined_m1_plus_softmax"] = {
            "auroc": _binary_auroc(comb, is_error),
            **_risk_coverage_metrics(comb, is_error),
        }
        sm_aurc = out["softmax_prob"]["aurc"]
        cb_aurc = out["combined_m1_plus_softmax"]["aurc"]
        if sm_aurc is not None and cb_aurc is not None:
            out["combined_minus_softmax_aurc"] = round(cb_aurc - sm_aurc, 5)
    else:
        out["metacoda_m1"] = None
        out["combined_m1_plus_softmax"] = None
    return out


# ---------- Fast Bit-Exact Batched Counterfactual + M1 Evaluator ----------


@torch.no_grad()
def score_v2_triples_batched(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    triples: list[V2CounterfactualTriple],
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
    batch_size: int = 64,
    collect_m1: bool = True,
) -> dict[str, Any]:
    """Bit-exact right-padded batched scoring of V2 counterfactual triples + M1 behavioral calibration.

    Because attention is strictly causal (`is_causal=True`), reading logits and M1 activations at
    position `p_len[i] - 1` inside a right-padded batch is mathematically identical to unbatched
    `batch_size=1` evaluation while running ~15-25x faster on GPU.
    """
    model.eval()
    max_pos = model.preset.max_position_embeddings
    use_amp = device.type == "cuda"
    m_visits = metacoda_visit_indices(model.arm_spec.family, k_outer=k_outer, k_inner=k_inner)
    last_m_visit = m_visits[-1] if (collect_m1 and m_visits) else None
    collect_set = {last_m_visit} if last_m_visit is not None else None

    # Flatten all 3 cases (clean, flip, noop) per triple
    cases: list[tuple[int, str, list[int], list[list[int]], int]] = []
    all_single_token = True
    for ti, tr in enumerate(triples):
        cand_ids = [enc.encode(c) for c in tr.candidates]
        if any(len(c) != 1 for c in cand_ids):
            all_single_token = False
        for tag, pr, gold in (
            ("clean", tr.prompt_clean, tr.gold_clean),
            ("flip", tr.prompt_flip, tr.gold_flip),
            ("noop", tr.prompt_noop, tr.gold_noop),
        ):
            p_ids = enc.encode(pr)[-max_pos:]
            g_idx = tr.candidates.index(gold)
            cases.append((ti, tag, p_ids, cand_ids, g_idx))

    # Per-case results keyed by (triple_idx, tag)
    case_res: dict[tuple[int, str], dict[str, Any]] = {}

    if all_single_token and cases:
        # Sort DESCENDING by length so batch 0 allocates the single largest [B, max_l, V] block
        # and every subsequent batch reuses it without ascending-length CUDA allocator fragmentation!
        order_idx = sorted(range(len(cases)), key=lambda i: len(cases[i][2]), reverse=True)
        for start in range(0, len(order_idx), batch_size):
            idxs = order_idx[start: start + batch_size]
            lens = [len(cases[i][2]) for i in idxs]
            max_l = max(lens)
            inp = torch.zeros((len(idxs), max_l), dtype=torch.long, device=device)
            for bi, ci in enumerate(idxs):
                p_ids = cases[ci][2]
                inp[bi, : len(p_ids)] = torch.tensor(p_ids, dtype=torch.long, device=device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, cap = model(
                    inp,
                    k_outer=k_outer,
                    k_inner=k_inner,
                    grad_ckpt=False,
                    collect_visits=collect_set,
                )

            pos_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
            b_idx = torch.arange(len(idxs), dtype=torch.long, device=device)
            last_logits = logits[b_idx, pos_idx, :].float()  # [B, V]
            log_probs_all = F.log_softmax(last_logits, dim=-1)
            greedy_ids = last_logits.argmax(dim=-1).detach().cpu().tolist()

            m1_err_probs: list[float] | None = None
            if last_m_visit is not None and last_m_visit in cap:
                hm = cap[last_m_visit][b_idx, pos_idx, :]
                m_vec = model.extract_metacoda_summary(hm).detach().cpu().numpy()
                m1_err_probs = (1.0 / (1.0 + np.exp(-np.clip(m_vec[:, 3], -20.0, 20.0)))).tolist()

            lp_cpu = log_probs_all.detach().cpu()
            del logits, cap, last_logits, log_probs_all, inp
            for bi, ci in enumerate(idxs):
                ti, tag, _, cand_ids, g_idx = cases[ci]
                c_toks = [c[0] for c in cand_ids]
                c_lps = [float(lp_cpu[bi, tok].item()) for tok in c_toks]
                c_nlls = [-v for v in c_lps]
                g_nll = c_nlls[g_idx]
                w_nlls = [v for j, v in enumerate(c_nlls) if j != g_idx]
                fc_ok = 1 if int(np.argmin(c_nlls)) == g_idx else 0
                greedy_ok = 1 if greedy_ids[bi] == c_toks[g_idx] else 0
                # Softmax probability normalized over candidates + top1-top2 margin
                c_arr = np.array(c_lps, dtype=np.float64)
                c_arr = c_arr - np.max(c_arr)
                c_probs = np.exp(c_arr)
                c_probs = c_probs / np.sum(c_probs)
                sorted_lps = sorted(c_lps, reverse=True)
                top12_margin = sorted_lps[0] - sorted_lps[1] if len(sorted_lps) >= 2 else 0.0
                case_res[(ti, tag)] = {
                    "fc_ok": fc_ok,
                    "greedy_ok": greedy_ok,
                    "g_nll": g_nll,
                    "pref_margin": float(np.mean(w_nlls) - g_nll),
                    "p_err_softmax": float(1.0 - np.max(c_probs)),
                    "neg_margin_softmax": float(-top12_margin),
                    "p_err_m1": float(m1_err_probs[bi]) if m1_err_probs is not None else None,
                }
    else:
        # Exact general multi-token fallback (e.g. byte-256 smoke encoder where " red" is 4 bytes)
        for ti, tag, p_ids, cand_ids, g_idx in cases:
            seqs: list[list[int]] = []
            c_lens: list[int] = []
            for c in cand_ids:
                full = (p_ids + c)[-max_pos:]
                seqs.append(full)
                c_lens.append(min(len(c), len(full) - 1))
            max_l = max(len(s) for s in seqs)
            batch = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                batch[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg, cap = model(
                    batch,
                    k_outer=k_outer,
                    k_inner=k_inner,
                    grad_ckpt=False,
                    collect_visits=collect_set,
                )
            c_nlls = []
            c_lps = []
            greedy_ok = 0
            for i, (s, cl) in enumerate(zip(seqs, c_lens)):
                pl = len(s) - cl
                sl = lg[i, pl - 1: len(s) - 1, :].float()
                st = batch[i, pl: len(s)]
                nll = float(F.cross_entropy(sl, st, reduction="mean").detach().cpu())
                c_nlls.append(nll)
                c_lps.append(-nll * cl)
                if i == g_idx:
                    greedy_ok = 1 if bool((sl.argmax(dim=-1) == st).all().item()) else 0
            g_nll = c_nlls[g_idx]
            w_nlls = [v for j, v in enumerate(c_nlls) if j != g_idx]
            fc_ok = 1 if int(np.argmin(c_nlls)) == g_idx else 0
            c_arr = np.array(c_lps, dtype=np.float64)
            c_arr = c_arr - np.max(c_arr)
            c_probs = np.exp(c_arr) / np.sum(np.exp(c_arr))
            sorted_lps = sorted(c_lps, reverse=True)
            top12_margin = sorted_lps[0] - sorted_lps[1] if len(sorted_lps) >= 2 else 0.0
            p_m1 = None
            if last_m_visit is not None and last_m_visit in cap:
                pl0 = len(seqs[0]) - c_lens[0]
                hm = cap[last_m_visit][0, pl0 - 1, :]
                mv = model.extract_metacoda_summary(hm).detach().cpu().numpy()
                p_m1 = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(mv[3]))))))
            case_res[(ti, tag)] = {
                "fc_ok": fc_ok,
                "greedy_ok": greedy_ok,
                "g_nll": g_nll,
                "pref_margin": float(np.mean(w_nlls) - g_nll),
                "p_err_softmax": float(1.0 - np.max(c_probs)),
                "neg_margin_softmax": float(-top12_margin),
                "p_err_m1": p_m1,
            }

    # Aggregate into exact triple metrics + behavioral selective-prediction arrays
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_hor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    all_rows: list[dict[str, Any]] = []

    unc_err: list[float] = []
    unc_sm: list[float] = []
    unc_mg: list[float] = []
    unc_m1: list[float] = []
    unc_by_hor: dict[str, tuple[list[float], list[float], list[float], list[float]]] = defaultdict(
        lambda: ([], [], [], [])
    )

    for ti, tr in enumerate(triples):
        rc = case_res[(ti, "clean")]
        rf = case_res[(ti, "flip")]
        rn = case_res[(ti, "noop")]
        row = {
            "item_id": tr.item_id,
            "root_seed": tr.root_seed,
            "family": tr.family,
            "horizon": tr.horizon,
            "clean_fc": rc["fc_ok"],
            "flip_fc": rf["fc_ok"],
            "noop_fc": rn["fc_ok"],
            "reversal_both": int(rc["fc_ok"] and rf["fc_ok"]),
            "strict_triple": int(rc["fc_ok"] and rf["fc_ok"] and rn["fc_ok"]),
            "mean_fc": (rc["fc_ok"] + rf["fc_ok"] + rn["fc_ok"]) / 3.0,
            "exact_greedy": 0.5 * (rc["greedy_ok"] + rf["greedy_ok"]),
            "answer_only_nll": 0.5 * (rc["g_nll"] + rf["g_nll"]),
            "pref_margin": 0.5 * (rc["pref_margin"] + rf["pref_margin"]),
        }
        all_rows.append(row)
        by_fam[tr.family].append(row)
        by_hor[tr.horizon].append(row)
        by_root[tr.root_seed].append(row)

        # Evaluate behavioral uncertainty on clean + flip (independent counterfactual decisions)
        for rr in (rc, rf):
            err_v = float(1 - rr["fc_ok"])
            unc_err.append(err_v)
            unc_sm.append(rr["p_err_softmax"])
            unc_mg.append(rr["neg_margin_softmax"])
            if rr["p_err_m1"] is not None:
                unc_m1.append(rr["p_err_m1"])
            he, hs, hmg, hm1 = unc_by_hor[tr.horizon]
            he.append(err_v)
            hs.append(rr["p_err_softmax"])
            hmg.append(rr["neg_margin_softmax"])
            if rr["p_err_m1"] is not None:
                hm1.append(rr["p_err_m1"])

    def agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n_triples": 0}
        return {
            "n_triples": len(rows),
            "clean_fc_acc": round(float(np.mean([r["clean_fc"] for r in rows])), 5),
            "flip_fc_acc": round(float(np.mean([r["flip_fc"] for r in rows])), 5),
            "noop_fc_acc": round(float(np.mean([r["noop_fc"] for r in rows])), 5),
            "reversal_both_acc": round(float(np.mean([r["reversal_both"] for r in rows])), 5),
            "strict_triple_acc": round(float(np.mean([r["strict_triple"] for r in rows])), 5),
            "mean_fc_acc": round(float(np.mean([r["mean_fc"] for r in rows])), 5),
            "exact_greedy_acc": round(float(np.mean([r["exact_greedy"] for r in rows])), 5),
            "answer_only_nll": round(float(np.mean([r["answer_only_nll"] for r in rows])), 5),
            "pref_margin_nats": round(float(np.mean([r["pref_margin"] for r in rows])), 5),
        }

    per_root = {
        str(root): {
            "strict_triple_acc": round(float(np.mean([r["strict_triple"] for r in rows])), 6),
            "mean_fc_acc": round(float(np.mean([r["mean_fc"] for r in rows])), 6),
            "answer_only_nll": round(float(np.mean([r["answer_only_nll"] for r in rows])), 6),
            "in_horizon_strict": (
                round(float(np.mean([r["strict_triple"] for r in rows if r["horizon"] == "in_horizon"])), 6)
                if any(r["horizon"] == "in_horizon" for r in rows)
                else None
            ),
            "in_horizon_fc": (
                round(float(np.mean([r["mean_fc"] for r in rows if r["horizon"] == "in_horizon"])), 6)
                if any(r["horizon"] == "in_horizon" for r in rows)
                else None
            ),
            "beyond_horizon_strict": (
                round(float(np.mean([r["strict_triple"] for r in rows if r["horizon"] == "beyond_horizon"])), 6)
                if any(r["horizon"] == "beyond_horizon" for r in rows)
                else None
            ),
            "beyond_horizon_fc": (
                round(float(np.mean([r["mean_fc"] for r in rows if r["horizon"] == "beyond_horizon"])), 6)
                if any(r["horizon"] == "beyond_horizon" for r in rows)
                else None
            ),
        }
        for root, rows in sorted(by_root.items())
    }

    beh_unc = _summarize_behavioral_uncertainty(
        np.array(unc_err, dtype=np.float64),
        np.array(unc_sm, dtype=np.float64),
        np.array(unc_mg, dtype=np.float64),
        np.array(unc_m1, dtype=np.float64) if len(unc_m1) == len(unc_err) and len(unc_m1) > 0 else None,
    )
    beh_unc_by_hor = {
        hor: _summarize_behavioral_uncertainty(
            np.array(he, dtype=np.float64),
            np.array(hs, dtype=np.float64),
            np.array(hmg, dtype=np.float64),
            np.array(hm1, dtype=np.float64) if len(hm1) == len(he) and len(hm1) > 0 else None,
        )
        for hor, (he, hs, hmg, hm1) in sorted(unc_by_hor.items())
    }

    return {
        "k_outer": k_outer,
        "k_inner": k_inner,
        "overall": agg(all_rows),
        "by_horizon": {h: agg(rs) for h, rs in sorted(by_hor.items())},
        "by_family": {f: agg(rs) for f, rs in sorted(by_fam.items())},
        "per_root": per_root,
        "behavioral_uncertainty": beh_unc,
        "behavioral_uncertainty_by_horizon": beh_unc_by_hor,
    }


@torch.no_grad()
def run_depth_shift_v2(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    decision_triples: list[V2CounterfactualTriple],
    state_triples: list[V2CounterfactualTriple],
    retention_batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
    *,
    outer_depths: tuple[int, ...] = (1, 2, 3, 4),
    inner_depths: tuple[int, ...] = (1, 2, 3),
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate frozen weights under outer/inner depth shifts on retention AND behavioral axes."""
    family = model.arm_spec.family

    def eval_point(k_out: int, k_in: int) -> dict[str, Any]:
        ret = score_token_batches_likelihood(model, retention_batches, device, k_outer=k_out, k_inner=k_in)
        dec = score_v2_triples_batched(
            model, enc, decision_triples, device, k_outer=k_out, k_inner=k_in, batch_size=batch_size, collect_m1=False
        )
        st = score_v2_triples_batched(
            model, enc, state_triples, device, k_outer=k_out, k_inner=k_in, batch_size=batch_size, collect_m1=False
        )
        st_in = st["by_horizon"].get("in_horizon", {})
        st_ood = st["by_horizon"].get("beyond_horizon", {})
        return {
            "total_visits": len(get_arm_order(model.arm, k_outer=k_out, k_inner=k_in)),
            "retention_nats_per_byte": ret["nats_per_byte"],
            "retention_nll_nats": ret["nll_nats"],
            "decision_strict_triple_acc": dec["overall"].get("strict_triple_acc"),
            "decision_mean_fc_acc": dec["overall"].get("mean_fc_acc"),
            "state_in_strict_triple_acc": st_in.get("strict_triple_acc"),
            "state_in_mean_fc_acc": st_in.get("mean_fc_acc"),
            "state_beyond_strict_triple_acc": st_ood.get("strict_triple_acc"),
            "state_beyond_mean_fc_acc": st_ood.get("mean_fc_acc"),
            "state_beyond_answer_nll": st_ood.get("answer_only_nll"),
            "_per_root_beyond_fc": {r: v["beyond_horizon_fc"] for r, v in st["per_root"].items()},
            "_per_root_beyond_strict": {r: v["beyond_horizon_strict"] for r, v in st["per_root"].items()},
        }

    outer_sweep: dict[str, Any] = {}
    outer_per_root: dict[int, dict[str, Any]] = {}
    for k_out in outer_depths:
        pt = eval_point(k_out, NOMINAL_K_INNER)
        outer_per_root[k_out] = {
            "beyond_fc": pt.pop("_per_root_beyond_fc"),
            "beyond_strict": pt.pop("_per_root_beyond_strict"),
        }
        outer_sweep[f"k_outer_{k_out}"] = pt

    inner_sweep: dict[str, Any] = {}
    if family in ("flat_matched", "nested"):
        for k_in in inner_depths:
            pt = eval_point(NOMINAL_K_OUTER, k_in)
            pt.pop("_per_root_beyond_fc", None)
            pt.pop("_per_root_beyond_strict", None)
            inner_sweep[f"k_inner_{k_in}"] = pt

    k2 = outer_sweep.get("k_outer_2", {})
    k3 = outer_sweep.get("k_outer_3", {})
    k4 = outer_sweep.get("k_outer_4", {})
    extrap: dict[str, Any] = {}
    for tag, kt in (("k3_minus_k2", k3), ("k4_minus_k2", k4)):
        if k2 and kt:
            for key in (
                "retention_nats_per_byte",
                "decision_strict_triple_acc",
                "decision_mean_fc_acc",
                "state_in_mean_fc_acc",
                "state_beyond_mean_fc_acc",
                "state_beyond_strict_triple_acc",
                "state_beyond_answer_nll",
            ):
                if k2.get(key) is not None and kt.get(key) is not None:
                    extrap[f"{key}_{tag}"] = round(float(kt[key]) - float(k2[key]), 6)

    per_root_k3_m_k2_beyond_fc: dict[str, float] = {}
    if 2 in outer_per_root and 3 in outer_per_root:
        r2 = outer_per_root[2]["beyond_fc"]
        r3 = outer_per_root[3]["beyond_fc"]
        for r in sorted(r2.keys() & r3.keys()):
            if r2[r] is not None and r3[r] is not None:
                per_root_k3_m_k2_beyond_fc[r] = round(float(r3[r]) - float(r2[r]), 6)

    return {
        "outer_sweep": outer_sweep,
        "inner_sweep": inner_sweep,
        "depth_extrapolation_deltas": extrap,
        "per_root_k3_minus_k2_beyond_fc": per_root_k3_m_k2_beyond_fc,
    }


def serialize_v2_triples(triples: list[V2CounterfactualTriple]) -> list[dict[str, Any]]:
    return [asdict(t) for t in triples]
