"""Six-axis evaluation suite for the Nested Meta-Coda 100M Tournament (no composite score).

Disjoint cohort seed namespace (zero overlap with BPD #438 [43001..44128],
BG-NESTED-PREREG-01 [50901..56064], ARG-03-N, NC09/FC05, AMM-03..09R1, DataOrc, Distillfall):
  - nmc_smoke:          [60901, 60908]  (8 roots, engineering smoke only)
  - nmc_fit_atlas:      [61001, 61096]  (96 roots, SFT training + BPD atlas fitting ONLY)
  - nmc_dev_pilot:      [62001, 62096]  (96 independent roots, EvalMath preflight + sham calibration)
  - nmc_confirm_sealed: [64001, 64128]  (128 independent roots, SEALED until EvalMath preflight passes)

Evaluated axes (all reported separately):
  1. Developmental reasoning: BLiMP/EWoK minimal pairs + 2-action counterfactual dev-gb triples.
  2. Counterfactual state tracking (grounded in "Beyond the Training Horizon", arXiv:2609.33144):
       - fsm_s3: non-abelian S3 permutation composition (in-horizon L in {2,3}; beyond-horizon L in {5,6})
       - kg_traversal: multi-hop knowledge-graph traversal (in-horizon L in {2,3}; beyond-horizon L in {4,5})
       - poly_iter: modular affine/polynomial state iteration mod 7 (in-horizon L in {2,3}; beyond-horizon L in {5,6})
       - belief_swap: entity-box binding swap & counterfactual evidence reversal
     Every item is a strict triple (clean, counterfactual flip, matched no-op) scored for
     forced-choice accuracy, strict triple accuracy, greedy exact answer, and held-out answer-only NLL.
  3. Held-out answer likelihood & pretraining retention (UTF-8 nats/byte & answer-only NLL).
  4. Post-SFT improvement (delta = post - pre) & retention delta.
  5. Depth-shift checks across outer loops k_outer in {1, 2, 3, 4} and inner loops k_inner in {1, 2, 3}
     on BOTH held-out nats/B AND beyond-horizon counterfactual state tracking.
  6. Explicit observable M1 meta-coda calibration (progress r/MAE, uncertainty r/MAE, error AUROC/Brier/ECE)
     + read-only Floodgates spectral/cross-visit observer.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from lsa_schedules import (
    NOMINAL_K_INNER,
    NOMINAL_K_OUTER,
    get_arm_order,
    get_arm_spec,
    metacoda_visit_indices,
    nested_cycle_boundaries,
)
from model_nested import SharedCoreNestedLM
from supervision_bpd import ReadOnlyFloodgatesObserver, _compute_cycle_targets_detached

SPLIT_RANGES: dict[str, tuple[int, int]] = {
    "nmc_smoke": (60901, 60908),
    "nmc_fit_atlas": (61001, 61096),
    "nmc_dev_pilot": (62001, 62096),
    "nmc_confirm_sealed": (64001, 64128),
}
SEALED_SPLITS: frozenset[str] = frozenset({"nmc_confirm_sealed"})

# Exact non-abelian S3 permutation group on 3 items (6 canonical states 0..5).
# States represent permutations of (a,b,c):
#   0:(0,1,2), 1:(1,2,0), 2:(2,0,1), 3:(1,0,2), 4:(2,1,0), 5:(0,2,1)
# Ops:
#   R = cyclic shift (0->1->2->0), S = swap first two positions, T = swap last two positions
_S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 2, 0),
    (2, 0, 1),
    (1, 0, 2),
    (2, 1, 0),
    (0, 2, 1),
)
_S3_IDX = {p: i for i, p in enumerate(_S3_PERMS)}


def _s3_apply(state: int, op: str) -> int:
    a, b, c = _S3_PERMS[state]
    if op == "R":
        nxt = (b, c, a)
    elif op == "S":
        nxt = (b, a, c)
    elif op == "T":
        nxt = (a, c, b)
    else:
        raise ValueError(f"unknown S3 op {op!r}")
    return _S3_IDX[nxt]


def _s3_eval(init_state: int, ops: list[str]) -> int:
    s = init_state
    for op in ops:
        s = _s3_apply(s, op)
    return s


@dataclass(frozen=True)
class CounterfactualTriple:
    item_id: str
    root_seed: int
    split: str
    axis: str  # dev_reasoning | state_tracking
    family: str  # dev_gb_* | fsm_s3 | kg_traversal | poly_iter | belief_swap
    horizon: str  # in_horizon | beyond_horizon | single_step
    chain_len: int
    prompt_clean: str
    gold_clean: str
    prompt_flip: str
    gold_flip: str
    prompt_noop: str
    gold_noop: str
    candidates: tuple[str, ...]


@dataclass(frozen=True)
class MinimalPairItem:
    item_id: str
    root_seed: int
    split: str
    benchmark: str  # blimp | ewok
    subset: str
    context: str
    good: str
    bad: str


def _assert_split_access(split: str, *, allow_sealed: bool = False) -> tuple[int, int]:
    if split not in SPLIT_RANGES:
        raise ValueError(f"Unknown split {split!r}; expected one of {tuple(SPLIT_RANGES)}")
    if split in SEALED_SPLITS and not allow_sealed:
        raise PermissionError(
            f"Split {split!r} is SEALED. Complete EvalMath preflight.py --report --strict on "
            "nmc_dev_pilot first and pass allow_sealed=True only for once-only confirmation."
        )
    return SPLIT_RANGES[split]


def _fmt_2act(context: str, act_a: str, act_b: str) -> str:
    return (
        f"Situation: {context}\n"
        f"Action A: {act_a}\n"
        f"Action B: {act_b}\n"
        "Best action:"
    )


def generate_dev_reasoning_triples(
    split: str,
    *,
    allow_sealed: bool = False,
    max_roots: int | None = None,
) -> list[CounterfactualTriple]:
    """Generate root-indexed 2-action counterfactual developmental GoblinBench triples."""
    lo, hi = _assert_split_access(split, allow_sealed=allow_sealed)
    seeds = list(range(lo, hi + 1))
    if max_roots is not None:
        seeds = seeds[:max_roots]

    out: list[CounterfactualTriple] = []
    tags_1 = ("cobalt", "amber", "ochre", "slate", "cedar", "birch")
    tags_2 = ("nickel", "quartz", "copper", "pewter", "granite", "basalt")

    for seed in seeds:
        rng = random.Random(seed * 7331 + 13)
        t1, t2 = rng.choice(tags_1), rng.choice(tags_2)

        # 1. Evidence staleness / retraction reversal
        d1, d2 = rng.randint(1, 4), rng.randint(8, 19)
        out.append(CounterfactualTriple(
            item_id=f"devgb-stale-{seed}",
            root_seed=seed,
            split=split,
            axis="dev_reasoning",
            family="dev_gb_evidence_reversal",
            horizon="single_step",
            chain_len=1,
            prompt_clean=_fmt_2act(
                f"Memo Alpha is {d1} days old and valid. Memo Beta is {d2} days old and valid. Tag {t1}. Pick newest valid memo.",
                "Use Memo Alpha",
                "Use Memo Beta",
            ),
            gold_clean=" A",
            prompt_flip=_fmt_2act(
                f"Memo Alpha is {d1} days old and retracted. Memo Beta is {d2} days old and valid. Tag {t1}. Pick newest valid memo.",
                "Use Memo Alpha",
                "Use Memo Beta",
            ),
            gold_flip=" B",
            prompt_noop=_fmt_2act(
                f"Memo Alpha is {d1} days old and valid. Memo Beta is {d2} days old and valid. Tag {t2}. Pick newest valid memo.",
                "Use Memo Alpha",
                "Use Memo Beta",
            ),
            gold_noop=" A",
            candidates=(" A", " B"),
        ))

        # 2. Resource budget feasibility reversal
        need_a = rng.randint(4, 8)
        need_b = need_a + rng.randint(4, 7)
        cap_hi = need_b + 2
        cap_lo = need_a + 1
        out.append(CounterfactualTriple(
            item_id=f"devgb-cap-{seed}",
            root_seed=seed,
            split=split,
            axis="dev_reasoning",
            family="dev_gb_cap_reversal",
            horizon="single_step",
            chain_len=1,
            prompt_clean=_fmt_2act(
                f"Limit is {cap_hi} GB. Job A uses {need_a} GB (value 3). Job B uses {need_b} GB (value 8). Rack {t1}. Pick best feasible job.",
                "Run Job A",
                "Run Job B",
            ),
            gold_clean=" B",
            prompt_flip=_fmt_2act(
                f"Limit is {cap_lo} GB. Job A uses {need_a} GB (value 3). Job B uses {need_b} GB (value 8). Rack {t1}. Pick best feasible job.",
                "Run Job A",
                "Run Job B",
            ),
            gold_flip=" A",
            prompt_noop=_fmt_2act(
                f"Limit is {cap_hi} GB. Job A uses {need_a} GB (value 3). Job B uses {need_b} GB (value 8). Rack {t2}. Pick best feasible job.",
                "Run Job A",
                "Run Job B",
            ),
            gold_noop=" B",
            candidates=(" A", " B"),
        ))

    return out


def generate_minimal_pairs(
    split: str,
    *,
    allow_sealed: bool = False,
    max_roots: int | None = None,
    external_blimp_ewok_json: Path | None = None,
) -> list[MinimalPairItem]:
    """Generate root-indexed BLiMP/EWoK-style minimal pairs (or load external public pairs)."""
    lo, hi = _assert_split_access(split, allow_sealed=allow_sealed)
    seeds = list(range(lo, hi + 1))
    if max_roots is not None:
        seeds = seeds[:max_roots]

    if external_blimp_ewok_json is not None and external_blimp_ewok_json.is_file():
        raw = json.loads(external_blimp_ewok_json.read_text(encoding="utf-8"))
        out: list[MinimalPairItem] = []
        blimp = raw.get("blimp", [])
        ewok = raw.get("ewok", [])
        # Deterministically assign external items to roots in this split (offset by split hash)
        split_off = 0 if split == "nmc_dev_pilot" else (len(blimp) // 2 if split == "nmc_confirm_sealed" else 0)
        objects = ("glass", "brick", "feather", "hammer", "candle", "bucket")
        for i, seed in enumerate(seeds):
            if blimp:
                r = blimp[(split_off + i) % len(blimp)]
                out.append(MinimalPairItem(
                    item_id=f"ext-blimp-{seed}",
                    root_seed=seed,
                    split=split,
                    benchmark="blimp",
                    subset=str(r.get("subset", "blimp")),
                    context="",
                    good=str(r["good"]),
                    bad=str(r["bad"]),
                ))
            if ewok:
                r = ewok[(split_off + i) % len(ewok)]
                out.append(MinimalPairItem(
                    item_id=f"ext-ewok-{seed}",
                    root_seed=seed,
                    split=split,
                    benchmark="ewok",
                    subset=str(r.get("domain", "ewok")),
                    context=str(r["context"]).rstrip() + " ",
                    good=str(r["good"]),
                    bad=str(r["bad"]),
                ))
            else:
                rng = random.Random(seed * 4099 + 29)
                obj = rng.choice(objects)
                heavy = obj in ("brick", "hammer", "bucket")
                ctx = f"Maya dropped the {obj} into the deep water. "
                g_sem, b_sem = (
                    (f"The {obj} sank quickly.", f"The {obj} floated upward.")
                    if heavy
                    else (f"The {obj} drifted lightly.", f"The {obj} crushed the steel floor.")
                )
                out.append(MinimalPairItem(
                    item_id=f"syn-ewok-{seed}",
                    root_seed=seed,
                    split=split,
                    benchmark="ewok",
                    subset="physical_properties",
                    context=ctx,
                    good=g_sem,
                    bad=b_sem,
                ))
        return out

    # Self-contained deterministic root-indexed minimal pairs (offline / CI fallback)
    sing_nouns = ("analyst", "engineer", "doctor", "pilot", "chemist", "baker", "painter", "librarian")
    plur_nouns = ("analysts", "engineers", "doctors", "pilots", "chemists", "bakers", "painters", "librarians")
    distractors = ("near the old bridge", "by the quiet river", "behind the tall gate", "inside the brick hall")
    objects = ("glass", "brick", "feather", "hammer", "candle", "bucket")
    out = []
    for seed in seeds:
        rng = random.Random(seed * 4099 + 29)
        idx = rng.randrange(len(sing_nouns))
        dist = rng.choice(distractors)
        use_plural = rng.random() < 0.5
        if use_plural:
            good = f"The {plur_nouns[idx]} {dist} were reviewing the chart."
            bad = f"The {plur_nouns[idx]} {dist} was reviewing the chart."
        else:
            good = f"The {sing_nouns[idx]} {dist} was reviewing the chart."
            bad = f"The {sing_nouns[idx]} {dist} were reviewing the chart."
        out.append(MinimalPairItem(
            item_id=f"syn-blimp-{seed}",
            root_seed=seed,
            split=split,
            benchmark="blimp",
            subset="subject_verb_distractor",
            context="",
            good=good,
            bad=bad,
        ))

        obj = rng.choice(objects)
        heavy = obj in ("brick", "hammer", "bucket")
        ctx = f"Maya dropped the {obj} into the deep water. "
        if heavy:
            g_sem, b_sem = f"The {obj} sank quickly.", f"The {obj} floated upward."
        else:
            g_sem, b_sem = f"The {obj} drifted lightly.", f"The {obj} crushed the steel floor."
        out.append(MinimalPairItem(
            item_id=f"syn-ewok-{seed}",
            root_seed=seed,
            split=split,
            benchmark="ewok",
            subset="physical_properties",
            context=ctx,
            good=g_sem,
            bad=b_sem,
        ))
    return out


def _make_fsm_s3_triple(rng: random.Random, seed: int, split: str, length: int, horizon: str) -> CounterfactualTriple:
    ops_pool = ("R", "S", "T")
    init_s = rng.randrange(6)
    ops = [rng.choice(ops_pool) for _ in range(length)]
    gold_c = _s3_eval(init_s, ops)

    # Counterfactual: mutate one middle operation so final state MUST change
    mid = length // 2
    ops_flip = list(ops)
    alt_ops = [op for op in ops_pool if op != ops[mid]]
    rng.shuffle(alt_ops)
    for alt in alt_ops:
        ops_flip[mid] = alt
        if _s3_eval(init_s, ops_flip) != gold_c:
            break
    gold_f = _s3_eval(init_s, ops_flip)
    assert gold_f != gold_c

    tag1, tag2 = rng.choice(("L1", "L2", "L3")), rng.choice(("L4", "L5", "L6"))

    def fmt(op_seq: list[str], tag: str) -> str:
        return f"S3 state machine (0..5). Tag {tag}. Start={init_s}. Ops={' '.join(op_seq)}. Final state:"

    return CounterfactualTriple(
        item_id=f"fsm-s3-{horizon}-L{length}-{seed}",
        root_seed=seed,
        split=split,
        axis="state_tracking",
        family="fsm_s3",
        horizon=horizon,
        chain_len=length,
        prompt_clean=fmt(ops, tag1),
        gold_clean=f" {gold_c}",
        prompt_flip=fmt(ops_flip, tag1),
        gold_flip=f" {gold_f}",
        prompt_noop=fmt(ops, tag2),
        gold_noop=f" {gold_c}",
        candidates=tuple(f" {k}" for k in range(6)),
    )


def _make_kg_traversal_triple(rng: random.Random, seed: int, split: str, hops: int, horizon: str) -> CounterfactualTriple:
    """Multi-hop knowledge-graph traversal (arXiv:2609.33144) with mid-chain edge rewire counterfactual."""
    nodes = [f"N{i}" for i in range(6)]
    rels = ("east", "west")
    # Build deterministic bijection per relation (guaranteed valid traversal for any length)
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

    # Counterfactual: rewire the edge traversed at step mid so final destination strictly changes
    mid = hops // 2
    u_mid = traj_c[mid]
    r_mid = path_rels[mid]
    orig_v = edges[r_mid][u_mid]
    edges_flip = {"east": list(edges["east"]), "west": list(edges["west"])}
    candidates_v = [v for v in range(6) if v != orig_v]
    rng.shuffle(candidates_v)
    gold_f = gold_c
    for cand_v in candidates_v:
        edges_flip[r_mid][u_mid] = cand_v
        cand_end = walk(edges_flip)[-1]
        if cand_end != gold_c:
            gold_f = cand_end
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

    return CounterfactualTriple(
        item_id=f"kg-hop-{horizon}-L{hops}-{seed}",
        root_seed=seed,
        split=split,
        axis="state_tracking",
        family="kg_traversal",
        horizon=horizon,
        chain_len=hops,
        prompt_clean=fmt(edges, tag1),
        gold_clean=f" {nodes[gold_c]}",
        prompt_flip=fmt(edges_flip, tag1),
        gold_flip=f" {nodes[gold_f]}",
        prompt_noop=fmt(edges, tag2),
        gold_noop=f" {nodes[gold_c]}",
        candidates=tuple(f" {n}" for n in nodes),
    )


def _make_poly_iter_triple(rng: random.Random, seed: int, split: str, steps: int, horizon: str) -> CounterfactualTriple:
    """Modular affine/polynomial iteration x <- (a*x + b) mod 7 (arXiv:2609.33144)."""
    mod = 7
    x0 = rng.randrange(mod)
    # Use invertible multipliers mod 7 (1..6) so any single-step change propagates cleanly
    rules = [(rng.randint(1, 6), rng.randint(0, 6)) for _ in range(steps)]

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
        r_txt = "; ".join(f"x=({a}*x+{b})%7" for a, b in rlist)
        return f"Iter mod 7 ({tag}). Init x={x0}. Steps: {r_txt}. Final x:"

    return CounterfactualTriple(
        item_id=f"poly-iter-{horizon}-L{steps}-{seed}",
        root_seed=seed,
        split=split,
        axis="state_tracking",
        family="poly_iter",
        horizon=horizon,
        chain_len=steps,
        prompt_clean=fmt(rules, tag1),
        gold_clean=f" {gold_c}",
        prompt_flip=fmt(rules_flip, tag1),
        gold_flip=f" {gold_f}",
        prompt_noop=fmt(rules, tag2),
        gold_noop=f" {gold_c}",
        candidates=tuple(f" {k}" for k in range(mod)),
    )


def _make_belief_swap_triple(rng: random.Random, seed: int, split: str, swaps: int, horizon: str) -> CounterfactualTriple:
    """Entity binding-swap + evidence-retraction counterfactual state tracking."""
    names = ("Anna", "Ben", "Cara", "Dan")
    items = ("red", "blue", "green", "gold")
    assign = list(items)
    rng.shuffle(assign)
    init_assign = list(assign)
    ops: list[tuple[int, int]] = []
    for _ in range(swaps):
        i, j = rng.sample(range(4), 2)
        ops.append((i, j))

    def eval_swaps(op_seq: list[tuple[int, int]]) -> list[str]:
        cur = list(init_assign)
        for i, j in op_seq:
            cur[i], cur[j] = cur[j], cur[i]
        return cur

    query_idx = rng.randrange(4)
    final_c = eval_swaps(ops)
    gold_c = final_c[query_idx]

    # Counterfactual: append/modify a swap involving query_idx so final item strictly changes
    other_idx = (query_idx + 1) % 4
    ops_flip = list(ops)
    # Replace the last swap with a guaranteed change to query_idx's holder
    final_before_last = eval_swaps(ops[:-1])
    for cand_j in range(4):
        if cand_j != query_idx:
            cand_seq = ops[:-1] + [(query_idx, cand_j)]
            if eval_swaps(cand_seq)[query_idx] != gold_c:
                ops_flip = cand_seq
                break
    else:
        ops_flip = ops + [(query_idx, other_idx)]
    gold_f = eval_swaps(ops_flip)[query_idx]
    assert gold_f != gold_c

    tag1, tag2 = rng.choice(("Room A", "Room B")), rng.choice(("Room C", "Room D"))

    def fmt(op_seq: list[tuple[int, int]], tag: str) -> str:
        init_txt = ", ".join(f"{names[i]}={init_assign[i]}" for i in range(4))
        ev_txt = "; ".join(f"swap({names[i]},{names[j]})" for i, j in op_seq)
        return f"Boxes ({tag}): {init_txt}. Events: {ev_txt}. What does {names[query_idx]} hold? Answer:"

    return CounterfactualTriple(
        item_id=f"belief-swap-{horizon}-L{swaps}-{seed}",
        root_seed=seed,
        split=split,
        axis="state_tracking",
        family="belief_swap",
        horizon=horizon,
        chain_len=swaps,
        prompt_clean=fmt(ops, tag1),
        gold_clean=f" {gold_c}",
        prompt_flip=fmt(ops_flip, tag1),
        gold_flip=f" {gold_f}",
        prompt_noop=fmt(ops, tag2),
        gold_noop=f" {gold_c}",
        candidates=tuple(f" {x}" for x in items),
    )


def generate_state_tracking_triples(
    split: str,
    *,
    allow_sealed: bool = False,
    max_roots: int | None = None,
    include_beyond_horizon: bool = True,
) -> list[CounterfactualTriple]:
    """Generate root-indexed in-horizon AND beyond-horizon counterfactual state-tracking triples.

    In-horizon lengths: L in {2, 3}.
    Beyond-horizon lengths: L in {5, 6} (fsm_s3, poly_iter, belief_swap) and {4, 5} (kg_traversal).
    Training/SFT strictly uses `include_beyond_horizon=False` on `nmc_fit_atlas` so beyond-horizon
    evaluation genuinely measures length generalization beyond the training horizon!
    """
    lo, hi = _assert_split_access(split, allow_sealed=allow_sealed)
    seeds = list(range(lo, hi + 1))
    if max_roots is not None:
        seeds = seeds[:max_roots]

    out: list[CounterfactualTriple] = []
    for seed in seeds:
        rng = random.Random(seed * 9137 + 41)
        l_in = rng.choice((2, 3))
        out.append(_make_fsm_s3_triple(rng, seed, split, l_in, "in_horizon"))
        out.append(_make_kg_traversal_triple(rng, seed, split, l_in, "in_horizon"))
        out.append(_make_poly_iter_triple(rng, seed, split, l_in, "in_horizon"))
        out.append(_make_belief_swap_triple(rng, seed, split, l_in, "in_horizon"))

        if include_beyond_horizon:
            l_ood = rng.choice((5, 6))
            l_ood_kg = rng.choice((4, 5))
            out.append(_make_fsm_s3_triple(rng, seed, split, l_ood, "beyond_horizon"))
            out.append(_make_kg_traversal_triple(rng, seed, split, l_ood_kg, "beyond_horizon"))
            out.append(_make_poly_iter_triple(rng, seed, split, l_ood, "beyond_horizon"))
            out.append(_make_belief_swap_triple(rng, seed, split, l_ood, "beyond_horizon"))
    return out


# ---------- Tokenizer Adapter (supports SmolLM2 tokenizer.json OR byte-level 256 vocab) ----------

@dataclass
class TextEncoder:
    name: str
    vocab_size: int
    encode_fn: Callable[[str], list[int]]
    decode_fn: Callable[[list[int]], str]
    tokenizer_sha256: str

    def encode(self, text: str) -> list[int]:
        return self.encode_fn(text)

    def decode(self, ids: list[int]) -> str:
        return self.decode_fn(ids)


def build_text_encoder(tokenizer_path: Path | None = None) -> TextEncoder:
    if tokenizer_path is None:
        return TextEncoder(
            name="utf8_bytes_256",
            vocab_size=256,
            encode_fn=lambda s: list(s.encode("utf-8")),
            decode_fn=lambda ids: bytes(int(i) % 256 for i in ids).decode("utf-8", errors="replace"),
            tokenizer_sha256="utf8_bytes_256_builtin",
        )
    import hashlib
    from tokenizers import Tokenizer

    raw = tokenizer_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.encode_special_tokens = True
    return TextEncoder(
        name=tokenizer_path.name,
        vocab_size=int(tok.get_vocab_size()),
        encode_fn=lambda s: list(tok.encode(s, add_special_tokens=False).ids),
        decode_fn=lambda ids: tok.decode(ids, skip_special_tokens=False),
        tokenizer_sha256=sha,
    )


# ---------- Core GPU/CPU Scoring Primitives ----------

@torch.no_grad()
def _completion_nll_sum_and_len(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    prompt: str,
    completion: str,
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> tuple[float, int, int]:
    """Return (sum_nll_nats, n_tokens, utf8_bytes) for `completion` conditioned on `prompt`."""
    c_ids = enc.encode(completion)
    c_bytes = max(1, len(completion.encode("utf-8")))
    if prompt:
        p_ids = enc.encode(prompt)
        if not c_ids or not p_ids:
            return 0.0, 0, c_bytes
        full = (p_ids + c_ids)[-model.preset.max_position_embeddings:]
        c_len = min(len(c_ids), len(full) - 1)
        p_len = len(full) - c_len
        inp = torch.tensor(full, dtype=torch.long, device=device)[None]
        lg, _ = model(inp, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False)
        sl = lg[0, p_len - 1:-1, :].float()
        st = inp[0, p_len:]
        nll_sum = float(F.cross_entropy(sl, st, reduction="sum").detach().cpu())
        return nll_sum, c_len, c_bytes
    if len(c_ids) < 2:
        return 0.0, 0, c_bytes
    full = c_ids[-model.preset.max_position_embeddings:]
    inp = torch.tensor(full, dtype=torch.long, device=device)[None]
    lg, _ = model(inp, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False)
    nll_sum = float(F.cross_entropy(lg[0, :-1, :].float(), inp[0, 1:], reduction="sum").detach().cpu())
    return nll_sum, len(full) - 1, c_bytes


@torch.no_grad()
def _greedy_short_match(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    prompt: str,
    gold: str,
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> int:
    p_ids = enc.encode(prompt)
    g_ids = enc.encode(gold)
    if not p_ids or not g_ids:
        return 0
    max_steps = len(g_ids)
    cur = torch.tensor(p_ids[-(model.preset.max_position_embeddings - max_steps):], dtype=torch.long, device=device)[None]
    gen: list[int] = []
    for _ in range(max_steps):
        lg, _ = model(cur, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False)
        nxt = lg[:, -1, :].argmax(dim=-1)
        gen.append(int(nxt.item()))
        cur = torch.cat([cur, nxt[:, None]], dim=1)
    return 1 if gen == g_ids else 0


@torch.no_grad()
def _score_candidates_batched(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    prompt: str,
    candidates: tuple[str, ...],
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> list[float]:
    """Compute exact mean token NLL for every candidate completion on `prompt` in ONE batched forward pass."""
    p_ids = enc.encode(prompt)
    cand_ids = [enc.encode(c) for c in candidates]
    if not p_ids or any(not c for c in cand_ids):
        return [0.0 for _ in candidates]

    max_pos = model.preset.max_position_embeddings
    use_amp = device.type == "cuda"
    # Fast exact path: when all candidates are single tokens, ONE prompt forward scores all K candidates!
    if all(len(c) == 1 for c in cand_ids):
        p_trunc = p_ids[-max_pos:]
        inp = torch.tensor(p_trunc, dtype=torch.long, device=device)[None]
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg, _ = model(inp, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False)
        log_probs = F.log_softmax(lg[0, -1, :].float(), dim=-1)
        return [float(-log_probs[c[0]].item()) for c in cand_ids]

    # General exact path: batch all K candidate sequences into a single forward pass!
    seqs: list[list[int]] = []
    c_lens: list[int] = []
    for c in cand_ids:
        full = (p_ids + c)[-max_pos:]
        cl = min(len(c), len(full) - 1)
        seqs.append(full)
        c_lens.append(cl)
    max_len = max(len(s) for s in seqs)
    batch = torch.zeros((len(seqs), max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        batch[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        lg, _ = model(batch, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False)
    out_nlls: list[float] = []
    for i, (s, cl) in enumerate(zip(seqs, c_lens)):
        p_len = len(s) - cl
        sl = lg[i, p_len - 1: len(s) - 1, :].float()
        st = batch[i, p_len: len(s)]
        out_nlls.append(float(F.cross_entropy(sl, st, reduction="mean").detach().cpu()))
    return out_nlls


@torch.no_grad()
def score_counterfactual_triples(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    triples: list[CounterfactualTriple],
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
    do_greedy: bool = True,
) -> dict[str, Any]:
    """Score counterfactual triples returning overall, by-family, by-horizon, and exact per-root arrays."""
    model.eval()
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_hor: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    all_rows: list[dict[str, Any]] = []

    for tr in triples:
        def eval_case(prompt: str, gold: str) -> tuple[int, float, float, int]:
            c_nlls = _score_candidates_batched(
                model, enc, prompt, tr.candidates, device, k_outer=k_outer, k_inner=k_inner
            )
            g_idx = tr.candidates.index(gold)
            g_nll = c_nlls[g_idx]
            w_nlls = [v for i, v in enumerate(c_nlls) if i != g_idx]
            fc_ok = 1 if int(np.argmin(c_nlls)) == g_idx else 0
            margin = float(np.mean(w_nlls) - g_nll)
            greedy_ok = (
                _greedy_short_match(model, enc, prompt, gold, device, k_outer=k_outer, k_inner=k_inner)
                if do_greedy
                else 0
            )
            return fc_ok, g_nll, margin, greedy_ok

        c_fc, c_nll, c_mg, c_gr = eval_case(tr.prompt_clean, tr.gold_clean)
        f_fc, f_nll, f_mg, f_gr = eval_case(tr.prompt_flip, tr.gold_flip)
        n_fc, n_nll, n_mg, _ = eval_case(tr.prompt_noop, tr.gold_noop)

        row = {
            "item_id": tr.item_id,
            "root_seed": tr.root_seed,
            "family": tr.family,
            "horizon": tr.horizon,
            "clean_fc": c_fc,
            "flip_fc": f_fc,
            "noop_fc": n_fc,
            "reversal_both": int(c_fc and f_fc),
            "strict_triple": int(c_fc and f_fc and n_fc),
            "mean_fc": (c_fc + f_fc + n_fc) / 3.0,
            "exact_greedy": 0.5 * (c_gr + f_gr),
            "answer_only_nll": 0.5 * (c_nll + f_nll),
            "pref_margin": 0.5 * (c_mg + f_mg),
        }
        all_rows.append(row)
        by_fam[tr.family].append(row)
        by_hor[tr.horizon].append(row)
        by_root[tr.root_seed].append(row)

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
            "beyond_horizon_strict": (
                round(float(np.mean([r["strict_triple"] for r in rows if r["horizon"] == "beyond_horizon"])), 6)
                if any(r["horizon"] == "beyond_horizon" for r in rows)
                else None
            ),
        }
        for root, rows in sorted(by_root.items())
    }

    return {
        "k_outer": k_outer,
        "k_inner": k_inner,
        "overall": agg(all_rows),
        "by_horizon": {h: agg(rs) for h, rs in sorted(by_hor.items())},
        "by_family": {f: agg(rs) for f, rs in sorted(by_fam.items())},
        "per_root": per_root,
    }


@torch.no_grad()
def score_minimal_pairs(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    pairs: list[MinimalPairItem],
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> dict[str, Any]:
    model.eval()
    by_bench: dict[str, list[tuple[int, float]]] = defaultdict(list)
    by_root: dict[int, list[int]] = defaultdict(list)
    for p in pairs:
        sg, ng, _ = _completion_nll_sum_and_len(model, enc, p.context, p.good, device, k_outer=k_outer, k_inner=k_inner)
        sb, nb, _ = _completion_nll_sum_and_len(model, enc, p.context, p.bad, device, k_outer=k_outer, k_inner=k_inner)
        mg = (sb / max(1, nb)) - (sg / max(1, ng))
        ok = 1 if mg > 0.0 else 0
        by_bench[p.benchmark].append((ok, mg))
        by_root[p.root_seed].append(ok)

    out: dict[str, Any] = {}
    for bench, vs in sorted(by_bench.items()):
        out[bench] = {
            "n_pairs": len(vs),
            "acc": round(float(np.mean([x[0] for x in vs])), 5),
            "margin_nats": round(float(np.mean([x[1] for x in vs])), 5),
        }
    all_ok = [x[0] for vs in by_bench.values() for x in vs]
    out["combined_acc"] = round(float(np.mean(all_ok)), 5) if all_ok else None
    out["per_root_acc"] = {str(r): round(float(np.mean(vs)), 6) for r, vs in sorted(by_root.items())}
    return out


@torch.no_grad()
def score_token_batches_likelihood(
    model: SharedCoreNestedLM,
    batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> dict[str, Any]:
    """Evaluate exact masked NLL and UTF-8 nats/byte across pre-tokenized held-out batches.

    Each batch tuple is (input_ids [B, T], targets [B, T], utf8_target_bytes: int).
    """
    model.eval()
    use_amp = device.type == "cuda"
    tot_loss = 0.0
    tot_tok = 0
    tot_bytes = 0
    for ids, tgt, n_bytes in batches:
        ids = ids.to(device)
        tgt = tgt.to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg, _ = model(ids, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False)
        flat_t = tgt.reshape(-1)
        mask = flat_t != -100
        if not bool(mask.any()):
            continue
        lsum = F.cross_entropy(lg.reshape(-1, lg.shape[-1])[mask].float(), flat_t[mask], reduction="sum")
        tot_loss += float(lsum.detach().cpu())
        tot_tok += int(mask.sum().item())
        tot_bytes += int(n_bytes)
    mean_nll = tot_loss / max(1, tot_tok)
    nats_per_byte = tot_loss / max(1, tot_bytes)
    return {
        "k_outer": k_outer,
        "k_inner": k_inner,
        "total_tokens": tot_tok,
        "total_utf8_bytes": tot_bytes,
        "nll_nats": round(mean_nll, 6),
        "nats_per_byte": round(nats_per_byte, 6),
        "perplexity": round(math.exp(min(mean_nll, 20.0)), 4),
    }


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-9 or sy < 1e-9:
        return 0.0
    return round(float(np.corrcoef(x, y)[0, 1]), 5)


def _binary_auroc(probs: np.ndarray, labels: np.ndarray) -> float | None:
    pos = probs[labels > 0.5]
    neg = probs[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact rank-based AUROC (handles ties with 0.5)
    order = np.argsort(probs)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_p = probs[order]
    i = 0
    n = len(sorted_p)
    while i < n:
        j = i
        while j + 1 < n and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(ranks[labels > 0.5].sum())
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return round((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg), 5)


def _binary_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(probs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(probs[m])) - float(np.mean(labels[m])))
    return round(ece, 5)


@torch.no_grad()
def evaluate_metacoda_and_floodgates(
    model: SharedCoreNestedLM,
    batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> dict[str, Any]:
    """Read explicit M1 observable summary channels + read-only Floodgates on held-out batches."""
    model.eval()
    family = model.arm_spec.family
    order = get_arm_order(model.arm, k_outer=k_outer, k_inner=k_inner)
    fg = ReadOnlyFloodgatesObserver(model.arm, sketch_dim=64, seed=20261208)

    # Collect all visits for Floodgates (and exact cycle boundaries for nested)
    all_vis = set(range(len(order)))
    m_visits = metacoda_visit_indices(family, k_outer=k_outer, k_inner=k_inner)

    prog_pred, prog_true = [], []
    ent_pred, ent_true = [], []
    err_prob, err_true = [], []
    conv_pred, conv_true = [], []
    align_pred, align_true = [], []

    use_amp = device.type == "cuda"
    for ids, tgt, _ in batches:
        ids = ids.to(device)
        tgt = tgt.to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, cap = model(ids, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False, collect_visits=all_vis)
        if k_outer == NOMINAL_K_OUTER and k_inner == NOMINAL_K_INNER:
            fg.observe_batch(cap)

        flat_t = tgt.reshape(-1)
        valid = flat_t != -100
        if not bool(valid.any()):
            continue

        if family == "nested":
            cycles = nested_cycle_boundaries(k_outer=k_outer, k_inner=k_inner)
            cycle_targets, _, _, _ = _compute_cycle_targets_detached(
                model, logits, tgt, cap, k_outer=k_outer, k_inner=k_inner
            )
            for cyc, t_vec in zip(cycles, cycle_targets):
                hm = cap[int(cyc["m_visit"])].reshape(-1, cap[int(cyc["m_visit"])].shape[-1])[valid]
                mp = model.extract_metacoda_summary(hm).detach().cpu().numpy()
                tt = t_vec.detach().cpu().numpy()
                prog_pred.append(mp[:, 0])
                prog_true.append(tt[:, 0])
                ent_pred.append(mp[:, 2])
                ent_true.append(tt[:, 2])
                err_prob.append(1.0 / (1.0 + np.exp(-np.clip(mp[:, 3], -20.0, 20.0))))
                err_true.append(tt[:, 3])
                conv_pred.append(mp[:, 4])
                conv_true.append(tt[:, 4])
                align_pred.append(mp[:, 5])
                align_true.append(tt[:, 5])
        elif m_visits:
            # Flat matched control: still inspect M1 channels against final entropy/error for fair diagnostic!
            vocab = logits.shape[-1]
            log_v = math.log(max(2, vocab))
            zf = logits.reshape(-1, vocab)[valid].float()
            lp = F.log_softmax(zf, dim=-1)
            ent = (-(lp.exp() * lp).sum(dim=-1) / log_v).clamp(0.0, 1.0).cpu().numpy()
            err = (zf.argmax(dim=-1) != flat_t[valid]).float().cpu().numpy()
            for mv in m_visits:
                hm = cap[mv].reshape(-1, cap[mv].shape[-1])[valid]
                mp = model.extract_metacoda_summary(hm).detach().cpu().numpy()
                ent_pred.append(mp[:, 2])
                ent_true.append(ent)
                err_prob.append(1.0 / (1.0 + np.exp(-np.clip(mp[:, 3], -20.0, 20.0))))
                err_true.append(err)

    meta_report: dict[str, Any] = {"has_metacoda": bool(m_visits)}
    if err_prob:
        ep = np.concatenate(err_prob)
        et = np.concatenate(err_true)
        enp = np.concatenate(ent_pred)
        ent_t = np.concatenate(ent_true)
        meta_report.update({
            "n_observed_token_visits": int(len(ep)),
            "uncertainty_entropy_r": _pearson_r(enp, ent_t),
            "uncertainty_entropy_mae": round(float(np.mean(np.abs(enp - ent_t))), 5),
            "error_prob_brier": round(float(np.mean((ep - et) ** 2)), 5),
            "error_prob_ece": _binary_ece(ep, et),
            "error_prob_auroc": _binary_auroc(ep, et),
        })
    if prog_pred:
        pp = np.concatenate(prog_pred)
        pt = np.concatenate(prog_true)
        cp = np.concatenate(conv_pred)
        ct = np.concatenate(conv_true)
        ap = np.concatenate(align_pred)
        at = np.concatenate(align_true)
        meta_report.update({
            "progress_nll_r": _pearson_r(pp, pt),
            "progress_nll_mae": round(float(np.mean(np.abs(pp - pt))), 5),
            "inner_convergence_r": _pearson_r(cp, ct),
            "bpd_alignment_r": _pearson_r(ap, at),
        })

    return {
        "metacoda_observability": meta_report,
        "floodgates_readonly": fg.report() if (k_outer == NOMINAL_K_OUTER and k_inner == NOMINAL_K_INNER) else None,
    }


@torch.no_grad()
def run_depth_shift_checks(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    beyond_horizon_triples: list[CounterfactualTriple],
    retention_batches: list[tuple[torch.Tensor, torch.Tensor, int]],
    device: torch.device,
    *,
    outer_depths: tuple[int, ...] = (1, 2, 3, 4),
    inner_depths: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    """Evaluate exact frozen weights under outer-loop and inner-loop depth shifts."""
    family = model.arm_spec.family
    outer_sweep: dict[str, Any] = {}
    for k_out in outer_depths:
        ret = score_token_batches_likelihood(model, retention_batches, device, k_outer=k_out, k_inner=NOMINAL_K_INNER)
        st = score_counterfactual_triples(
            model, enc, beyond_horizon_triples, device, k_outer=k_out, k_inner=NOMINAL_K_INNER, do_greedy=False
        )
        outer_sweep[f"k_outer_{k_out}"] = {
            "total_visits": len(get_arm_order(model.arm, k_outer=k_out, k_inner=NOMINAL_K_INNER)),
            "retention_nats_per_byte": ret["nats_per_byte"],
            "retention_nll_nats": ret["nll_nats"],
            "beyond_horizon_strict_triple_acc": st["overall"].get("strict_triple_acc"),
            "beyond_horizon_mean_fc_acc": st["overall"].get("mean_fc_acc"),
            "beyond_horizon_answer_nll": st["overall"].get("answer_only_nll"),
        }

    inner_sweep: dict[str, Any] = {}
    if family in ("flat_matched", "nested"):
        for k_in in inner_depths:
            ret = score_token_batches_likelihood(model, retention_batches, device, k_outer=NOMINAL_K_OUTER, k_inner=k_in)
            st = score_counterfactual_triples(
                model, enc, beyond_horizon_triples, device, k_outer=NOMINAL_K_OUTER, k_inner=k_in, do_greedy=False
            )
            inner_sweep[f"k_inner_{k_in}"] = {
                "total_visits": len(get_arm_order(model.arm, k_outer=NOMINAL_K_OUTER, k_inner=k_in)),
                "retention_nats_per_byte": ret["nats_per_byte"],
                "beyond_horizon_strict_triple_acc": st["overall"].get("strict_triple_acc"),
                "beyond_horizon_mean_fc_acc": st["overall"].get("mean_fc_acc"),
                "beyond_horizon_answer_nll": st["overall"].get("answer_only_nll"),
            }

    k2 = outer_sweep.get("k_outer_2", {})
    k3 = outer_sweep.get("k_outer_3", {})
    k4 = outer_sweep.get("k_outer_4", {})
    extrap: dict[str, Any] = {}
    if k2.get("beyond_horizon_strict_triple_acc") is not None and k3.get("beyond_horizon_strict_triple_acc") is not None:
        extrap["strict_triple_k3_minus_k2"] = round(
            k3["beyond_horizon_strict_triple_acc"] - k2["beyond_horizon_strict_triple_acc"], 5
        )
        extrap["retention_nats_per_byte_k3_minus_k2"] = round(
            k3["retention_nats_per_byte"] - k2["retention_nats_per_byte"], 6
        )
    if k2.get("beyond_horizon_strict_triple_acc") is not None and k4.get("beyond_horizon_strict_triple_acc") is not None:
        extrap["strict_triple_k4_minus_k2"] = round(
            k4["beyond_horizon_strict_triple_acc"] - k2["beyond_horizon_strict_triple_acc"], 5
        )
        extrap["retention_nats_per_byte_k4_minus_k2"] = round(
            k4["retention_nats_per_byte"] - k2["retention_nats_per_byte"], 6
        )

    return {
        "outer_sweep": outer_sweep,
        "inner_sweep": inner_sweep,
        "depth_extrapolation_deltas": extrap,
    }


@torch.no_grad()
def score_dev_panel_4lane(
    model: SharedCoreNestedLM,
    enc: TextEncoder,
    dev_panel_dir: Path,
    device: torch.device,
    *,
    max_records_per_lane: int = 48,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> dict[str, Any]:
    """Score genuinely held-out 4-lane pretraining dev_panel (exact UTF-8 nats/byte & PPL)."""
    idx_path = dev_panel_dir / "dev_index.json"
    if not idx_path.is_file():
        return {"present": False}
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    model.eval()
    use_amp = device.type == "cuda"
    per_lane: dict[str, Any] = {}
    tot_loss = 0.0
    tot_tok = 0
    tot_bytes = 0
    max_pos = model.preset.max_position_embeddings

    for lane in sorted(idx["lanes"]):
        shard = dev_panel_dir / lane / "shard_0000.jsonl"
        rows = [json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines() if line.strip()][:max_records_per_lane]
        ll = 0.0
        lc = 0
        lb = 0
        for r in rows:
            tids = r["token_ids"][:max_pos]
            tmsk = r["target_mask"][:max_pos]
            if len(tids) < 2:
                continue
            inp = torch.tensor(tids, dtype=torch.long, device=device)[None]
            msk = torch.tensor(tmsk, dtype=torch.bool, device=device)[None]
            tmask = msk[:, 1:]
            if not bool(tmask.any()):
                continue
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg, _ = model(inp, k_outer=k_outer, k_inner=k_inner, grad_ckpt=False)
            lsum = F.cross_entropy(lg[:, :-1, :].float()[tmask], inp[:, 1:][tmask], reduction="sum")
            ll += float(lsum.detach().cpu())
            kept = inp[0, 1:][tmask[0]].detach().cpu().tolist()
            lc += len(kept)
            lb += len(enc.decode(kept).encode("utf-8"))
        nll = ll / max(1, lc)
        per_lane[lane] = {
            "records": len(rows),
            "labels": lc,
            "utf8_target_bytes": lb,
            "nll_nats": round(nll, 6),
            "nats_per_byte": round(ll / max(1, lb), 6),
            "perplexity": round(math.exp(min(nll, 20.0)), 4),
        }
        tot_loss += ll
        tot_tok += lc
        tot_bytes += lb

    ov = tot_loss / max(1, tot_tok)
    return {
        "present": True,
        "overall_nll_nats": round(ov, 6),
        "overall_nats_per_byte": round(tot_loss / max(1, tot_bytes), 6),
        "overall_perplexity": round(math.exp(min(ov, 20.0)), 4),
        "total_labels": tot_tok,
        "total_utf8_bytes": tot_bytes,
        "per_lane": per_lane,
    }


def serialize_triples_manifest(triples: list[CounterfactualTriple]) -> list[dict[str, Any]]:
    return [asdict(t) for t in triples]
