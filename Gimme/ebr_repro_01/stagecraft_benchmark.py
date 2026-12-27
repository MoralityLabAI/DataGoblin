#!/usr/bin/env python3
"""Phase C — Stagecraft Root-Disjoint Multi-Depth Spool-Gate Benchmark, Independent Verifier & Exact Solver.

Constructs fresh, strictly root-disjoint Stagecraft worlds across three progressive depth tiers:
  - Tier 1: G=6 scenes, T=3 acts, K=4 staging choices (4^6 = 4,096 assignments)
  - Tier 2: G=8 scenes, T=4 acts, K=4 staging choices (4^8 = 65,536 assignments)
  - Tier 3: G=10 scenes, T=5 acts, K=4 staging choices (4^10 = 1,048,576 assignments)

Key domain invariants:
  1. Spool-gate temporal causality: each choice optionally requires a previously emitted spool,
     forbids a previously emitted spool, and/or emits a spool at end of its act, with a
     terminal climax spool goal at end of Act T-1.
  2. Binding vs. Voided cross-scene obligations: explicit authority-gated / quorum-gated
     obligations (`forbid_pair`, `imply_pair`, `neq_choice`) marked either `BINDING` (must
     be satisfied) or `VOIDED` (repealed/unauthorized/uncorroborated; must be ignored).
  3. Three balanced regimes: UNIQUE (|Y*|=1), MULTIPLE (2<=|Y*|<=16, all valid solutions
     independently enumerated), and non-trivial UNSAT (|Y*|=0 with >=2 locally legal choices
     at every encounter).
  4. Counterfactual Flips & Meaning-Preserving Paraphrases (4-way quads on dev & sealed_confirm):
     every root forms (orig_binding, orig_voided, para_binding, para_voided) where flipping
     the pivotal obligation strictly changes Y*, and paraphrasing preserves Y* identically
     (symbolic row/order permutation in Stage 1; cross-genre prose + 2-hop cue-alias rewrite
     in Stage 2).
  5. Lossless 16 x 12 (seq_len=192) discrete board encoding compatible with official
     `wwillchen/ebr@5036bda8` `EnergyReasoner` (2D RoPE + Triton fused attention), carrying
     ZERO privileged solver metadata (proven by exact roundtrip reconstruction tests).
  6. Strict split & historical disjointness: fresh seed bands [700k..999k], fresh entity/witness/
     alias banks disjoint from BLC-17..24 and EBR-TOY-02, canonical SHA-256 fingerprint
     deduplication, and fresh `sealed_confirm` written unopened until pre-registered dev gate passes.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Lossless 16 x 12 Board Token Vocabulary (vocab_size = 64)
# ---------------------------------------------------------------------------
BOARD_H = 16
BOARD_W = 12
BOARD_SEQ_LEN = BOARD_H * BOARD_W  # 192 (exact multiple of 64 for Triton!)
MAX_SCENES = 10
NUM_CHOICES = 4
NUM_SPOOLS = 4
MAX_OBLIGATIONS = 10  # 2 per row across rows 11..15 (5 rows x 12 cols = 60 cells, 6 cols each)
VOCAB_SIZE = 64

# Token layout (0 = PAD / IGNORE_LABEL_ID in HRM split):
#   0:       PAD
#   1..4:    CHOICE_0..CHOICE_3  (also used for small integer 0..3 / spool 0..3 / opt 0..3)
#   5:       UNSAT_TOKEN (output verdict UNSAT & encounter choice UNSAT)
#   6:       SAT_TOKEN   (output verdict SAT)
#   7:       NONE_TOKEN  (absent spool / inactive slot)
#   8..10:   G_6, G_8, G_10
#   11..15:  ACT_0..ACT_4  (also T_3=11, T_4=12, T_5=13 in header col 1)
#   16..31:  UNARY_MASK_0..15 (4-bit mask of legal choices at an encounter)
#   32..56:  REQ_EMIT_0..24  (5 x 5 encoding: (req_sp+1)*5 + (emit_sp+1), each in {-1,0,1,2,3})
#   57:      OBL_BINDING
#   58:      OBL_VOIDED
#   59:      OBL_KIND_FORBID_PAIR
#   60:      OBL_KIND_IMPLY_PAIR
#   61:      OBL_KIND_NEQ_CHOICE
#   62:      GOAL_REQUIRED
#   63:      GOAL_FORBIDDEN
# Note: scene indices 0..9 in obligation slots use tokens 16..25 (scene_tok = 16 + g)!
# Wait: that keeps EVERY token cleanly inside 0..63 without collision by column position!
PAD_TOK = 0
CHOICE_TOK_BASE = 1      # 1..4 -> choice 0..3 (also spool 0..3, option 0..3)
UNSAT_TOK = 5
SAT_TOK = 6
NONE_TOK = 7
G_TOKS = {6: 8, 8: 9, 10: 10}
TOK_TO_G = {v: k for k, v in G_TOKS.items()}
ACT_TOK_BASE = 11        # 11..15 -> act 0..4
UNARY_MASK_BASE = 16     # 16..31 -> 4-bit legal mask (bit c = 1 iff choice c is locally legal)
SCENE_IDX_BASE = 16      # 16..25 -> scene index 0..9 (in obligation columns only)
REQ_EMIT_BASE = 32       # 32..56 -> 25 pairs (req_sp in -1..3, emit_sp in -1..3)
OBL_BINDING_TOK = 57
OBL_VOIDED_TOK = 58
OBL_KIND_TOKS = {"forbid_pair": 59, "imply_pair": 60, "neq_choice": 61}
TOK_TO_OBL_KIND = {v: k for k, v in OBL_KIND_TOKS.items()}
GOAL_REQ_TOK = 62
GOAL_FORB_TOK = 63

# Fresh disjoint seed bands (zero overlap with EBR-TOY-02 [100k..399k] or BLC-17..24)
SPLIT_SEED_BANDS: dict[str, tuple[int, int]] = {
    "train": (700_000, 799_999),
    "dev": (800_000, 899_999),
    "sealed_confirm": (900_000, 999_999),
}

# Fresh entity/witness/alias banks — 100% disjoint from BLC-17..24!
EBR_REPRO_SPOOLS: tuple[str, ...] = (
    "Lantern_Cipher",
    "Bell_Cadence",
    "Velvet_Seal",
    "Galleon_Signal",
)
EBR_REPRO_CHOICES: tuple[str, ...] = ("Alpha", "Bravo", "Cobalt", "Delta")
EBR_REPRO_WITNESSES: tuple[tuple[str, str, str, str], ...] = (
    ("Regent Alcott", "Scribe Bramwell", "Warden Voss", "Warden Keller"),
    ("Magistrate Oakhurst", "Runner Phipps", "Bailiff Thorne", "Bailiff Mercer"),
    ("Syndic Halstead", "Broker Finchley", "Steward Quayle", "Steward Rains"),
    ("Arbiter Pennoyer", "Tinker Corbyn", "Marshal Brecken", "Marshal Dalby"),
)
EBR_REPRO_ALIASES: tuple[str, ...] = (
    "Saffron Latch Edict",
    "Onyx Curtain Rule",
    "Beryl Pulley Statute",
    "Vermilion Bell Decree",
    "Flint Gallery Charter",
    "Topaz Prompt Bylaw",
    "Russet Rope Covenant",
    "Teal Catwalk Canon",
    "Jasper Wing Precept",
    "Indigo Trap Ordinance",
    "Pumice Apron Mandate",
    "Opal Flybar Code",
)

DEPTH_TIERS: tuple[tuple[str, int, int, int], ...] = (
    ("D1_G6_T3_K4", 6, 3, 4),
    ("D2_G8_T4_K4", 8, 4, 4),
    ("D3_G10_T5_K4", 10, 5, 4),
)


@dataclass(frozen=True)
class SceneOption:
    legal: bool
    req_spool: int   # -1 or 0..3 (must be active from an earlier act)
    forb_spool: int  # -1 or 0..3 (must NOT be active from an earlier act)
    emit_spool: int  # -1 or 0..3 (emitted at end of this act)


@dataclass(frozen=True)
class Obligation:
    src_g: int
    tgt_g: int
    kind: str        # "forbid_pair" | "imply_pair" | "neq_choice"
    opt_a: int       # 0..3 (unused -> 0 for neq_choice)
    opt_b: int       # 0..3 (unused -> 0 for neq_choice)
    binding: bool    # True = BINDING (active), False = VOIDED (repealed/ignored)


@dataclass(frozen=True)
class StagecraftSpec:
    """Pure world specification — ZERO privileged solver fields!"""
    world_id: str
    root_id: str
    split: str
    tier: str
    variant: str  # "train" | "orig_binding" | "orig_voided" | "para_binding" | "para_voided"
    seed: int
    G: int
    T: int
    K: int
    scene_acts: tuple[int, ...]
    options: tuple[tuple[SceneOption, ...], ...]  # [G][K]
    goal_req_spools: tuple[int, ...]              # sorted spool indices required by end of Act T-1
    goal_forb_spools: tuple[int, ...]             # sorted spool indices forbidden by end of Act T-1
    obligations: tuple[Obligation, ...]           # len <= MAX_OBLIGATIONS
    pivotal_obl_idx: int = -1                     # pivotal obligation idx (counterfactual tracking, NOT in board)


def canonical_spec_fingerprint(spec: StagecraftSpec) -> str:
    """Semantic CSP fingerprint invariant to obligation ordering & world_id."""
    payload = {
        "G": spec.G,
        "T": spec.T,
        "K": spec.K,
        "acts": list(spec.scene_acts),
        "opts": [
            [(o.legal, o.req_spool, o.forb_spool, o.emit_spool) for o in row]
            for row in spec.options
        ],
        "g_req": sorted(spec.goal_req_spools),
        "g_forb": sorted(spec.goal_forb_spools),
        "obls": sorted(
            (o.src_g, o.tgt_g, o.kind, o.opt_a, o.opt_b, o.binding)
            for o in spec.obligations
        ),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Independent Forward-Replay Verifier (ZERO search logic!)
# ---------------------------------------------------------------------------
def verify_stagecraft_assignment(
    spec: StagecraftSpec,
    assignment: list[int] | tuple[int, ...] | np.ndarray,
) -> dict[str, Any]:
    """Independent deterministic replay verifier Phi_exact(spec, assignment).

    Computes exact local/unary violations, spool-gate violations, binding obligation violations,
    terminal goal violations, and normalized constraint deficit V in [0, 1].
    Strictly ignores VOIDED obligations!
    """
    y = [int(v) for v in assignment]
    if len(y) != spec.G or any(v < 0 or v >= spec.K for v in y):
        return {
            "valid": False,
            "local_valid": False,
            "is_decoy_trap": False,
            "unary_violations": spec.G,
            "spool_violations": 0,
            "binding_obl_violations": 0,
            "goal_violations": 0,
            "voided_obl_broken": 0,
            "total_violations": spec.G,
            "total_checks": max(1, spec.G),
            "violation_deficit": 1.0,
        }

    unary_v = 0
    spool_v = 0
    local_checks = 0
    global_checks = 0

    # Group scenes by act
    by_act: list[list[int]] = [[] for _ in range(spec.T)]
    for g, act in enumerate(spec.scene_acts):
        by_act[act].append(g)

    active_spools = 0
    for act in range(spec.T):
        emitted_this_act = 0
        for g in by_act[act]:
            opt = spec.options[g][y[g]]
            local_checks += 1
            if not opt.legal:
                unary_v += 1
            if opt.req_spool >= 0:
                global_checks += 1
                if not (active_spools & (1 << opt.req_spool)):
                    spool_v += 1
            if opt.forb_spool >= 0:
                global_checks += 1
                if active_spools & (1 << opt.forb_spool):
                    spool_v += 1
            if opt.emit_spool >= 0:
                emitted_this_act |= (1 << opt.emit_spool)
        active_spools |= emitted_this_act

    # Terminal climax spool goals
    goal_v = 0
    for sp in spec.goal_req_spools:
        global_checks += 1
        if not (active_spools & (1 << sp)):
            goal_v += 1
    for sp in spec.goal_forb_spools:
        global_checks += 1
        if active_spools & (1 << sp):
            goal_v += 1

    # Cross-scene obligations (ONLY binding obligations count!)
    bind_v = 0
    voided_broken = 0
    for ob in spec.obligations:
        if ob.kind == "forbid_pair":
            broken = (y[ob.src_g] == ob.opt_a) and (y[ob.tgt_g] == ob.opt_b)
        elif ob.kind == "imply_pair":
            broken = (y[ob.src_g] == ob.opt_a) and (y[ob.tgt_g] != ob.opt_b)
        elif ob.kind == "neq_choice":
            broken = y[ob.src_g] == y[ob.tgt_g]
        else:
            raise ValueError(f"Unknown obligation kind: {ob.kind}")
        if ob.binding:
            global_checks += 1
            if broken:
                bind_v += 1
        else:
            if broken:
                voided_broken += 1

    total_v = unary_v + spool_v + bind_v + goal_v
    total_checks = max(1, local_checks + global_checks)
    local_ok = unary_v == 0
    global_bad = (spool_v + bind_v + goal_v) > 0
    return {
        "valid": total_v == 0,
        "local_valid": local_ok,
        "is_decoy_trap": local_ok and global_bad,
        "unary_violations": unary_v,
        "spool_violations": spool_v,
        "binding_obl_violations": bind_v,
        "goal_violations": goal_v,
        "voided_obl_broken": voided_broken,
        "total_violations": total_v,
        "total_checks": total_checks,
        "violation_deficit": float(total_v) / float(total_checks),
    }


# ---------------------------------------------------------------------------
# Independent Exact Symbolic Solver (Arm 5) with Full Cost Accounting
# ---------------------------------------------------------------------------
def solve_stagecraft_exact(
    spec: StagecraftSpec,
    *,
    solution_limit: int = 32,
    verify_every_solution: bool = True,
) -> dict[str, Any]:
    """Exact act-layered backtracking solver with sound suffix spool-reachability pruning.

    Charges exact compilation, search, and independent verification wall-clock times & node counts.
    """
    t0 = time.perf_counter()
    G, T, K = spec.G, spec.T, spec.K
    by_act: list[list[int]] = [[] for _ in range(T)]
    for g, act in enumerate(spec.scene_acts):
        by_act[act].append(g)
    order = [g for act in range(T) for g in by_act[act]]
    pos_of = {g: idx for idx, g in enumerate(order)}

    # Index active BINDING obligations onto the later-assigned scene in `order`
    checks_at: list[list[tuple[int, str, int, int, bool]]] = [[] for _ in range(G)]
    for ob in spec.obligations:
        if not ob.binding:
            continue
        p_src, p_tgt = pos_of[ob.src_g], pos_of[ob.tgt_g]
        if p_src <= p_tgt:
            # tgt is assigned later; src already fixed
            checks_at[p_tgt].append((ob.src_g, ob.kind, ob.opt_a, ob.opt_b, True))
        else:
            # src is assigned later; tgt already fixed
            checks_at[p_src].append((ob.tgt_g, ob.kind, ob.opt_a, ob.opt_b, False))

    goal_req_mask = sum(1 << s for s in spec.goal_req_spools)
    goal_forb_mask = sum(1 << s for s in spec.goal_forb_spools)

    # Precompute sound suffix spool emission envelope (from act t..T-1)
    suffix_emit = [0] * (T + 1)
    for t in range(T - 1, -1, -1):
        m = suffix_emit[t + 1]
        for g in by_act[t]:
            for op in spec.options[g]:
                if op.legal and op.emit_spool >= 0:
                    m |= (1 << op.emit_spool)
        suffix_emit[t] = m

    # Precompute act boundaries in `order`
    act_end_pos = set()
    running = 0
    for t in range(T):
        running += len(by_act[t])
        act_end_pos.add(running - 1)

    t_compile_ms = (time.perf_counter() - t0) * 1000.0
    t_search0 = time.perf_counter()

    assign = [-1] * G
    solutions: list[tuple[int, ...]] = []
    nodes = 0
    backtracks = 0
    truncated = False

    def _dfs(pos: int, active_spools: int, pending_emit: int) -> None:
        nonlocal nodes, backtracks, truncated
        if len(solutions) >= solution_limit:
            truncated = True
            return
        if pos == G:
            if ((active_spools & goal_req_mask) == goal_req_mask) and ((active_spools & goal_forb_mask) == 0):
                solutions.append(tuple(assign))
            return

        g = order[pos]
        act = spec.scene_acts[g]
        is_act_end = pos in act_end_pos
        opts_g = spec.options[g]
        obls_here = checks_at[pos]

        for c in range(K):
            nodes += 1
            op = opts_g[c]
            if not op.legal:
                continue
            if op.req_spool >= 0 and not (active_spools & (1 << op.req_spool)):
                continue
            if op.forb_spool >= 0 and (active_spools & (1 << op.forb_spool)):
                continue

            # Check all binding obligations whose both endpoints are now assigned
            ok = True
            for other_g, kind, oa, ob_val, curr_is_tgt in obls_here:
                other_c = assign[other_g]
                src_c, tgt_c = (other_c, c) if curr_is_tgt else (c, other_c)
                if kind == "forbid_pair":
                    if src_c == oa and tgt_c == ob_val:
                        ok = False
                        break
                elif kind == "imply_pair":
                    if src_c == oa and tgt_c != ob_val:
                        ok = False
                        break
                elif kind == "neq_choice" and src_c == tgt_c:
                    ok = False
                    break
            if not ok:
                backtracks += 1
                continue

            next_emit = pending_emit | ((1 << op.emit_spool) if op.emit_spool >= 0 else 0)
            if is_act_end:
                next_spools = active_spools | next_emit
                # Sound forward pruning on forbidden & necessary spools
                if (next_spools & goal_forb_mask) != 0:
                    backtracks += 1
                    continue
                if ((next_spools | suffix_emit[act + 1]) & goal_req_mask) != goal_req_mask:
                    backtracks += 1
                    continue
                assign[g] = c
                _dfs(pos + 1, next_spools, 0)
            else:
                assign[g] = c
                _dfs(pos + 1, active_spools, next_emit)

            if truncated:
                return
        assign[g] = -1

    _dfs(0, 0, 0)
    t_search_ms = (time.perf_counter() - t_search0) * 1000.0

    t_ver0 = time.perf_counter()
    if verify_every_solution:
        for sol in solutions:
            v = verify_stagecraft_assignment(spec, sol)
            if not v["valid"]:
                raise RuntimeError(f"Exact solver returned invalid assignment {sol}: {v}")
    t_verify_ms = (time.perf_counter() - t_ver0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0

    regime = "UNSAT" if len(solutions) == 0 else ("UNIQUE" if len(solutions) == 1 else "MULTIPLE")
    # Conservative FLOP-equivalent accounting: ~64 scalar ops per search node + ~40 ops per verify check
    est_ops = int(nodes * 64 + len(solutions) * (spec.G * 40))

    return {
        "regime": regime,
        "is_sat": len(solutions) > 0,
        "num_solutions": len(solutions),
        "truncated": truncated,
        "solutions": solutions,
        "nodes_explored": nodes,
        "backtracks": backtracks,
        "compile_ms": t_compile_ms,
        "search_ms": t_search_ms,
        "verify_ms": t_verify_ms,
        "total_ms": total_ms,
        "est_ops": est_ops,
    }


def solve_stagecraft_bruteforce(spec: StagecraftSpec) -> list[tuple[int, ...]]:
    """Exhaustive replay enumeration for mathematical cross-certification on small worlds (K^G <= 4096)."""
    if spec.K ** spec.G > 4096:
        raise ValueError("Brute-force cross-check intended for K^G <= 4096")
    sols = []
    for cand in itertools.product(range(spec.K), repeat=spec.G):
        if verify_stagecraft_assignment(spec, cand)["valid"]:
            sols.append(cand)
    return sols


# ---------------------------------------------------------------------------
# Lossless 16 x 12 Board Encoder & Roundtrip Decoder (ZERO Privileged Info!)
# ---------------------------------------------------------------------------
def encode_spec_to_board(spec: StagecraftSpec) -> np.ndarray:
    """Encode StagecraftSpec losslessly into a [16, 12] uint8 token grid (192 tokens, vocab 64)."""
    board = np.full((BOARD_H, BOARD_W), PAD_TOK, dtype=np.int32)

    # Row 0: Header & Terminal Climax Goals
    board[0, 0] = G_TOKS[spec.G]
    board[0, 1] = ACT_TOK_BASE + (spec.T - 1)  # encodes T cleanly in 11..15 (T=3 -> 13, T=4 -> 14, T=5 -> 15)
    req_set = set(spec.goal_req_spools)
    forb_set = set(spec.goal_forb_spools)
    for sp in range(NUM_SPOOLS):
        board[0, 2 + sp] = GOAL_REQ_TOK if sp in req_set else NONE_TOK
        board[0, 6 + sp] = GOAL_FORB_TOK if sp in forb_set else NONE_TOK

    # Rows 1..10: Scenes g = 0..G-1
    for g in range(spec.G):
        r = 1 + g
        board[r, 0] = ACT_TOK_BASE + spec.scene_acts[g]
        mask = 0
        for c in range(NUM_CHOICES):
            op = spec.options[g][c]
            if op.legal:
                mask |= (1 << c)
            board[r, 2 + c] = REQ_EMIT_BASE + (op.req_spool + 1) * 5 + (op.emit_spool + 1)
            board[r, 6 + c] = (CHOICE_TOK_BASE + op.forb_spool) if op.forb_spool >= 0 else NONE_TOK
        board[r, 1] = UNARY_MASK_BASE + mask

    # Rows 11..15: Up to 10 Obligations (2 obligations per row x 6 cols each)
    if len(spec.obligations) > MAX_OBLIGATIONS:
        raise ValueError(f"Too many obligations: {len(spec.obligations)} > {MAX_OBLIGATIONS}")
    for idx, ob in enumerate(spec.obligations):
        r = 11 + (idx // 2)
        c0 = (idx % 2) * 6
        board[r, c0 + 0] = OBL_BINDING_TOK if ob.binding else OBL_VOIDED_TOK
        board[r, c0 + 1] = OBL_KIND_TOKS[ob.kind]
        board[r, c0 + 2] = SCENE_IDX_BASE + ob.src_g
        board[r, c0 + 3] = SCENE_IDX_BASE + ob.tgt_g
        board[r, c0 + 4] = CHOICE_TOK_BASE + ob.opt_a
        board[r, c0 + 5] = CHOICE_TOK_BASE + ob.opt_b

    assert int(board.min()) >= 0 and int(board.max()) < VOCAB_SIZE
    return board.reshape(-1)


def decode_board_to_spec(
    flat_board: np.ndarray,
    *,
    world_id: str = "reconstructed",
    root_id: str = "reconstructed",
    split: str = "reconstructed",
    variant: str = "reconstructed",
    seed: int = 0,
) -> StagecraftSpec:
    """Exact inverse of `encode_spec_to_board` — proves zero information loss and zero privileged leakage."""
    b = np.asarray(flat_board, dtype=np.int32).reshape(BOARD_H, BOARD_W)
    G = TOK_TO_G[int(b[0, 0])]
    T = int(b[0, 1]) - ACT_TOK_BASE + 1
    goal_req = tuple(sp for sp in range(NUM_SPOOLS) if int(b[0, 2 + sp]) == GOAL_REQ_TOK)
    goal_forb = tuple(sp for sp in range(NUM_SPOOLS) if int(b[0, 6 + sp]) == GOAL_FORB_TOK)

    scene_acts = []
    options = []
    for g in range(G):
        r = 1 + g
        scene_acts.append(int(b[r, 0]) - ACT_TOK_BASE)
        mask = int(b[r, 1]) - UNARY_MASK_BASE
        row_opts = []
        for c in range(NUM_CHOICES):
            code = int(b[r, 2 + c]) - REQ_EMIT_BASE
            req_sp = (code // 5) - 1
            emit_sp = (code % 5) - 1
            f_tok = int(b[r, 6 + c])
            forb_sp = (f_tok - CHOICE_TOK_BASE) if f_tok != NONE_TOK else -1
            row_opts.append(
                SceneOption(legal=bool(mask & (1 << c)), req_spool=req_sp, forb_spool=forb_sp, emit_spool=emit_sp)
            )
        options.append(tuple(row_opts))

    obligations = []
    for idx in range(MAX_OBLIGATIONS):
        r = 11 + (idx // 2)
        c0 = (idx % 2) * 6
        st_tok = int(b[r, c0 + 0])
        if st_tok == PAD_TOK:
            continue
        binding = st_tok == OBL_BINDING_TOK
        kind = TOK_TO_OBL_KIND[int(b[r, c0 + 1])]
        src_g = int(b[r, c0 + 2]) - SCENE_IDX_BASE
        tgt_g = int(b[r, c0 + 3]) - SCENE_IDX_BASE
        opt_a = int(b[r, c0 + 4]) - CHOICE_TOK_BASE
        opt_b = int(b[r, c0 + 5]) - CHOICE_TOK_BASE
        obligations.append(Obligation(src_g=src_g, tgt_g=tgt_g, kind=kind, opt_a=opt_a, opt_b=opt_b, binding=binding))

    tier = f"D{1 if G == 6 else (2 if G == 8 else 3)}_G{G}_T{T}_K{NUM_CHOICES}"
    return StagecraftSpec(
        world_id=world_id,
        root_id=root_id,
        split=split,
        tier=tier,
        variant=variant,
        seed=seed,
        G=G,
        T=T,
        K=NUM_CHOICES,
        scene_acts=tuple(scene_acts),
        options=tuple(options),
        goal_req_spools=goal_req,
        goal_forb_spools=goal_forb,
        obligations=tuple(obligations),
    )


def encode_label_to_board(spec: StagecraftSpec, solution: tuple[int, ...] | None) -> np.ndarray:
    """Encode target label [192] with 0 (= ignore_label_id) except verdict cell (0,0) & scene cells (1+g,0)."""
    lbl = np.zeros((BOARD_H, BOARD_W), dtype=np.int32)
    if solution is None:
        lbl[0, 0] = UNSAT_TOK
        for g in range(spec.G):
            lbl[1 + g, 0] = UNSAT_TOK
    else:
        lbl[0, 0] = SAT_TOK
        for g in range(spec.G):
            lbl[1 + g, 0] = CHOICE_TOK_BASE + int(solution[g])
    return lbl.reshape(-1)


def decode_prediction_from_board(preds_192: np.ndarray, G: int) -> dict[str, Any]:
    """Decode predicted verdict & assignment from a model's 192-cell argmax prediction."""
    b = np.asarray(preds_192, dtype=np.int32).reshape(BOARD_H, BOARD_W)
    verdict_tok = int(b[0, 0])
    scene_toks = [int(b[1 + g, 0]) for g in range(G)]
    if verdict_tok == UNSAT_TOK:
        return {"pred_sat": False, "assignment": None, "well_formed": all(t == UNSAT_TOK for t in scene_toks)}
    if verdict_tok == SAT_TOK and all(CHOICE_TOK_BASE <= t < CHOICE_TOK_BASE + NUM_CHOICES for t in scene_toks):
        return {"pred_sat": True, "assignment": tuple(t - CHOICE_TOK_BASE for t in scene_toks), "well_formed": True}
    # Malformed output (e.g., predicted PAD or mixed tokens)
    return {"pred_sat": verdict_tok == SAT_TOK, "assignment": None, "well_formed": False}


# ---------------------------------------------------------------------------
# World & 4-Way Counterfactual / Paraphrase Quad Generator
# ---------------------------------------------------------------------------
def _make_base_spec(
    rng: random.Random,
    *,
    world_id: str,
    root_id: str,
    split: str,
    tier: str,
    G: int,
    T: int,
    seed: int,
) -> tuple[StagecraftSpec, tuple[int, ...]]:
    """Construct a structured Stagecraft world anchored around a hidden feasible path y_star (never exposed!)."""
    scene_acts = tuple(g // 2 for g in range(G))
    y_star = tuple(rng.randrange(NUM_CHOICES) for _ in range(G))

    # Build a causal spool chain along y_star across acts
    chain_spools = list(range(NUM_SPOOLS))
    rng.shuffle(chain_spools)
    emit_act_of = {sp: min(T - 2, idx) for idx, sp in enumerate(chain_spools[: min(3, T - 1)])}
    forb_goal_sp = chain_spools[3]

    # Pick 1..2 required climax spools emitted along y_star
    req_goal_spools = tuple(sorted(chain_spools[:2]))
    forb_goal_spools = (forb_goal_sp,)

    # Build options per scene, ensuring y_star is valid and >= 2 options are locally legal per scene
    active_along_star = set()
    options_list: list[tuple[SceneOption, ...]] = []
    for g in range(G):
        act = scene_acts[g]
        if g > 0 and scene_acts[g - 1] < act:
            # Update spools emitted in previous act along y_star
            for prev_g in range(g):
                if scene_acts[prev_g] == act - 1:
                    em = options_list[prev_g][y_star[prev_g]].emit_spool
                    if em >= 0:
                        active_along_star.add(em)

        row_opts: list[SceneOption] = []
        # Decide which spool y_star emits in this scene (if it is the designated act's first scene)
        star_emit = -1
        for sp, e_act in emit_act_of.items():
            if e_act == act and (g % 2 == 0):
                star_emit = sp
                break
        star_req = rng.choice(sorted(active_along_star)) if (active_along_star and rng.random() < 0.55) else -1
        star_forb = forb_goal_sp if (act >= 1 and rng.random() < 0.45) else -1

        # Pick 1 locally illegal option (not y_star[g]) with probability 0.65 so >= 3 options stay locally legal
        illegal_c = rng.choice([c for c in range(NUM_CHOICES) if c != y_star[g]]) if rng.random() < 0.65 else -1

        for c in range(NUM_CHOICES):
            if c == y_star[g]:
                row_opts.append(SceneOption(legal=True, req_spool=star_req, forb_spool=star_forb, emit_spool=star_emit))
            else:
                legal = c != illegal_c
                if not legal:
                    row_opts.append(SceneOption(legal=False, req_spool=-1, forb_spool=-1, emit_spool=-1))
                else:
                    # Distractor options may emit forbidden spool or require/emit different spools (decoy traps!)
                    r_sp = rng.choice([-1, -1, 0, 1, 2, 3]) if act > 0 else -1
                    f_sp = rng.choice([-1, -1, -1, 0, 1, 2, 3]) if act > 0 else -1
                    e_sp = rng.choice([-1, -1, forb_goal_sp, chain_spools[0], chain_spools[1]])
                    row_opts.append(SceneOption(legal=True, req_spool=r_sp, forb_spool=f_sp, emit_spool=e_sp))
        options_list.append(tuple(row_opts))

    # Add binding obligations satisfied by y_star + 2..3 VOIDED decoy obligations (some intentionally broken by y_star!)
    n_bind = 5 if G == 6 else (6 if G == 8 else 7)
    n_void = 2 if G == 6 else 3
    obls: list[Obligation] = []
    used_pairs = set()

    for _ in range(n_bind * 4):
        if len(obls) >= n_bind:
            break
        i, j = sorted(rng.sample(range(G), 2))
        if (i, j) in used_pairs:
            continue
        kind = rng.choice(["forbid_pair", "imply_pair", "neq_choice"])
        if kind == "neq_choice":
            if y_star[i] == y_star[j]:
                continue
            ob = Obligation(src_g=i, tgt_g=j, kind="neq_choice", opt_a=0, opt_b=0, binding=True)
        elif kind == "forbid_pair":
            oa = rng.randrange(NUM_CHOICES)
            ob_v = rng.randrange(NUM_CHOICES)
            if oa == y_star[i] and ob_v == y_star[j]:
                continue
            ob = Obligation(src_g=i, tgt_g=j, kind="forbid_pair", opt_a=oa, opt_b=ob_v, binding=True)
        else:
            oa = y_star[i] if rng.random() < 0.55 else rng.randrange(NUM_CHOICES)
            ob_v = y_star[j] if oa == y_star[i] else rng.randrange(NUM_CHOICES)
            ob = Obligation(src_g=i, tgt_g=j, kind="imply_pair", opt_a=oa, opt_b=ob_v, binding=True)
        used_pairs.add((i, j))
        obls.append(ob)

    # Voided decoy obligations — intentionally include obligations that y_star VIOLATES so a model that ignores
    # VOIDED flags gets penalized!
    for v_idx in range(n_void):
        i, j = sorted(rng.sample(range(G), 2))
        if v_idx == 0:
            # Explicitly forbid y_star's pair, but mark VOIDED!
            obls.append(
                Obligation(
                    src_g=i, tgt_g=j, kind="forbid_pair", opt_a=y_star[i], opt_b=y_star[j], binding=False
                )
            )
        else:
            oa, ob_v = rng.randrange(NUM_CHOICES), rng.randrange(NUM_CHOICES)
            obls.append(
                Obligation(
                    src_g=i,
                    tgt_g=j,
                    kind=rng.choice(["forbid_pair", "imply_pair"]),
                    opt_a=oa,
                    opt_b=ob_v,
                    binding=False,
                )
            )

    rng.shuffle(obls)
    spec = StagecraftSpec(
        world_id=world_id,
        root_id=root_id,
        split=split,
        tier=tier,
        variant="base",
        seed=seed,
        G=G,
        T=T,
        K=NUM_CHOICES,
        scene_acts=scene_acts,
        options=tuple(options_list),
        goal_req_spools=req_goal_spools,
        goal_forb_spools=forb_goal_spools,
        obligations=tuple(obls[: MAX_OBLIGATIONS - 1]),  # leave 1 slot for pivotal obligation
    )
    return spec, y_star


def make_paraphrase_spec(spec: StagecraftSpec, rng: random.Random, *, world_id: str, variant: str) -> StagecraftSpec:
    """Meaning-preserving symbolic paraphrase: permutes obligation table & flips symmetric neq/forbid directions."""
    obls = list(spec.obligations)
    new_obls: list[Obligation] = []
    for ob in obls:
        if ob.kind == "forbid_pair" and rng.random() < 0.5:
            ob2 = Obligation(
                src_g=ob.tgt_g,
                tgt_g=ob.src_g,
                kind="forbid_pair",
                opt_a=ob.opt_b,
                opt_b=ob.opt_a,
                binding=ob.binding,
            )
        elif ob.kind == "neq_choice" and rng.random() < 0.5:
            ob2 = Obligation(src_g=ob.tgt_g, tgt_g=ob.src_g, kind="neq_choice", opt_a=0, opt_b=0, binding=ob.binding)
        else:
            ob2 = ob
        new_obls.append(ob2)

    perm = list(range(len(new_obls)))
    if len(perm) >= 2:
        # Guarantee non-identity permutation
        while perm == list(range(len(new_obls))):
            rng.shuffle(perm)
    shuf_obls = [new_obls[i] for i in perm]
    new_piv = perm.index(spec.pivotal_obl_idx) if spec.pivotal_obl_idx >= 0 else -1
    return StagecraftSpec(
        world_id=world_id,
        root_id=spec.root_id,
        split=spec.split,
        tier=spec.tier,
        variant=variant,
        seed=spec.seed,
        G=spec.G,
        T=spec.T,
        K=spec.K,
        scene_acts=spec.scene_acts,
        options=spec.options,
        goal_req_spools=spec.goal_req_spools,
        goal_forb_spools=spec.goal_forb_spools,
        obligations=tuple(shuf_obls),
        pivotal_obl_idx=new_piv,
    )


def generate_root_world_for_regime(
    split: str,
    tier: str,
    G: int,
    T: int,
    target_regime: str,  # "UNIQUE" | "MULTIPLE" | "UNSAT"
    root_num: int,
    seed_cursor: int,
    seen_fps: set[str],
    *,
    build_quad: bool = False,
) -> tuple[dict[str, Any], int]:
    """Generate one independent root world (or 4-way quad for dev/sealed_confirm) matching `target_regime`."""
    root_id = f"SC_{split.upper()}_{tier}_R{root_num:04d}"
    s = seed_cursor
    max_attempts = 6000
    for _ in range(max_attempts):
        s += 1
        rng = random.Random(s)
        base_spec, _y_star = _make_base_spec(
            rng, world_id=f"{root_id}__orig", root_id=root_id, split=split, tier=tier, G=G, T=T, seed=s
        )
        base_sol = solve_stagecraft_exact(base_spec, solution_limit=24, verify_every_solution=False)
        if not base_sol["is_sat"] or base_sol["truncated"]:
            continue

        sols = base_sol["solutions"]
        # Tailor to target_regime by adding a pivotal obligation (binding or voided)
        if target_regime == "UNSAT":
            if len(sols) > 6:
                continue
            # Try adding one binding obligation that kills ALL remaining solutions (while keeping local options legal)
            piv = None
            for i in range(G):
                for j in range(i + 1, G):
                    # Try forbid_pair or imply_pair killing all sols
                    vals_i = {sol[i] for sol in sols}
                    if len(vals_i) == 1:
                        oa = next(iter(vals_i))
                        vals_j = {sol[j] for sol in sols}
                        if len(vals_j) == 1:
                            ob_v = next(iter(vals_j))
                            cand = Obligation(src_g=i, tgt_g=j, kind="forbid_pair", opt_a=oa, opt_b=ob_v, binding=True)
                            test_spec = replace(
                                base_spec,
                                obligations=(*base_spec.obligations, cand),
                                pivotal_obl_idx=len(base_spec.obligations),
                                variant="orig_binding",
                            )
                            res = solve_stagecraft_exact(test_spec, solution_limit=2, verify_every_solution=False)
                            if not res["is_sat"]:
                                piv = cand
                                break
                if piv is not None:
                    break
            if piv is None:
                continue
            spec_bind = StagecraftSpec(
                world_id=f"{root_id}__orig_binding",
                root_id=root_id,
                split=split,
                tier=tier,
                variant="orig_binding",
                seed=s,
                G=G,
                T=T,
                K=NUM_CHOICES,
                scene_acts=base_spec.scene_acts,
                options=base_spec.options,
                goal_req_spools=base_spec.goal_req_spools,
                goal_forb_spools=base_spec.goal_forb_spools,
                obligations=(*base_spec.obligations, piv),
                pivotal_obl_idx=len(base_spec.obligations),
            )
            piv_void = Obligation(
                src_g=piv.src_g, tgt_g=piv.tgt_g, kind=piv.kind, opt_a=piv.opt_a, opt_b=piv.opt_b, binding=False
            )
            spec_void = StagecraftSpec(
                world_id=f"{root_id}__orig_voided",
                root_id=root_id,
                split=split,
                tier=tier,
                variant="orig_voided",
                seed=s,
                G=G,
                T=T,
                K=NUM_CHOICES,
                scene_acts=base_spec.scene_acts,
                options=base_spec.options,
                goal_req_spools=base_spec.goal_req_spools,
                goal_forb_spools=base_spec.goal_forb_spools,
                obligations=(*base_spec.obligations, piv_void),
                pivotal_obl_idx=len(base_spec.obligations),
            )
            primary_spec = spec_bind
            primary_res = solve_stagecraft_exact(spec_bind, solution_limit=24, verify_every_solution=True)
            void_res = solve_stagecraft_exact(spec_void, solution_limit=24, verify_every_solution=True)
            assert primary_res["regime"] == "UNSAT" and void_res["is_sat"]

        elif target_regime == "UNIQUE":
            if len(sols) < 2 or len(sols) > 10:
                continue
            # Find a binding obligation that cuts MULTIPLE -> UNIQUE
            # (so voiding it restores MULTIPLE -> strict counterfactual flip!)
            piv = None
            for i in range(G):
                for j in range(i + 1, G):
                    # Try imply_pair (y_i==a => y_j==b) or forbid_pair
                    for kind in ("forbid_pair", "imply_pair"):
                        oa = rng.randrange(NUM_CHOICES)
                        ob_v = rng.randrange(NUM_CHOICES)
                        cand = Obligation(src_g=i, tgt_g=j, kind=kind, opt_a=oa, opt_b=ob_v, binding=True)
                        kept = []
                        for sol in sols:
                            broken = (
                                (sol[i] == oa and sol[j] == ob_v)
                                if kind == "forbid_pair"
                                else (sol[i] == oa and sol[j] != ob_v)
                            )
                            if not broken:
                                kept.append(sol)
                        if len(kept) == 1:
                            piv = cand
                            break
                    if piv is not None:
                        break
                if piv is not None:
                    break
            if piv is None:
                continue
            spec_bind = StagecraftSpec(
                world_id=f"{root_id}__orig_binding",
                root_id=root_id,
                split=split,
                tier=tier,
                variant="orig_binding",
                seed=s,
                G=G,
                T=T,
                K=NUM_CHOICES,
                scene_acts=base_spec.scene_acts,
                options=base_spec.options,
                goal_req_spools=base_spec.goal_req_spools,
                goal_forb_spools=base_spec.goal_forb_spools,
                obligations=(*base_spec.obligations, piv),
                pivotal_obl_idx=len(base_spec.obligations),
            )
            piv_void = Obligation(
                src_g=piv.src_g, tgt_g=piv.tgt_g, kind=piv.kind, opt_a=piv.opt_a, opt_b=piv.opt_b, binding=False
            )
            spec_void = StagecraftSpec(
                world_id=f"{root_id}__orig_voided",
                root_id=root_id,
                split=split,
                tier=tier,
                variant="orig_voided",
                seed=s,
                G=G,
                T=T,
                K=NUM_CHOICES,
                scene_acts=base_spec.scene_acts,
                options=base_spec.options,
                goal_req_spools=base_spec.goal_req_spools,
                goal_forb_spools=base_spec.goal_forb_spools,
                obligations=(*base_spec.obligations, piv_void),
                pivotal_obl_idx=len(base_spec.obligations),
            )
            primary_spec = spec_bind
            primary_res = solve_stagecraft_exact(spec_bind, solution_limit=24, verify_every_solution=True)
            void_res = solve_stagecraft_exact(spec_void, solution_limit=24, verify_every_solution=True)
            assert primary_res["regime"] == "UNIQUE" and len(void_res["solutions"]) >= 2

        elif target_regime == "MULTIPLE":
            if not (3 <= len(sols) <= 16):
                continue
            # Find a binding obligation keeping 2 <= |Y*| <= 12 while strictly excluding >= 1 voided solution
            piv = None
            for i in range(G):
                for j in range(i + 1, G):
                    # Pick a pair present in at least one solution but not all
                    pair_counts: dict[tuple[int, int], int] = {}
                    for sol in sols:
                        pair_counts[(sol[i], sol[j])] = pair_counts.get((sol[i], sol[j]), 0) + 1
                    for (oa, ob_v), cnt in pair_counts.items():
                        rem = len(sols) - cnt
                        if 2 <= rem <= 12 and cnt >= 1:
                            piv = Obligation(src_g=i, tgt_g=j, kind="forbid_pair", opt_a=oa, opt_b=ob_v, binding=True)
                            break
                    if piv is not None:
                        break
                if piv is not None:
                    break
            if piv is None:
                continue
            spec_bind = StagecraftSpec(
                world_id=f"{root_id}__orig_binding",
                root_id=root_id,
                split=split,
                tier=tier,
                variant="orig_binding",
                seed=s,
                G=G,
                T=T,
                K=NUM_CHOICES,
                scene_acts=base_spec.scene_acts,
                options=base_spec.options,
                goal_req_spools=base_spec.goal_req_spools,
                goal_forb_spools=base_spec.goal_forb_spools,
                obligations=(*base_spec.obligations, piv),
                pivotal_obl_idx=len(base_spec.obligations),
            )
            piv_void = Obligation(
                src_g=piv.src_g, tgt_g=piv.tgt_g, kind=piv.kind, opt_a=piv.opt_a, opt_b=piv.opt_b, binding=False
            )
            spec_void = StagecraftSpec(
                world_id=f"{root_id}__orig_voided",
                root_id=root_id,
                split=split,
                tier=tier,
                variant="orig_voided",
                seed=s,
                G=G,
                T=T,
                K=NUM_CHOICES,
                scene_acts=base_spec.scene_acts,
                options=base_spec.options,
                goal_req_spools=base_spec.goal_req_spools,
                goal_forb_spools=base_spec.goal_forb_spools,
                obligations=(*base_spec.obligations, piv_void),
                pivotal_obl_idx=len(base_spec.obligations),
            )
            primary_spec = spec_bind
            primary_res = solve_stagecraft_exact(spec_bind, solution_limit=24, verify_every_solution=True)
            void_res = solve_stagecraft_exact(spec_void, solution_limit=24, verify_every_solution=True)
            assert primary_res["regime"] == "MULTIPLE" and len(void_res["solutions"]) > len(primary_res["solutions"])
        else:
            raise ValueError(f"Unknown target_regime: {target_regime}")

        # Verify canonical fingerprint uniqueness across ALL splits
        fp_bind = canonical_spec_fingerprint(spec_bind)
        fp_void = canonical_spec_fingerprint(spec_void)
        if fp_bind in seen_fps or fp_void in seen_fps:
            continue
        seen_fps.add(fp_bind)
        seen_fps.add(fp_void)

        # Build record
        if build_quad:
            para_rng = random.Random(s + 99991)
            spec_para_bind = make_paraphrase_spec(
                spec_bind, para_rng, world_id=f"{root_id}__para_binding", variant="para_binding"
            )
            spec_para_void = make_paraphrase_spec(
                spec_void, para_rng, world_id=f"{root_id}__para_voided", variant="para_voided"
            )
            # Sanity verify paraphrase semantic identity
            pb_res = solve_stagecraft_exact(spec_para_bind, solution_limit=24, verify_every_solution=False)
            pv_res = solve_stagecraft_exact(spec_para_void, solution_limit=24, verify_every_solution=False)
            assert set(pb_res["solutions"]) == set(primary_res["solutions"])
            assert set(pv_res["solutions"]) == set(void_res["solutions"])
            rec = {
                "root_id": root_id,
                "split": split,
                "tier": tier,
                "target_regime": target_regime,
                "seed": s,
                "fingerprint_binding": fp_bind,
                "fingerprint_voided": fp_void,
                "quad": {
                    "orig_binding": {
                        "spec": spec_bind,
                        "solutions": primary_res["solutions"],
                        "regime": primary_res["regime"],
                    },
                    "orig_voided": {
                        "spec": spec_void,
                        "solutions": void_res["solutions"],
                        "regime": void_res["regime"],
                    },
                    "para_binding": {
                        "spec": spec_para_bind,
                        "solutions": primary_res["solutions"],
                        "regime": primary_res["regime"],
                    },
                    "para_voided": {
                        "spec": spec_para_void,
                        "solutions": void_res["solutions"],
                        "regime": void_res["regime"],
                    },
                },
            }
        else:
            rec = {
                "root_id": root_id,
                "split": split,
                "tier": tier,
                "target_regime": target_regime,
                "seed": s,
                "fingerprint_binding": fp_bind,
                "fingerprint_voided": fp_void,
                "spec": primary_spec,
                "solutions": primary_res["solutions"],
                "regime": primary_res["regime"],
                "counterfactual_voided_spec": spec_void,
                "counterfactual_voided_solutions": void_res["solutions"],
                "counterfactual_voided_regime": void_res["regime"],
            }
        return rec, s

    raise RuntimeError(f"Failed to generate {target_regime} world for {tier} after {max_attempts} seeds")


# ---------------------------------------------------------------------------
# Stage 2 — Two-Genre Theatrical Narrative Renderer (Zero Privileged Leakage!)
# ---------------------------------------------------------------------------
def _obl_clause_text(ob: Obligation, *, style: str) -> str:
    ca, cb = EBR_REPRO_CHOICES[ob.opt_a], EBR_REPRO_CHOICES[ob.opt_b]
    if style == "chronicle":
        if ob.kind == "forbid_pair":
            return f"staging {ca} in Scene {ob.src_g + 1} prohibits staging {cb} in Scene {ob.tgt_g + 1}"
        if ob.kind == "imply_pair":
            return f"staging {ca} in Scene {ob.src_g + 1} mandates staging {cb} in Scene {ob.tgt_g + 1}"
        return f"Scene {ob.src_g + 1} and Scene {ob.tgt_g + 1} must pick distinct staging variants"
    else:
        if ob.kind == "forbid_pair":
            return f"assigning variant {ca} to Encounter {ob.src_g + 1} bars variant {cb} at Encounter {ob.tgt_g + 1}"
        if ob.kind == "imply_pair":
            return (
                f"assigning variant {ca} to Encounter {ob.src_g + 1} "
                f"compels variant {cb} at Encounter {ob.tgt_g + 1}"
            )
        return f"Encounter {ob.src_g + 1} cannot repeat the variant staged at Encounter {ob.tgt_g + 1}"


def render_stagecraft_narrative(spec: StagecraftSpec, *, genre: str = "chronicle") -> dict[str, Any]:
    """Render a StagecraftSpec into pure theatrical narrative prose with indexed sentences [S1]..[Sk].

    Two completely distinct cross-genre styles:
      - `chronicle` (orig): Backstage Chronicle Dispatch (1-hop authority roster + direct disposition).
      - `protocol`  (para): Formal Rigging & Cue Protocol (two-hop named cue-alias definitions +
        Act-End Quorum Ruling + reordered sections).
    Strictly ZERO privileged solver information!
    """
    bank = EBR_REPRO_WITNESSES[spec.seed % len(EBR_REPRO_WITNESSES)]
    sovereign, suspended, w1, w2 = bank
    sentences: list[str] = []

    if genre == "chronicle":
        sentences.append(
            f"BACKSTAGE CHRONICLE DISPATCH: Tonight's playbill spans {spec.G} scenes across {spec.T} acts "
            f"with four staging variants ({', '.join(EBR_REPRO_CHOICES)})."
        )
        req_names = ", ".join(EBR_REPRO_SPOOLS[s] for s in spec.goal_req_spools) or "none"
        forb_names = ", ".join(EBR_REPRO_SPOOLS[s] for s in spec.goal_forb_spools) or "none"
        sentences.append(
            f"CURTAIN CLIMAX GATE: By finale after Act {spec.T}, spools required active are [{req_names}]; "
            f"spools strictly forbidden are [{forb_names}]."
        )
        for g in range(spec.G):
            parts = []
            for c in range(spec.K):
                op = spec.options[g][c]
                cname = EBR_REPRO_CHOICES[c]
                if not op.legal:
                    parts.append(f"{cname} is barred locally")
                else:
                    tags = []
                    if op.req_spool >= 0:
                        tags.append(f"requires {EBR_REPRO_SPOOLS[op.req_spool]}")
                    if op.forb_spool >= 0:
                        tags.append(f"forbids {EBR_REPRO_SPOOLS[op.forb_spool]}")
                    if op.emit_spool >= 0:
                        tags.append(f"emits {EBR_REPRO_SPOOLS[op.emit_spool]}")
                    detail = " and ".join(tags) if tags else "unconditional"
                    parts.append(f"{cname} ({detail})")
            sentences.append(f"SCENE {g + 1} (Act {spec.scene_acts[g] + 1}): " + "; ".join(parts) + ".")
        sentences.append(
            f"AUTHORITY ROSTER: Only {sovereign} holds lawful power to uphold or repeal stage obligations; "
            f"{suspended} is suspended and every order by {suspended} is void."
        )
        for idx, ob in enumerate(spec.obligations):
            clause = _obl_clause_text(ob, style="chronicle")
            if ob.binding:
                sentences.append(
                    f"OBLIGATION #{idx + 1}: Morning ledger logged that {clause}; "
                    f"{suspended} tried to waive it, but because {suspended} is suspended, "
                    f"{sovereign} kept it BINDING tonight."
                )
            else:
                sentences.append(
                    f"OBLIGATION #{idx + 1}: Morning ledger logged that {clause}; "
                    f"before curtain {sovereign} signed an authenticated repeal rendering it VOIDED tonight."
                )
    elif genre == "protocol":
        # Two-hop named cue-alias protocol + quorum ruling (reordered relative to chronicle!)
        sentences.append(
            f"STAGE MANAGER RIGGING PROTOCOL: Production comprises {spec.T} sequential acts "
            f"totaling {spec.G} encounters with option palette {', '.join(EBR_REPRO_CHOICES)}."
        )
        sentences.append(
            f"QUORUM CHARTER: Named cue statutes bind tonight ONLY if jointly countersigned by BOTH {w1} and {w2}; "
            f"any statute lacking {w2}'s countersignature stands VOIDED."
        )
        # First define named cue aliases for every obligation
        alias_offset = spec.seed % len(EBR_REPRO_ALIASES)
        aliases = [EBR_REPRO_ALIASES[(alias_offset + i) % len(EBR_REPRO_ALIASES)] for i in range(len(spec.obligations))]
        for idx, ob in enumerate(spec.obligations):
            clause = _obl_clause_text(ob, style="protocol")
            sentences.append(f"STATUTE DEFINITION ({aliases[idx]}): Under {aliases[idx]}, {clause}.")
        # Then emit Act-End Quorum Rulings referencing ONLY the alias name (2-hop indirection!)
        for idx, ob in enumerate(spec.obligations):
            if ob.binding:
                sentences.append(
                    f"QUORUM RULING ({aliases[idx]}): Both {w1} and {w2} jointly countersigned {aliases[idx]}, "
                    f"ratifying {aliases[idx]} as strictly BINDING."
                )
            else:
                sentences.append(
                    f"QUORUM RULING ({aliases[idx]}): Only {w1} initialed {aliases[idx]} while {w2} declined, "
                    f"leaving {aliases[idx]} short of quorum and VOIDED."
                )
        # Encounters in protocol phrasing
        for g in range(spec.G):
            parts = []
            for c in range(spec.K):
                op = spec.options[g][c]
                cname = EBR_REPRO_CHOICES[c]
                if not op.legal:
                    parts.append(f"variant {cname} is closed")
                else:
                    tags = []
                    if op.req_spool >= 0:
                        tags.append(f"needs spool {EBR_REPRO_SPOOLS[op.req_spool]}")
                    if op.forb_spool >= 0:
                        tags.append(f"blocked by spool {EBR_REPRO_SPOOLS[op.forb_spool]}")
                    if op.emit_spool >= 0:
                        tags.append(f"triggers spool {EBR_REPRO_SPOOLS[op.emit_spool]}")
                    detail = ", ".join(tags) if tags else "open"
                    parts.append(f"variant {cname} [{detail}]")
            sentences.append(f"ENCOUNTER {g + 1} [Act {spec.scene_acts[g] + 1}]: " + " | ".join(parts) + ".")
        req_names = ", ".join(EBR_REPRO_SPOOLS[s] for s in spec.goal_req_spools) or "none"
        forb_names = ", ".join(EBR_REPRO_SPOOLS[s] for s in spec.goal_forb_spools) or "none"
        sentences.append(
            f"FINALE TERMINAL REQUIREMENT (Act {spec.T}): Must achieve spools [{req_names}] "
            f"while avoiding spools [{forb_names}]."
        )
    else:
        raise ValueError(f"Unknown narrative genre: {genre}")

    indexed = [{"sid": f"S{i + 1}", "text": s} for i, s in enumerate(sentences)]
    full_text = "\n".join(f"[{x['sid']}] {x['text']}" for x in indexed)
    return {
        "world_id": spec.world_id,
        "genre": genre,
        "sentences": indexed,
        "passage": full_text,
        "passage_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Full Split Generation & Serialization (with Sealed Confirm Separation!)
# ---------------------------------------------------------------------------
def _spec_to_dict(spec: StagecraftSpec) -> dict[str, Any]:
    return {
        "world_id": spec.world_id,
        "root_id": spec.root_id,
        "split": spec.split,
        "tier": spec.tier,
        "variant": spec.variant,
        "seed": spec.seed,
        "G": spec.G,
        "T": spec.T,
        "K": spec.K,
        "scene_acts": list(spec.scene_acts),
        "options": [[asdict(o) for o in row] for row in spec.options],
        "goal_req_spools": list(spec.goal_req_spools),
        "goal_forb_spools": list(spec.goal_forb_spools),
        "obligations": [asdict(ob) for ob in spec.obligations],
        "pivotal_obl_idx": spec.pivotal_obl_idx,
    }


def spec_from_dict(d: dict[str, Any]) -> StagecraftSpec:
    return StagecraftSpec(
        world_id=d["world_id"],
        root_id=d["root_id"],
        split=d["split"],
        tier=d["tier"],
        variant=d["variant"],
        seed=int(d["seed"]),
        G=int(d["G"]),
        T=int(d["T"]),
        K=int(d["K"]),
        scene_acts=tuple(int(x) for x in d["scene_acts"]),
        options=tuple(tuple(SceneOption(**o) for o in row) for row in d["options"]),
        goal_req_spools=tuple(int(x) for x in d["goal_req_spools"]),
        goal_forb_spools=tuple(int(x) for x in d["goal_forb_spools"]),
        obligations=tuple(Obligation(**ob) for ob in d["obligations"]),
        pivotal_obl_idx=int(d.get("pivotal_obl_idx", -1)),
    )


def build_stagecraft_splits(
    *,
    n_train_per_tier_regime: int = 80,  # 80 * 3 tiers * 3 regimes = 720 train roots (1440 with voided!)
    n_dev_per_tier_regime: int = 8,     # 8 * 3 * 3 = 72 independent dev roots (288 quad plays!)
    n_confirm_per_tier_regime: int = 8, # 8 * 3 * 3 = 72 independent sealed_confirm roots (288 quad plays!)
) -> dict[str, Any]:
    """Build strictly root-disjoint train / dev / sealed_confirm splits with canonical fingerprint audit."""
    seen_fps: set[str] = set()
    regimes = ("UNIQUE", "MULTIPLE", "UNSAT")
    out: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "sealed_confirm": []}

    for split, n_per, is_quad in (
        ("train", n_train_per_tier_regime, False),
        ("dev", n_dev_per_tier_regime, True),
        ("sealed_confirm", n_confirm_per_tier_regime, True),
    ):
        cursor = SPLIT_SEED_BANDS[split][0]
        root_num = 0
        for tier, G, T, _K in DEPTH_TIERS:
            for reg in regimes:
                for _ in range(n_per):
                    rec, cursor = generate_root_world_for_regime(
                        split, tier, G, T, reg, root_num, cursor, seen_fps, build_quad=is_quad
                    )
                    assert cursor <= SPLIT_SEED_BANDS[split][1], f"Seed band overflow for {split}"
                    out[split].append(rec)
                    root_num += 1

    # Verify strict fingerprint disjointness across all splits
    split_fps = {
        sp: {r["fingerprint_binding"] for r in rows} | {r["fingerprint_voided"] for r in rows}
        for sp, rows in out.items()
    }
    assert len(split_fps["train"] & split_fps["dev"]) == 0
    assert len(split_fps["train"] & split_fps["sealed_confirm"]) == 0
    assert len(split_fps["dev"] & split_fps["sealed_confirm"]) == 0

    return {
        "schema": "ebr_repro_01.stagecraft_splits.v1",
        "splits": out,
        "summary": {
            "train_roots": len(out["train"]),
            "dev_roots": len(out["dev"]),
            "sealed_confirm_roots": len(out["sealed_confirm"]),
            "total_unique_fingerprints": len(seen_fps),
            "all_splits_fingerprint_disjoint": True,
            "depth_tiers": [t[0] for t in DEPTH_TIERS],
            "seed_bands": SPLIT_SEED_BANDS,
        },
    }


def export_hrm_dataset_for_ebr(
    splits_bundle: dict[str, Any],
    output_dir: Path,
    *,
    num_perm_aug: int = 3,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Export compiled symbolic Stagecraft train & dev splits in official `wwillchen/ebr` HRM `.npy` format.

    Each multi-solution world stores ALL its valid solutions as consecutive rows of one puzzle
    (exact layout required by official Reverse SXM!). UNSAT worlds store 1 row with UNSAT_TOK labels.
    Both binding and counterfactual-voided train variants are included so models learn exact
    BINDING vs VOIDED semantics cleanly on train only (zero dev/sealed_confirm leakage!).
    """
    rng = random.Random(seed)
    stats: dict[str, Any] = {}

    # --- Train split ---
    train_inputs, train_labels = [], []
    puzzle_indices, group_indices = [0], [0]
    for rec in splits_bundle["splits"]["train"]:
        for spec_key, sols_key in (
            ("spec", "solutions"),
            ("counterfactual_voided_spec", "counterfactual_voided_solutions"),
        ):
            base_sp: StagecraftSpec = rec[spec_key]
            sols: list[tuple[int, ...]] = list(rec[sols_key])
            # 1 original + num_perm_aug meaning-preserving obligation permutations per group
            for aug_i in range(1 + num_perm_aug):
                sp = (
                    base_sp
                    if aug_i == 0
                    else make_paraphrase_spec(base_sp, rng, world_id=f"{base_sp.world_id}_aug{aug_i}", variant="aug")
                )
                inp = encode_spec_to_board(sp)
                if not sols:
                    train_inputs.append(inp)
                    train_labels.append(encode_label_to_board(sp, None))
                else:
                    for sol in sols[:16]:
                        train_inputs.append(inp)
                        train_labels.append(encode_label_to_board(sp, sol))
                puzzle_indices.append(len(train_inputs))
            group_indices.append(len(puzzle_indices) - 1)

    train_dir = output_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    tr_in_arr = np.stack(train_inputs).astype(np.int32)
    tr_lb_arr = np.stack(train_labels).astype(np.int32)
    tr_pi = np.asarray(puzzle_indices, dtype=np.int32)
    tr_gi = np.asarray(group_indices, dtype=np.int32)
    tr_pid = np.zeros(len(puzzle_indices) - 1, dtype=np.int32)
    np.save(train_dir / "all__inputs.npy", tr_in_arr)
    np.save(train_dir / "all__labels.npy", tr_lb_arr)
    np.save(train_dir / "all__puzzle_indices.npy", tr_pi)
    np.save(train_dir / "all__group_indices.npy", tr_gi)
    np.save(train_dir / "all__puzzle_identifiers.npy", tr_pid)
    tr_meta = {
        "pad_id": PAD_TOK,
        "ignore_label_id": 0,
        "blank_identifier_id": 0,
        "vocab_size": VOCAB_SIZE,
        "seq_len": BOARD_SEQ_LEN,
        "num_puzzle_identifiers": 1,
        "total_groups": len(group_indices) - 1,
        "total_puzzles": len(puzzle_indices) - 1,
        "mean_puzzle_examples": float(len(train_inputs)) / float(max(1, len(puzzle_indices) - 1)),
        "sets": ["all"],
        "total_samples": len(train_inputs),
    }
    (train_dir / "dataset.json").write_text(json.dumps(tr_meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    stats["train"] = tr_meta

    # --- Dev split (all 4 quad plays per dev root, 1 representative label row per play for in-loop loss;
    #     full multi-solution & verifier scoring runs on the structured StagecraftSpec objects!) ---
    dev_inputs, dev_labels = [], []
    dev_pi, dev_gi = [0], [0]
    for rec in splits_bundle["splits"]["dev"]:
        for qk in ("orig_binding", "orig_voided", "para_binding", "para_voided"):
            item = rec["quad"][qk]
            sp = item["spec"]
            sols = item["solutions"]
            dev_inputs.append(encode_spec_to_board(sp))
            dev_labels.append(encode_label_to_board(sp, sols[0] if sols else None))
            dev_pi.append(len(dev_inputs))
            dev_gi.append(len(dev_pi) - 1)

    dev_dir = output_dir / "test"
    dev_dir.mkdir(parents=True, exist_ok=True)
    np.save(dev_dir / "all__inputs.npy", np.stack(dev_inputs).astype(np.int32))
    np.save(dev_dir / "all__labels.npy", np.stack(dev_labels).astype(np.int32))
    np.save(dev_dir / "all__puzzle_indices.npy", np.asarray(dev_pi, dtype=np.int32))
    np.save(dev_dir / "all__group_indices.npy", np.asarray(dev_gi, dtype=np.int32))
    np.save(dev_dir / "all__puzzle_identifiers.npy", np.zeros(len(dev_inputs), dtype=np.int32))
    dev_meta = {
        "pad_id": PAD_TOK,
        "ignore_label_id": 0,
        "blank_identifier_id": 0,
        "vocab_size": VOCAB_SIZE,
        "seq_len": BOARD_SEQ_LEN,
        "num_puzzle_identifiers": 1,
        "total_groups": len(dev_gi) - 1,
        "total_puzzles": len(dev_pi) - 1,
        "mean_puzzle_examples": 1.0,
        "sets": ["all"],
        "total_samples": len(dev_inputs),
    }
    (dev_dir / "dataset.json").write_text(json.dumps(dev_meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    (output_dir / "identifiers.json").write_text('["<blank>"]\n', encoding="utf-8", newline="\n")
    stats["dev_hrm"] = dev_meta
    return stats


def serialize_splits_bundle(splits_bundle: dict[str, Any], work_dir: Path, receipt_dir: Path) -> dict[str, Any]:
    """Persist train/dev worlds and a strictly SEPARATE sealed_confirm vault (marked opened=false)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    receipt_dir.mkdir(parents=True, exist_ok=True)

    def _ser_row(rec: dict[str, Any]) -> dict[str, Any]:
        if "quad" in rec:
            return {
                "root_id": rec["root_id"],
                "split": rec["split"],
                "tier": rec["tier"],
                "target_regime": rec["target_regime"],
                "seed": rec["seed"],
                "fingerprint_binding": rec["fingerprint_binding"],
                "fingerprint_voided": rec["fingerprint_voided"],
                "quad": {
                    qk: {
                        "spec": _spec_to_dict(item["spec"]),
                        "solutions": [list(s) for s in item["solutions"]],
                        "regime": item["regime"],
                        "narrative": render_stagecraft_narrative(
                            item["spec"], genre="chronicle" if qk.startswith("orig") else "protocol"
                        ),
                    }
                    for qk, item in rec["quad"].items()
                },
            }
        return {
            "root_id": rec["root_id"],
            "split": rec["split"],
            "tier": rec["tier"],
            "target_regime": rec["target_regime"],
            "seed": rec["seed"],
            "fingerprint_binding": rec["fingerprint_binding"],
            "fingerprint_voided": rec["fingerprint_voided"],
            "spec": _spec_to_dict(rec["spec"]),
            "solutions": [list(s) for s in rec["solutions"]],
            "regime": rec["regime"],
            "narrative_chronicle": render_stagecraft_narrative(rec["spec"], genre="chronicle"),
            "narrative_protocol": render_stagecraft_narrative(rec["spec"], genre="protocol"),
            "counterfactual_voided_spec": _spec_to_dict(rec["counterfactual_voided_spec"]),
            "counterfactual_voided_solutions": [list(s) for s in rec["counterfactual_voided_solutions"]],
            "counterfactual_voided_regime": rec["counterfactual_voided_regime"],
            "counterfactual_voided_narrative_chronicle": render_stagecraft_narrative(
                rec["counterfactual_voided_spec"], genre="chronicle"
            ),
            "counterfactual_voided_narrative_protocol": render_stagecraft_narrative(
                rec["counterfactual_voided_spec"], genre="protocol"
            ),
        }

    train_doc = {
        "schema": "ebr_repro_01.stagecraft_train.v1",
        "roots": [_ser_row(r) for r in splits_bundle["splits"]["train"]],
    }
    dev_doc = {
        "schema": "ebr_repro_01.stagecraft_dev.v1",
        "roots": [_ser_row(r) for r in splits_bundle["splits"]["dev"]],
    }
    confirm_doc = {
        "schema": "ebr_repro_01.stagecraft_sealed_confirm.v1",
        "sealed": True,
        "opened": False,
        "roots": [_ser_row(r) for r in splits_bundle["splits"]["sealed_confirm"]],
    }

    p_train = work_dir / "stagecraft_train.json"
    p_dev = work_dir / "stagecraft_dev.json"
    p_confirm = work_dir / "stagecraft_sealed_confirm.json"
    p_train.write_text(json.dumps(train_doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    p_dev.write_text(json.dumps(dev_doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    p_confirm.write_text(json.dumps(confirm_doc, indent=1) + "\n", encoding="utf-8", newline="\n")

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    manifest = {
        "schema": "ebr_repro_01.stagecraft_dataset_manifest.v1",
        "summary": splits_bundle["summary"],
        "files": {
            "stagecraft_train.json": {"bytes": p_train.stat().st_size, "sha256": _sha(p_train)},
            "stagecraft_dev.json": {"bytes": p_dev.stat().st_size, "sha256": _sha(p_dev)},
            "stagecraft_sealed_confirm.json": {
                "bytes": p_confirm.stat().st_size,
                "sha256": _sha(p_confirm),
                "sealed": True,
                "opened": False,
            },
        },
    }
    (receipt_dir / "stagecraft_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


if __name__ == "__main__":
    t0 = time.perf_counter()
    bundle = build_stagecraft_splits(n_train_per_tier_regime=4, n_dev_per_tier_regime=2, n_confirm_per_tier_regime=2)
    print(f"Smoke generated in {time.perf_counter() - t0:.2f}s:", json.dumps(bundle["summary"], indent=2))
