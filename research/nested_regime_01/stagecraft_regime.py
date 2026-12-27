#!/usr/bin/env python3
"""CPU-First 3D Stagecraft Symbolic Regime Benchmark (v2) & Independent Exact Symbolic Oracle.

Three independently variable regime axes (18 cells total):
  - L in {1, 2, 3}: local constraint depth (sequential non-abelian D_4 corridor hops per Act)
  - G in {0, 1, 2}: global hypothesis revision depth (sequential BINDING cross-act overrides)
  - N in {"low", "high"}: nuisance rewrite complexity (canonical dialect & pad vs randomized
    invertible surface dialect bijection + random slot transposition + active-looking repealed
    DECOY_VOIDED clauses)

Every world is encoded losslessly as a pure discrete integer tensor of shape (14, 7)
carrying ZERO privileged solver metadata:
  row v in 0..13: (stage_id, gauge_id, tag0, val0, tag1, val1, meta_id)

`exact_solver(tokens)` parses ONLY those (14, 7) discrete tokens and computes:
  1. Exact per-step forward transitions: u_{a,0..3}, s_a = u_{a,3}, h_0 -> h_1 -> h_2.
  2. Exact backward symbolic obligations (inferred_L, inferred_G, pivotal_override_act,
     causally_active_acts, override_binding_flags).
  3. 4-way counterfactual + meaning-preserving rewrite quads (orig, cf, rewrite, rewrite_cf).

Disjoint fresh seed band strictly inside [1300001..1309999]:
  - train:          [1300001..1305999]
  - dev_regime_map: [1306801..1307999] (fresh untouched v2 band; zero overlap with v1 calibration)
  - sealed_confirm: [1308001..1309999] (reserved strictly unopened)
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Pure Discrete Token Vocabulary
# ---------------------------------------------------------------------------
NUM_ACTS = 3
NUM_CLASSES = 4
MAX_LOCAL_DEPTH = 3
SEQ_SLOTS = 14
FIELDS_PER_SLOT = 7  # (stage_id, gauge_id, tag0, val0, tag1, val1, meta_id)

L_VALUES: tuple[int, ...] = (1, 2, 3)
G_VALUES: tuple[int, ...] = (0, 1, 2)
N_VALUES: tuple[str, ...] = ("low", "high")

ALL_CELLS: tuple[tuple[int, int, str], ...] = tuple(
    (L, G, N) for L in L_VALUES for G in G_VALUES for N in N_VALUES
)

# Non-abelian Dihedral Group D_4 on {0, 1, 2, 3}:
#   0 = ID (inactive PASS hop for j > L)
#   1..3 = rotations r_1, r_2, r_3
#   4..7 = reflections s_0, s_1, s_2, s_3 (non-abelian: r_1 o s_0 != s_0 o r_1!)
D4_OPS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),  # 0: ID / PASS
    (1, 2, 3, 0),  # 1: r1
    (2, 3, 0, 1),  # 2: r2
    (3, 0, 1, 2),  # 3: r3
    (0, 3, 2, 1),  # 4: s0
    (1, 0, 3, 2),  # 5: s1
    (2, 1, 0, 3),  # 6: s2
    (3, 2, 1, 0),  # 7: s3
)

# 4 invertible surface dialect bijections over raw payload values 0..7
DIALECT_ENC: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7),  # gauge 0: canonical (N = low)
    (3, 4, 5, 6, 7, 0, 1, 2),  # gauge 1 (N = high)
    (5, 2, 7, 4, 1, 6, 3, 0),  # gauge 2 (N = high)
    (7, 6, 5, 4, 3, 2, 1, 0),  # gauge 3 (N = high)
)
DIALECT_DEC: tuple[tuple[int, ...], ...] = tuple(
    tuple(enc.index(y) for y in range(8)) for enc in DIALECT_ENC
)

NUM_STAGES = 14
NUM_GAUGES = 4
PAD_TAG = 8
PAD_VAL = 8
NUM_TAGS = 9    # 0..7 (active = gauge, decoy = (gauge + 4) % 8), 8 = PAD
NUM_VALS = 9    # 0..7 encoded payload, 8 = PAD
NUM_METAS = 4   # 0..3 benign surface metadata / paraphrase variant

# Fresh disjoint seed bands strictly inside [1300001..1309999]
SEED_BANDS: dict[str, tuple[int, int]] = {
    "train": (1_300_001, 1_305_999),
    "dev_regime_map": (1_306_801, 1_307_999),
    "sealed_confirm_reserved": (1_308_001, 1_309_999),
}


def cell_id_str(L: int, G: int, N: str) -> str:
    return f"L{L}_G{G}_N{N}"


@dataclass(frozen=True)
class ActSpec:
    act_id: int
    seed_val: int                     # used by act 0 (0..3); -1 for acts 1, 2
    hop_ops: tuple[int, int, int]     # D4 op IDs: 1..7 for j <= L, 0 (PASS) for j > L
    override_binding: bool            # act 0 True; act 1 iff G >= 1; act 2 iff G == 2
    override_rev_off: int             # 0..2 cyclic revision offset for acts 1, 2; 0 for act 0


@dataclass(frozen=True)
class StagecraftRegimeWorld:
    root_id: str
    split: str
    seed: int
    L: int
    G: int
    N: str
    acts: tuple[ActSpec, ActSpec, ActSpec]
    gauge_id: int                     # 0 for N=low; 1..3 for N=high
    slot_swaps: tuple[int, ...]       # length 14 binary swap mask (all 0 for N=low)
    decoy_raw_vals: tuple[int, ...]   # length 14 decoy payloads (8=PAD for N=low; 0..7 for N=high)
    meta_tags: tuple[int, ...]        # length 14 surface metadata tags in 0..3

    @property
    def cell_id(self) -> str:
        return cell_id_str(self.L, self.G, self.N)


@dataclass(frozen=True)
class OracleTrace:
    """Exact forward & backward symbolic solution derived SOLELY from the (14, 7) token tensor."""
    local_hops: tuple[tuple[int, int, int, int], ...]  # (3, 4): u_{a,0..3}
    local_states: tuple[int, int, int]                 # (s_0, s_1, s_2)
    global_hypotheses: tuple[int, int, int]            # (h_0, h_1, h_2)
    final_ruling: int                                  # h_2
    visit_targets: tuple[tuple[str, int, int], ...]    # 12 core visits v=1..12
    inferred_L: int
    inferred_G: int
    pivotal_override_act: int
    causally_active_acts: tuple[int, ...]
    override_binding_flags: tuple[bool, bool, bool]
    solve_ms: float


def encode_world_tokens(world: StagecraftRegimeWorld) -> np.ndarray:
    """Losslessly encode StagecraftRegimeWorld into a pure discrete (14, 7) int64 token tensor."""
    a0, a1, a2 = world.acts
    raw_vals = (
        a0.seed_val,
        a0.hop_ops[0],
        a0.hop_ops[1],
        a0.hop_ops[2],
        0,  # Act 0 INIT_RULING
        a1.hop_ops[0],
        a1.hop_ops[1],
        a1.hop_ops[2],
        (3 if a1.override_binding else 0) + a1.override_rev_off,
        a2.hop_ops[0],
        a2.hop_ops[1],
        a2.hop_ops[2],
        (3 if a2.override_binding else 0) + a2.override_rev_off,
        0,  # terminal query
    )
    g = world.gauge_id
    act_tag = g
    dec_tag = (g + 4) % 8
    enc_table = DIALECT_ENC[g]

    toks = np.zeros((SEQ_SLOTS, FIELDS_PER_SLOT), dtype=np.int64)
    for v in range(SEQ_SLOTS):
        enc_v = enc_table[raw_vals[v]]
        if world.N == "low":
            toks[v] = (v, g, act_tag, enc_v, PAD_TAG, PAD_VAL, world.meta_tags[v])
        else:
            dec_v = enc_table[world.decoy_raw_vals[v]]
            if world.slot_swaps[v] == 0:
                toks[v] = (v, g, act_tag, enc_v, dec_tag, dec_v, world.meta_tags[v])
            else:
                toks[v] = (v, g, dec_tag, dec_v, act_tag, enc_v, world.meta_tags[v])
    return toks


def exact_solver(tokens: np.ndarray) -> OracleTrace:
    """Independent exact symbolic oracle operating SOLELY on the (14, 7) discrete token tensor."""
    t0 = time.perf_counter()
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.shape != (SEQ_SLOTS, FIELDS_PER_SLOT):
        raise ValueError(f"Expected token shape {(SEQ_SLOTS, FIELDS_PER_SLOT)}, got {arr.shape}")

    # Step 1: Decode each stage payload strictly via gauge_id & active-tag verification
    raw = [0] * SEQ_SLOTS
    for v in range(SEQ_SLOTS):
        stage_id, g, tag0, val0, tag1, val1, _meta = (int(x) for x in arr[v])
        if stage_id != v:
            raise ValueError(f"Stage index mismatch at row {v}: got {stage_id}")
        if not (0 <= g < NUM_GAUGES):
            raise ValueError(f"Invalid dialect gauge {g}")
        act_tag = g
        is0 = tag0 == act_tag
        is1 = tag1 == act_tag
        if is0 == is1:
            raise ValueError(f"Ambiguous active tag at stage {v}: tags=({tag0},{tag1}), expected exactly one {act_tag}")
        enc_v = val0 if is0 else val1
        if not (0 <= enc_v < 8):
            raise ValueError(f"Invalid encoded payload {enc_v} at stage {v}")
        raw[v] = DIALECT_DEC[g][enc_v]

    # Step 2: Reconstruct exact symbolic Act operators & override gates
    seed_0 = raw[0]
    if not (0 <= seed_0 < NUM_CLASSES):
        raise ValueError(f"Invalid seed_0={seed_0}")
    ops = (
        (raw[1], raw[2], raw[3]),
        (raw[5], raw[6], raw[7]),
        (raw[9], raw[10], raw[11]),
    )
    ov1_code = raw[8]
    ov2_code = raw[12]
    if not (0 <= ov1_code < 6 and 0 <= ov2_code < 6):
        raise ValueError(f"Invalid override codes ({ov1_code}, {ov2_code})")
    bind1, rev1 = (ov1_code >= 3), (ov1_code % 3)
    bind2, rev2 = (ov2_code >= 3), (ov2_code % 3)

    # Step 3: Exact forward symbolic execution across all 3 coupled Acts
    u = seed_0
    lh0 = [u]
    for op in ops[0]:
        u = D4_OPS[op][u]
        lh0.append(u)
    s0 = lh0[3]
    h0 = s0

    u = h0
    lh1 = [u]
    for op in ops[1]:
        u = D4_OPS[op][u]
        lh1.append(u)
    s1 = lh1[3]
    h1 = (h0 + 1 + ((s1 + rev1) % 3)) % NUM_CLASSES if bind1 else h0

    u = h1
    lh2 = [u]
    for op in ops[2]:
        u = D4_OPS[op][u]
        lh2.append(u)
    s2 = lh2[3]
    h2 = (h1 + 1 + ((s2 + rev2) % 3)) % NUM_CLASSES if bind2 else h1

    visit_targets = (
        ("local", 0, lh0[1]),
        ("local", 0, lh0[2]),
        ("local", 0, lh0[3]),
        ("global", -1, h0),
        ("local", 1, lh1[1]),
        ("local", 1, lh1[2]),
        ("local", 1, lh1[3]),
        ("global", -1, h1),
        ("local", 2, lh2[1]),
        ("local", 2, lh2[2]),
        ("local", 2, lh2[3]),
        ("global", -1, h2),
    )

    # Step 4: Exact backward symbolic obligations
    inferred_L = sum(1 for op in ops[0] if op != 0)
    inferred_G = int(bind1) + int(bind2)
    if bind2:
        pivotal_act = 2
        active_acts: tuple[int, ...] = (0, 1, 2)
    elif bind1:
        pivotal_act = 1
        active_acts = (0, 1)
    else:
        pivotal_act = 1
        active_acts = (0,)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return OracleTrace(
        local_hops=(tuple(lh0), tuple(lh1), tuple(lh2)),
        local_states=(s0, s1, s2),
        global_hypotheses=(h0, h1, h2),
        final_ruling=h2,
        visit_targets=visit_targets,
        inferred_L=inferred_L,
        inferred_G=inferred_G,
        pivotal_override_act=pivotal_act,
        causally_active_acts=active_acts,
        override_binding_flags=(True, bind1, bind2),
        solve_ms=elapsed_ms,
    )


def semantic_fingerprint(world: StagecraftRegimeWorld) -> str:
    """Canonical SHA-256 over the nuisance-invariant symbolic semantics."""
    payload = {
        "L": world.L,
        "G": world.G,
        "acts": [asdict(a) for a in world.acts],
    }
    return hashlib.sha256(str(payload).encode("utf-8")).hexdigest()


def generate_world(seed: int, *, split: str, L: int, G: int, N: str, root_id: str) -> StagecraftRegimeWorld:
    """Generate one deterministic Stagecraft world in cell (L, G, N) with non-degenerate revisions."""
    rng = random.Random(seed)
    seed_0 = rng.randint(0, 3)

    def _sample_ops() -> tuple[int, int, int]:
        return (
            rng.randint(1, 7) if 1 <= L else 0,
            rng.randint(1, 7) if 2 <= L else 0,
            rng.randint(1, 7) if 3 <= L else 0,
        )

    ops0 = _sample_ops()
    ops1 = _sample_ops()
    ops2 = _sample_ops()

    u = seed_0
    for op in ops0:
        u = D4_OPS[op][u]
    h0 = u

    u = h0
    for op in ops1:
        u = D4_OPS[op][u]
    s1 = u
    rev1 = rng.randint(0, 2)
    h1 = (h0 + 1 + ((s1 + rev1) % 3)) % 4 if G >= 1 else h0

    u = h1
    for op in ops2:
        u = D4_OPS[op][u]
    s2 = u
    # Guarantee 3 distinct hypotheses (h0, h1, h2) when G == 2
    valid_rev2 = [r for r in (0, 1, 2) if (h1 + 1 + ((s2 + r) % 3)) % 4 != h0]
    rev2 = rng.choice(valid_rev2)

    acts = (
        ActSpec(act_id=0, seed_val=seed_0, hop_ops=ops0, override_binding=True, override_rev_off=0),
        ActSpec(act_id=1, seed_val=-1, hop_ops=ops1, override_binding=(G >= 1), override_rev_off=rev1),
        ActSpec(act_id=2, seed_val=-1, hop_ops=ops2, override_binding=(G == 2), override_rev_off=rev2),
    )

    if N == "low":
        gauge = 0
        swaps = (0,) * SEQ_SLOTS
        decoys = (PAD_VAL,) * SEQ_SLOTS
        metas = (0,) * SEQ_SLOTS
    else:
        gauge = rng.randint(1, 3)
        swaps = tuple(rng.randint(0, 1) for _ in range(SEQ_SLOTS))
        decoys = tuple(rng.randint(0, 7) for _ in range(SEQ_SLOTS))
        metas = tuple(rng.randint(0, NUM_METAS - 1) for _ in range(SEQ_SLOTS))

    return StagecraftRegimeWorld(
        root_id=root_id,
        split=split,
        seed=seed,
        L=L,
        G=G,
        N=N,
        acts=acts,
        gauge_id=gauge,
        slot_swaps=swaps,
        decoy_raw_vals=decoys,
        meta_tags=metas,
    )


def make_counterfactual_world(world: StagecraftRegimeWorld) -> StagecraftRegimeWorld:
    """Flip the single pivotal authority gate (BINDING <-> VOIDED) so final_ruling strictly changes."""
    a0, a1, a2 = world.acts
    if world.G == 0:
        new_a1 = ActSpec(**{**asdict(a1), "override_binding": True})
        new_acts, new_G = (a0, new_a1, a2), 1
    elif world.G == 1:
        new_a1 = ActSpec(**{**asdict(a1), "override_binding": False})
        new_acts, new_G = (a0, new_a1, a2), 0
    else:
        new_a2 = ActSpec(**{**asdict(a2), "override_binding": False})
        new_acts, new_G = (a0, a1, new_a2), 1

    return StagecraftRegimeWorld(
        root_id=world.root_id,
        split=world.split,
        seed=world.seed,
        L=world.L,
        G=new_G,
        N=world.N,
        acts=new_acts,
        gauge_id=world.gauge_id,
        slot_swaps=world.slot_swaps,
        decoy_raw_vals=world.decoy_raw_vals,
        meta_tags=world.meta_tags,
    )


def make_rewrite_world(world: StagecraftRegimeWorld, rewrite_seed: int) -> StagecraftRegimeWorld:
    """Apply a meaning-preserving nuisance surface rewrite matching tier N."""
    rng = random.Random(rewrite_seed)
    if world.N == "low":
        new_metas = tuple((m + 1) % 2 for m in world.meta_tags)
        return StagecraftRegimeWorld(
            root_id=world.root_id,
            split=world.split,
            seed=world.seed,
            L=world.L,
            G=world.G,
            N=world.N,
            acts=world.acts,
            gauge_id=world.gauge_id,
            slot_swaps=world.slot_swaps,
            decoy_raw_vals=world.decoy_raw_vals,
            meta_tags=new_metas,
        )

    other_gauges = [g for g in (1, 2, 3) if g != world.gauge_id]
    new_gauge = rng.choice(other_gauges)
    new_swaps = tuple(1 - s if rng.random() < 0.7 else s for s in world.slot_swaps)
    new_decoys = tuple(rng.randint(0, 7) for _ in range(SEQ_SLOTS))
    new_metas = tuple(rng.randint(0, NUM_METAS - 1) for _ in range(SEQ_SLOTS))
    return StagecraftRegimeWorld(
        root_id=world.root_id,
        split=world.split,
        seed=world.seed,
        L=world.L,
        G=world.G,
        N=world.N,
        acts=world.acts,
        gauge_id=new_gauge,
        slot_swaps=new_swaps,
        decoy_raw_vals=new_decoys,
        meta_tags=new_metas,
    )


@dataclass
class QuadBundle:
    """Verified 4-way counterfactual + rewrite quad for one independent root."""
    root_id: str
    cell_id: str
    L: int
    G: int
    N: str
    orig_tokens: np.ndarray
    cf_tokens: np.ndarray
    rewrite_tokens: np.ndarray
    rewrite_cf_tokens: np.ndarray
    orig_trace: OracleTrace
    cf_trace: OracleTrace
    rewrite_trace: OracleTrace
    rewrite_cf_trace: OracleTrace


def build_quad(world: StagecraftRegimeWorld) -> QuadBundle:
    cf_world = make_counterfactual_world(world)
    rw_world = make_rewrite_world(world, world.seed * 31 + 7919)
    rw_cf_world = StagecraftRegimeWorld(
        root_id=cf_world.root_id,
        split=cf_world.split,
        seed=cf_world.seed,
        L=cf_world.L,
        G=cf_world.G,
        N=cf_world.N,
        acts=cf_world.acts,
        gauge_id=rw_world.gauge_id,
        slot_swaps=rw_world.slot_swaps,
        decoy_raw_vals=rw_world.decoy_raw_vals,
        meta_tags=rw_world.meta_tags,
    )

    orig_toks = encode_world_tokens(world)
    cf_toks = encode_world_tokens(cf_world)
    rw_toks = encode_world_tokens(rw_world)
    rw_cf_toks = encode_world_tokens(rw_cf_world)

    tr_orig = exact_solver(orig_toks)
    tr_cf = exact_solver(cf_toks)
    tr_rw = exact_solver(rw_toks)
    tr_rw_cf = exact_solver(rw_cf_toks)

    assert tr_orig.final_ruling != tr_cf.final_ruling
    assert tr_orig.final_ruling == tr_rw.final_ruling
    assert tr_orig.local_hops == tr_rw.local_hops
    assert tr_orig.global_hypotheses == tr_rw.global_hypotheses
    assert tr_cf.final_ruling == tr_rw_cf.final_ruling
    assert tr_orig.inferred_L == world.L and tr_orig.inferred_G == world.G

    return QuadBundle(
        root_id=world.root_id,
        cell_id=world.cell_id,
        L=world.L,
        G=world.G,
        N=world.N,
        orig_tokens=orig_toks,
        cf_tokens=cf_toks,
        rewrite_tokens=rw_toks,
        rewrite_cf_tokens=rw_cf_toks,
        orig_trace=tr_orig,
        cf_trace=tr_cf,
        rewrite_trace=tr_rw,
        rewrite_cf_trace=tr_rw_cf,
    )


def generate_split_datasets(
    *,
    train_roots_per_cell: int = 220,
    dev_roots_per_cell: int = 36,
) -> dict[str, Any]:
    """Generate strictly semantic-fingerprint-disjoint train and dev_regime_map splits."""
    seen_fps: set[str] = set()
    train_worlds: list[StagecraftRegimeWorld] = []
    train_tokens_list: list[np.ndarray] = []
    train_traces: list[OracleTrace] = []

    train_lo, train_hi = SEED_BANDS["train"]
    cur_seed = train_lo
    for L, G, N in ALL_CELLS:
        count = 0
        while count < train_roots_per_cell:
            if cur_seed > train_hi:
                raise RuntimeError("Exhausted train seed band")
            rid = f"nr01_tr_{cell_id_str(L, G, N)}_{count:04d}"
            w = generate_world(cur_seed, split="train", L=L, G=G, N=N, root_id=rid)
            cur_seed += 1
            fp = semantic_fingerprint(w)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            toks = encode_world_tokens(w)
            tr = exact_solver(toks)
            train_worlds.append(w)
            train_tokens_list.append(toks)
            train_traces.append(tr)
            count += 1

    train_fps = set(seen_fps)
    dev_quads: list[QuadBundle] = []
    dev_fps: set[str] = set()
    dev_lo, dev_hi = SEED_BANDS["dev_regime_map"]
    cur_seed = dev_lo
    for L, G, N in ALL_CELLS:
        count = 0
        while count < dev_roots_per_cell:
            if cur_seed > dev_hi:
                raise RuntimeError("Exhausted dev_regime_map seed band")
            rid = f"nr01_dev_{cell_id_str(L, G, N)}_{count:04d}"
            w = generate_world(cur_seed, split="dev_regime_map", L=L, G=G, N=N, root_id=rid)
            cur_seed += 1
            fp = semantic_fingerprint(w)
            if fp in seen_fps:
                continue
            seen_fps.add(fp)
            dev_fps.add(fp)
            dev_quads.append(build_quad(w))
            count += 1

    assert len(train_fps & dev_fps) == 0, "Train/Dev semantic fingerprint overlap!"
    return {
        "train_worlds": train_worlds,
        "train_tokens": np.stack(train_tokens_list, axis=0),
        "train_traces": train_traces,
        "dev_quads": dev_quads,
        "manifest": {
            "benchmark_version": "Stagecraft-3D-Regime-v2",
            "train_roots": len(train_worlds),
            "dev_roots": len(dev_quads),
            "dev_quad_plays": len(dev_quads) * 4,
            "num_cells": len(ALL_CELLS),
            "train_roots_per_cell": train_roots_per_cell,
            "dev_roots_per_cell": dev_roots_per_cell,
            "train_dev_fingerprint_overlap": 0,
            "train_seed_band": list(SEED_BANDS["train"]),
            "dev_seed_band": list(SEED_BANDS["dev_regime_map"]),
            "sealed_confirm_band": list(SEED_BANDS["sealed_confirm_reserved"]),
            "sealed_confirm_opened": False,
        },
    }
