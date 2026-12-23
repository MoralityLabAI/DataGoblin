"""Exact Loop Schedule Algebra (LSA) specifications, depth-shift generators,
and instrumented trace verifiers for the 7-arm Nested Meta-Coda 100M Tournament.

All 7 arms share EXACTLY 14 unique physical blocks (0..13) and 24 logical visits
at nominal training depth (k_outer=2, k_inner=2):

  Arm                       Family        LSA Word               Physical Order (len 24)
  ------------------------  ------------  ---------------------  ------------------------------------------------
  direct                    direct        P1(A5B5)^2Y2D1         [0, 1..10, 1..10, 11, 12, 13]
  a2                        a2            P1A5^2B5^2Y2D1         [0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]
  flat_matched              flat_matched  P1 A2^4 B3^2 M1^2 C7   [0, (1,2)*4, (3,4,5)*2, 6,6, 7..13]
  nested_ce                 nested        P1((A2)^2 B3 M1)^2 C7  [0, (1,2,1,2,3,4,5,6)*2, 7..13]
  nested_generic_aux        nested        P1((A2)^2 B3 M1)^2 C7  [0, (1,2,1,2,3,4,5,6)*2, 7..13]
  nested_bpd_metacoda       nested        P1((A2)^2 B3 M1)^2 C7  [0, (1,2,1,2,3,4,5,6)*2, 7..13]
  nested_shuffled_credit    nested        P1((A2)^2 B3 M1)^2 C7  [0, (1,2,1,2,3,4,5,6)*2, 7..13]

Crucial control invariant:
  `flat_matched` and every `nested_*` arm have IDENTICAL physical block ownership
  (P=0, A={1,2}, B={3,4,5}, M={6}, C={7..13}) AND IDENTICAL visit counts per block
  ({0:1, 1:4, 2:4, 3:2, 4:2, 5:2, 6:2, 7..13:1}) at nominal depth AND at every
  (k_outer, k_inner) depth shift. This isolates nested ordering cleanly.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from typing import Any

NUM_PHYSICAL_BLOCKS = 14
NOMINAL_TOTAL_VISITS = 24
NOMINAL_K_OUTER = 2
NOMINAL_K_INNER = 2


@dataclass(frozen=True)
class ArmSpec:
    name: str
    family: str  # direct | a2 | flat_matched | nested
    lsa_word: str
    supervision: str  # ordinary_ce | generic_aux | bpd_metacoda | shuffled_credit
    description: str


TOURNAMENT_ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        name="direct",
        family="direct",
        lsa_word="P1(A5B5)^2Y2D1",
        supervision="ordinary_ce",
        description="Aleph/BabyGoblin reference two-pass core (gap 10), ordinary terminal CE.",
    ),
    ArmSpec(
        name="a2",
        family="a2",
        lsa_word="P1A5^2B5^2Y2D1",
        supervision="ordinary_ce",
        description="Grouped two-pass core (gap 5), ordinary terminal CE.",
    ),
    ArmSpec(
        name="flat_matched",
        family="flat_matched",
        lsa_word="P1A2^4B3^2M1^2C7",
        supervision="ordinary_ce",
        description="Flattened matched control: exact same parameter ownership and block visit counts as nested, ordinary CE.",
    ),
    ArmSpec(
        name="nested_ce",
        family="nested",
        lsa_word="P1((A2)^2B3M1)^2C7",
        supervision="ordinary_ce",
        description="Nested fast/slow recurrence with fixed outer-loop meta-coda M1, ordinary terminal CE only.",
    ),
    ArmSpec(
        name="nested_generic_aux",
        family="nested",
        lsa_word="P1((A2)^2B3M1)^2C7",
        supervision="generic_aux",
        description="Nested recurrence with generic uniform intermediate-visit LM auxiliary CE at matched aux-loss budget.",
    ),
    ArmSpec(
        name="nested_bpd_metacoda",
        family="nested",
        lsa_word="P1((A2)^2B3M1)^2C7",
        supervision="bpd_metacoda",
        description="Nested recurrence with BPD-informed visit credit and explicit observable M1 progress/uncertainty supervision.",
    ),
    ArmSpec(
        name="nested_shuffled_credit",
        family="nested",
        lsa_word="P1((A2)^2B3M1)^2C7",
        supervision="shuffled_credit",
        description="Wrong-visit / shuffled-credit control: exact same auxiliary-loss budget and marginal target distribution as BPD.",
    ),
)

ARM_BY_NAME: dict[str, ArmSpec] = {spec.name: spec for spec in TOURNAMENT_ARMS}
ARM_NAMES: tuple[str, ...] = tuple(spec.name for spec in TOURNAMENT_ARMS)


def depth_shifted_order(family: str, *, k_outer: int = NOMINAL_K_OUTER, k_inner: int = NOMINAL_K_INNER) -> tuple[int, ...]:
    """Generate the exact physical block execution order for a schedule family and loop depths.

    At nominal depth (k_outer=2, k_inner=2), every family has 14 unique blocks and 24 visits.
    Under depth shifts:
      - direct:       P1 (A5 B5)^(k_outer) Y2 D1
      - a2:           P1 A5^(k_outer) B5^(k_outer) Y2 D1
      - flat_matched: P1 A2^(k_outer * k_inner) B3^(k_outer) M1^(k_outer) C7
      - nested:       P1 ((A2)^(k_inner) B3 M1)^(k_outer) C7
    Note that flat_matched and nested preserve IDENTICAL per-block visit counts for all (k_outer, k_inner).
    """
    if k_outer < 1 or k_inner < 1:
        raise ValueError(f"Loop depths must be >= 1, got k_outer={k_outer}, k_inner={k_inner}")

    if family == "direct":
        return (0,) + tuple(range(1, 11)) * k_outer + (11, 12, 13)
    if family == "a2":
        return (0,) + tuple(range(1, 6)) * k_outer + tuple(range(6, 11)) * k_outer + (11, 12, 13)
    if family == "flat_matched":
        return (
            (0,)
            + (1, 2) * (k_outer * k_inner)
            + (3, 4, 5) * k_outer
            + (6,) * k_outer
            + tuple(range(7, 14))
        )
    if family == "nested":
        cycle = (1, 2) * k_inner + (3, 4, 5) + (6,)
        return (0,) + cycle * k_outer + tuple(range(7, 14))
    raise ValueError(f"Unknown schedule family: {family!r}")


def get_arm_spec(arm: str) -> ArmSpec:
    if arm not in ARM_BY_NAME:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARM_NAMES}")
    return ARM_BY_NAME[arm]


def get_arm_order(arm: str, *, k_outer: int = NOMINAL_K_OUTER, k_inner: int = NOMINAL_K_INNER) -> tuple[int, ...]:
    return depth_shifted_order(get_arm_spec(arm).family, k_outer=k_outer, k_inner=k_inner)


def nested_cycle_boundaries(*, k_outer: int = NOMINAL_K_OUTER, k_inner: int = NOMINAL_K_INNER) -> list[dict[str, Any]]:
    """Return exact visit indices for each outer cycle of P1((A2)^(k_inner) B3 M1)^(k_outer) C7.

    Each cycle dict records:
      - cycle_idx: 0-based outer cycle index (0..k_outer-1)
      - entry_visit: visit index right before this cycle begins (0 for cycle 0, previous M1 visit for cycle >= 1)
      - a_pass_ends: visit indices at the end of each inner A2 pass (length k_inner)
      - b_end: visit index at the end of integrator B3
      - m_visit: visit index of outer-loop boundary meta-coda M1 (physical block 6)
    """
    cycles: list[dict[str, Any]] = []
    pos = 1  # visit 0 is prelude P1
    prev_boundary = 0
    for c in range(k_outer):
        a_ends: list[int] = []
        for _ in range(k_inner):
            pos += 2  # blocks 1, 2
            a_ends.append(pos - 1)
        pos += 3  # blocks 3, 4, 5
        b_end = pos - 1
        m_visit = pos  # block 6
        pos += 1
        cycles.append({
            "cycle_idx": c,
            "entry_visit": prev_boundary,
            "a_pass_ends": a_ends,
            "a_end": a_ends[-1],
            "b_end": b_end,
            "m_visit": m_visit,
        })
        prev_boundary = m_visit
    return cycles


def metacoda_visit_indices(family: str, *, k_outer: int = NOMINAL_K_OUTER, k_inner: int = NOMINAL_K_INNER) -> tuple[int, ...]:
    """Visit indices where physical block 6 (M1) executes (empty for direct/a2 where block 6 is core B)."""
    if family not in ("nested", "flat_matched"):
        return ()
    order = depth_shifted_order(family, k_outer=k_outer, k_inner=k_inner)
    return tuple(vi for vi, bid in enumerate(order) if bid == 6)


def nested_stage_visits(*, k_outer: int = NOMINAL_K_OUTER, k_inner: int = NOMINAL_K_INNER) -> tuple[int, ...]:
    """The 2 * k_outer canonical stage boundaries (A2_end, M1_end per outer cycle) in nested order.

    At nominal (k_outer=2, k_inner=2): (4, 8, 12, 16).
    """
    out: list[int] = []
    for cyc in nested_cycle_boundaries(k_outer=k_outer, k_inner=k_inner):
        out.append(int(cyc["a_end"]))
        out.append(int(cyc["m_visit"]))
    return tuple(out)


def block_role(family: str, block_id: int) -> str:
    if not (0 <= block_id < NUM_PHYSICAL_BLOCKS):
        raise ValueError(f"block_id out of range 0..13: {block_id}")
    if family in ("direct", "a2"):
        if block_id == 0:
            return "P"
        if 1 <= block_id <= 5:
            return "A"
        if 6 <= block_id <= 10:
            return "B"
        if block_id in (11, 12):
            return "Y"
        return "D"
    if family in ("flat_matched", "nested"):
        if block_id == 0:
            return "P"
        if block_id in (1, 2):
            return "A"
        if block_id in (3, 4, 5):
            return "B"
        if block_id == 6:
            return "M"
        return "C"
    raise ValueError(f"Unknown family: {family!r}")


def expected_visit_counts(family: str, *, k_outer: int = NOMINAL_K_OUTER, k_inner: int = NOMINAL_K_INNER) -> dict[int, int]:
    order = depth_shifted_order(family, k_outer=k_outer, k_inner=k_inner)
    c = Counter(order)
    return {bid: c[bid] for bid in range(NUM_PHYSICAL_BLOCKS)}


def assert_and_trace(
    arm: str,
    net: Any,
    executed_visits: list[dict[str, Any]],
    *,
    k_outer: int = NOMINAL_K_OUTER,
    k_inner: int = NOMINAL_K_INNER,
) -> dict[str, Any]:
    """Verify executed block-visit trace matches the LSA spec and shared weights reuse identical tensors."""
    spec = get_arm_spec(arm)
    expected = list(get_arm_order(arm, k_outer=k_outer, k_inner=k_inner))
    actual_ids = [int(v["block_id"]) for v in executed_visits]
    if actual_ids != expected:
        raise AssertionError(
            f"schedule trace mismatch for {arm} (k_outer={k_outer}, k_inner={k_inner}): "
            f"actual={actual_ids} != expected={expected}"
        )
    if k_outer == NOMINAL_K_OUTER and k_inner == NOMINAL_K_INNER and len(actual_ids) != NOMINAL_TOTAL_VISITS:
        raise AssertionError(f"expected {NOMINAL_TOTAL_VISITS} nominal visits, got {len(actual_ids)}")

    counts = Counter(actual_ids)
    if set(counts.keys()) != set(range(NUM_PHYSICAL_BLOCKS)):
        raise AssertionError(f"expected all 14 unique blocks 0..13, got {sorted(counts.keys())}")
    exp_counts = expected_visit_counts(spec.family, k_outer=k_outer, k_inner=k_inner)
    if dict(counts) != exp_counts:
        raise AssertionError(f"visit counts mismatch for {arm}: got {dict(counts)} != expected {exp_counts}")

    seen_identities: dict[int, tuple[int, int]] = {}
    visit_positions: dict[int, list[int]] = {}
    for pos, v in enumerate(executed_visits):
        bid = int(v["block_id"])
        sig = (int(v["param_id_n1"]), int(v["param_id_down"]))
        blk = net.blocks[bid]
        n1_obj = blk.input_layernorm if hasattr(blk, "input_layernorm") else blk.n1
        down_obj = blk.down_proj.weight if hasattr(blk, "down_proj") else blk.down.weight
        expected_sig = (id(n1_obj), id(down_obj))
        if sig != expected_sig:
            raise AssertionError(f"visit {pos} block {bid} parameter identity mismatch")
        if bid in seen_identities:
            if seen_identities[bid] != sig:
                raise AssertionError(f"shared block {bid} did not reuse identical parameter tensors across visits")
        else:
            seen_identities[bid] = sig
        visit_positions.setdefault(bid, []).append(pos)

    gaps: dict[str, list[int]] = {}
    for bid in sorted(visit_positions):
        ps = visit_positions[bid]
        if len(ps) > 1:
            gaps[str(bid)] = [ps[i + 1] - ps[i] for i in range(len(ps) - 1)]

    payload: dict[str, Any] = {
        "schema": "nested_metacoda.schedule_trace.v1",
        "arm": spec.name,
        "family": spec.family,
        "lsa_word": spec.lsa_word,
        "supervision": spec.supervision,
        "k_outer": k_outer,
        "k_inner": k_inner,
        "expected_order": expected,
        "actual_order": actual_ids,
        "total_visits": len(actual_ids),
        "unique_physical_blocks": len(counts),
        "visit_counts": {str(k): counts[k] for k in sorted(counts)},
        "visit_gaps": gaps,
        "metacoda_visits": list(metacoda_visit_indices(spec.family, k_outer=k_outer, k_inner=k_inner)),
        "shared_weight_identity_verified": True,
        "role_sequence": [block_role(spec.family, b) for b in actual_ids],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    return payload
