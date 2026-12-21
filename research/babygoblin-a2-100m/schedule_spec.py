"""Exact core-visit schedule definitions and instrumented trace verifier for BabyGoblin Direct vs A2.

Pinned reference:
  MoralityLabAI/DataGoblin@13abc33a2a0c7db37442d3b273bb98b98d6034c8:training/reports/2026-12-20_aleph_loop_tournament.md
  - Direct (BASE): P1 (A5 B5)^2 Y2 D1 -> [0, 1..10, 1..10, 11, 12, 13]
  - A2 (grouped):  P1 A5^2 B5^2 Y2 D1 -> [0, 1..5, 1..5, 6..10, 6..10, 11, 12, 13]
Both share the exact same 14 physical blocks (1 prelude, 10 shared core, 3 coda),
24 executed visits, 20 core visits, 2 visits per core block, and tied vocabulary head.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

DIRECT_ORDER: tuple[int, ...] = (0, *range(1, 11), *range(1, 11), 11, 12, 13)
A2_ORDER: tuple[int, ...] = (0, *range(1, 6), *range(1, 6), *range(6, 11), *range(6, 11), 11, 12, 13)

SCHEDULES: dict[str, tuple[int, ...]] = {
    "direct": DIRECT_ORDER,
    "a2": A2_ORDER,
}

LSA_WORDS: dict[str, str] = {
    "direct": "P1(A5B5)^2Y2D1",
    "a2": "P1A5^2B5^2Y2D1",
}


def get_schedule(name: str) -> tuple[int, ...]:
    if name not in SCHEDULES:
        raise ValueError(f"unknown schedule {name!r}; expected one of {tuple(SCHEDULES)}")
    return SCHEDULES[name]


def _bank_label(block_id: int) -> str:
    if block_id == 0:
        return "P"
    if 1 <= block_id <= 5:
        return "A"
    if 6 <= block_id <= 10:
        return "B"
    if block_id in (11, 12):
        return "Y"
    if block_id == 13:
        return "D"
    raise ValueError(f"unexpected block_id {block_id}")


def assert_and_trace(name: str, net: Any, executed_visits: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify executed block-visit trace matches specification and shared weights are reused by identity."""
    expected = list(get_schedule(name))
    actual_ids = [int(v["block_id"]) for v in executed_visits]
    if actual_ids != expected:
        raise AssertionError(f"schedule trace mismatch for {name}: actual={actual_ids} != expected={expected}")
    if len(actual_ids) != 24:
        raise AssertionError(f"expected 24 executed visits, got {len(actual_ids)}")
    if actual_ids[0] != 0 or actual_ids[-3:] != [11, 12, 13]:
        raise AssertionError(f"prelude/coda mismatch: {actual_ids}")

    counts = Counter(actual_ids)
    for core_id in range(1, 11):
        if counts[core_id] != 2:
            raise AssertionError(f"core block {core_id} visited {counts[core_id]} times (expected 2)")
    for shell_id in (0, 11, 12, 13):
        if counts[shell_id] != 1:
            raise AssertionError(f"shell/coda block {shell_id} visited {counts[shell_id]} times (expected 1)")

    # Verify object-identity weight sharing across visits of every core block
    seen_identities: dict[int, tuple[int, int]] = {}
    distances: dict[int, int] = {}
    first_pos: dict[int, int] = {}
    for pos, v in enumerate(executed_visits):
        bid = int(v["block_id"])
        sig = (int(v["param_id_n1"]), int(v["param_id_down"]))
        expected_sig = (id(net.blocks[bid].n1.weight if hasattr(net.blocks[bid].n1, "weight") else net.blocks[bid].n1), id(net.blocks[bid].down.weight))
        if sig != expected_sig:
            raise AssertionError(f"visit {pos} block {bid} parameter identity mismatch")
        if bid in seen_identities:
            if seen_identities[bid] != sig:
                raise AssertionError(f"shared block {bid} did not reuse identical parameter tensors across visits")
            distances[bid] = pos - first_pos[bid]
        else:
            seen_identities[bid] = sig
            first_pos[bid] = pos

    expected_gap = 10 if name == "direct" else 5
    if set(distances.values()) != {expected_gap}:
        raise AssertionError(f"visit distance mismatch for {name}: got {distances}, expected all {expected_gap}")

    payload = {
        "schema": "babygoblin.schedule_trace.v1",
        "schedule_name": name,
        "lsa_word": LSA_WORDS[name],
        "expected_order": expected,
        "actual_order": actual_ids,
        "total_visits": len(actual_ids),
        "core_visits": sum(counts[i] for i in range(1, 11)),
        "unique_physical_blocks": len(counts),
        "visit_counts": {str(k): counts[k] for k in sorted(counts)},
        "visit_distances": {str(k): distances[k] for k in sorted(distances)},
        "shared_weight_identity_verified": True,
        "bank_sequence": [_bank_label(b) for b in actual_ids],
        "visits": executed_visits,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    return payload
