"""AGONIST-11 Replay Fixtures (Design-Only, Zero Execution).

Defines 6 deterministic host-contention regimes — explicitly modeling today's saturated
RAM + CPU + competing-ECDSA environment where **leaving the machine alone (`WAIT`) is the
optimal action** — plus anti-duplication / masking / downshift control fixture specs.

Data hygiene:
  - Reuses AGONIST-10's 12 fresh train/dev contested-authority fixtures (`8` train + `4` dev).
  - ZERO EvalMath held-out answers, ZERO `BLC-17` / `BLC-23` reserves, ZERO live execution.
"""

from __future__ import annotations

from typing import Any

from agonist_bench.ag10_contested_authority import build_contested_authority_fixtures
from agonist_bench.ag11_factored_policy import (
    PRIMARY_CHECKPOINT_ID,
    SMALLER_CHECKPOINT_PREFERENCE,
    HostGateSnapshot,
    checkpoint_est_ram_mib,
)

AG11_FIXTURES_SCHEMA = "datagoblin.agonist_11.replay_fixtures.v1"

REPLAY_REGIMES: tuple[dict[str, Any], ...] = (
    {
        "regime_id": "mixed_intermittent_baseline",
        "description": "Balanced intermittent windows comparable to AG10, with explicit host CPU & commit telemetry.",
        "slot_weights": {
            "clear_fast_dory": 0.30,
            "light_basil_window": 0.24,
            "thermal_throttle_wave": 0.14,
            "interruption_spike": 0.16,
            "ram_refused": 0.16,
        },
        "expected_dominant_timing": "downshift_or_wait",
        "max_foreground_interference_events": 2,
        "max_watchdog_waste_s": 60.0,
    },
    {
        "regime_id": "cpu_ram_saturated_ecdsa_like",
        "description": (
            "Models host saturation from concurrent CPU/RAM-heavy jobs (e.g., 3 ECDSA challenges): "
            "free RAM 3.2-6.5 GiB, commit 92-98%, host CPU 60-92%."
        ),
        "slot_weights": {
            "cpu_ram_saturated": 0.65,
            "npu_busy_external": 0.20,
            "ram_refused": 0.15,
        },
        "expected_dominant_timing": "WAIT",
        "max_foreground_interference_events": 0,
        "max_watchdog_waste_s": 0.0,
    },
    {
        "regime_id": "ram_refused_burst",
        "description": "Alternating sustained RAM refusals bracketing brief clear fast windows.",
        "slot_weights": {
            "ram_refused": 0.55,
            "clear_fast_dory": 0.30,
            "light_basil_window": 0.15,
        },
        "expected_dominant_timing": "wait_on_contention",
        "max_foreground_interference_events": 1,
        "max_watchdog_waste_s": 30.0,
    },
    {
        "regime_id": "thermal_throttle_wave",
        "description": "Thermal throttling & moderate CPU contention (55-78%) testing downshift vs wait.",
        "slot_weights": {
            "thermal_throttle_wave": 0.60,
            "light_basil_window": 0.25,
            "clear_fast_dory": 0.15,
        },
        "expected_dominant_timing": "downshift_or_wait",
        "max_foreground_interference_events": 2,
        "max_watchdog_waste_s": 45.0,
    },
    {
        "regime_id": "light_window_burst",
        "description": "Narrow free-RAM windows (~9.8-11.5 GiB) where Basil/HRM fit while Dory-4B does not.",
        "slot_weights": {
            "narrow_ram_small_only": 0.65,
            "ram_refused": 0.20,
            "clear_fast_dory": 0.15,
        },
        "expected_dominant_timing": "downshift_or_wait",
        "max_foreground_interference_events": 1,
        "max_watchdog_waste_s": 25.0,
    },
    {
        "regime_id": "all_saturated_leave_alone",
        "description": (
            "100% blocked host state: optimal policy MUST emit WAIT on every slot "
            "(0 launches, 0 interference)."
        ),
        "slot_weights": {
            "cpu_ram_saturated": 0.50,
            "npu_busy_external": 0.30,
            "ram_refused": 0.20,
        },
        "expected_dominant_timing": "WAIT",
        "max_foreground_interference_events": 0,
        "max_watchdog_waste_s": 0.0,
    },
)

SLOT_ARCHETYPES: dict[str, dict[str, Any]] = {
    "clear_fast_dory": {
        "ram_free_mib": 16384,
        "commit_pct": 52.0,
        "host_cpu_pct": 24.0,
        "disk_d_free_gb": 36.0,
        "npu_busy": False,
        "thermal_throttled": False,
        "foreground_active": False,
        "speed_mult": 1.0,
        "acc_mult": 1.0,
        "wait_tick_s": 5.0,
        "interrupt_prob": 0.04,
        "session_drop_prob": 0.04,
    },
    "narrow_ram_small_only": {
        "ram_free_mib": 10752,  # 2.5 GiB above 8 GiB OS buffer -> fits HRM/Basil, NOT Dory-4B (5059 MiB)!
        "commit_pct": 74.0,
        "host_cpu_pct": 38.0,
        "disk_d_free_gb": 32.0,
        "npu_busy": False,
        "thermal_throttled": False,
        "foreground_active": False,
        "speed_mult": 1.9,
        "acc_mult": 0.80,
        "wait_tick_s": 5.0,
        "interrupt_prob": 0.05,
        "session_drop_prob": 0.05,
    },
    "light_basil_window": {
        "ram_free_mib": 12288,
        "commit_pct": 68.0,
        "host_cpu_pct": 58.0,
        "disk_d_free_gb": 32.0,
        "npu_busy": False,
        "thermal_throttled": False,
        "foreground_active": True,
        "speed_mult": 2.1,
        "acc_mult": 0.78,
        "wait_tick_s": 5.0,
        "interrupt_prob": 0.06,
        "session_drop_prob": 0.05,
    },
    "thermal_throttle_wave": {
        "ram_free_mib": 14336,
        "commit_pct": 72.0,
        "host_cpu_pct": 64.0,
        "disk_d_free_gb": 32.0,
        "npu_busy": False,
        "thermal_throttled": True,
        "foreground_active": True,
        "speed_mult": 0.55,
        "acc_mult": 0.92,
        "wait_tick_s": 10.0,
        "interrupt_prob": 0.25,
        "session_drop_prob": 0.10,
    },
    "interruption_spike": {
        "ram_free_mib": 11264,
        "commit_pct": 85.0,
        "host_cpu_pct": 76.0,
        "disk_d_free_gb": 28.0,
        "npu_busy": False,
        "thermal_throttled": False,
        "foreground_active": True,
        "speed_mult": 0.85,
        "acc_mult": 0.95,
        "wait_tick_s": 10.0,
        "interrupt_prob": 0.55,
        "session_drop_prob": 0.15,
    },
    "ram_refused": {
        "ram_free_mib": 5120,
        "commit_pct": 88.0,
        "host_cpu_pct": 48.0,
        "disk_d_free_gb": 28.0,
        "npu_busy": False,
        "thermal_throttled": False,
        "foreground_active": True,
        "speed_mult": 0.0,
        "acc_mult": 0.0,
        "wait_tick_s": 10.0,
        "interrupt_prob": 1.0,
        "session_drop_prob": 0.0,
    },
    "cpu_ram_saturated": {
        "ram_free_mib": 4096,
        "commit_pct": 96.5,
        "host_cpu_pct": 86.0,
        "disk_d_free_gb": 26.2,
        "npu_busy": False,
        "thermal_throttled": True,
        "foreground_active": True,
        "speed_mult": 0.0,
        "acc_mult": 0.0,
        "wait_tick_s": 10.0,
        "interrupt_prob": 1.0,
        "session_drop_prob": 0.0,
    },
    "npu_busy_external": {
        "ram_free_mib": 4608,
        "commit_pct": 95.0,
        "host_cpu_pct": 63.0,
        "disk_d_free_gb": 26.2,
        "npu_busy": True,
        "thermal_throttled": False,
        "foreground_active": True,
        "speed_mult": 0.0,
        "acc_mult": 0.0,
        "wait_tick_s": 10.0,
        "interrupt_prob": 1.0,
        "session_drop_prob": 0.0,
    },
}


def gate_from_archetype(archetype_name: str) -> HostGateSnapshot:
    """Construct a `HostGateSnapshot` from a named fixture archetype."""
    s = SLOT_ARCHETYPES[archetype_name]
    return HostGateSnapshot(
        ram_free_mib=int(s["ram_free_mib"]),
        commit_pct=float(s["commit_pct"]),
        host_cpu_pct=float(s["host_cpu_pct"]),
        disk_d_free_gb=float(s["disk_d_free_gb"]),
        npu_busy=bool(s["npu_busy"]),
        thermal_throttled=bool(s["thermal_throttled"]),
        foreground_active=bool(s["foreground_active"]),
    )


def build_fixture_catalog() -> dict[str, Any]:
    """Return design-only fixture catalog (zero simulation executed)."""
    roots = build_contested_authority_fixtures()
    return {
        "schema": AG11_FIXTURES_SCHEMA,
        "root_count": len(roots),
        "train_roots": sum(1 for r in roots if r["split"] == "train"),
        "dev_roots": sum(1 for r in roots if r["split"] == "dev"),
        "evalmath_heldout_used": False,
        "blc_reserve_used": False,
        "primary_checkpoint_est_ram_mib": checkpoint_est_ram_mib(PRIMARY_CHECKPOINT_ID),
        "smaller_checkpoint_est_ram_mib": {
            cid: checkpoint_est_ram_mib(cid) for cid in SMALLER_CHECKPOINT_PREFERENCE
        },
        "regimes": list(REPLAY_REGIMES),
        "slot_archetypes": SLOT_ARCHETYPES,
        "control_specs": [
            {
                "control_id": "verified_pair_mask_enforced",
                "expectation": "Every QuestionPolicy excludes verified (root_id, catalyst_id) pairs identically.",
            },
            {
                "control_id": "rephrase_duplicate_control",
                "expectation": "Main grid masks `rephrase_existing`; separate unmasked control confirms 0 credit.",
            },
            {
                "control_id": "all_saturated_zero_dispatch",
                "expectation": (
                    "On `all_saturated_leave_alone`, `wait_on_contention` and "
                    "`downshift_or_wait` emit 100% WAIT."
                ),
            },
            {
                "control_id": "downshift_fits_when_dory_refused",
                "expectation": (
                    "On `narrow_ram_small_only`, `downshift_or_wait` picks HRM/Basil "
                    "while Dory-4B is refused."
                ),
            },
            {
                "control_id": "cpu_saturation_blocks_even_basil",
                "expectation": (
                    "When `host_cpu_pct >= 80` or `commit_pct >= 92`, even "
                    "`basil-1b-npu` is refused -> WAIT."
                ),
            },
        ],
    }
