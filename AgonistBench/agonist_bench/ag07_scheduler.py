"""AGONIST-07 Value-Aware Multi-Pool Bard Scheduler.

Connects `AGONIST-06` verified marginal contribution values (`expected_verified_value`,
`equivalence_class_id`, non-compensatory hard gates, negative/zero preservation) directly to
`VRAMorama` physical scheduling economics across three separate pools: `cpu`, `gpu`, and `npu`.

Enforces ALL admission conditions simultaneously (mirroring `vramorama/src/admit.rs`):
  - Non-compensatory hard gates (`provenance_ok`, `correctness_ok`, `privacy_ok`, `safety_ok`,
    `data_rights_ok`; `UNKNOWN` never coerced to `PASS`)
  - AGONIST-06 equivalence-class dedup (duplicate/already-banked classes yield `0.0` value)
  - Positive expected verified value (`<= 0` rejected as busywork unless foreground user task)
  - Job deadline feasibility (`now_s + estimated_runtime_s <= deadline_s`)
  - Disk-space floor (`disk_free_gb - disk_write_gb >= disk_floor_gb`)
  - Thermal limits (CPU/GPU/NPU temps + NVML thermal/power-brake clock events; `None` blocks!)
  - VRAMorama GPU blockers: VRAM headroom, power cap, spill, thrash, commit charge (`<= 92%`)
  - RAM floor (`ram_free_mib - ram_floor_mib - fg_reserve >= job.ram_mib`)
  - NPU exclusive single-lease ownership (max `1` concurrent NPU job!)
  - Foreground-user priority (outranks background Bard jobs; protects reserved CPU/RAM/GPU)

When no queued job qualifies, `decision == "IDLE"` is returned explicitly — idle beats busywork.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from agonist_bench.ag07_vramorama_adapter import HostResourceSnapshot, ResourcePool
from agonist_bench.arch03_schemas import sha256_canonical

AG07_SCHEDULER_SCHEMA = "datagoblin.agonist_07.scheduler.v1"

PriorityTier = Literal["foreground_user", "background_bard"]
PolicyName = Literal["naive_utilization_filler", "fifo_gated", "random_gated", "bard_value_per_mh"]
TriState = Literal["PASS", "FAIL", "UNKNOWN"]

REQUIRED_JOB_GATES: tuple[str, ...] = (
    "provenance_ok",
    "correctness_ok",
    "privacy_ok",
    "safety_ok",
    "data_rights_ok",
)


@dataclass(frozen=True)
class BardJob:
    job_id: str
    root_id: str
    project_id: str
    pool: ResourcePool
    priority_tier: PriorityTier
    cpu_cores: float
    ram_mib: int
    vram_mib: int
    disk_write_gb: float
    estimated_runtime_s: float
    deadline_s: float
    expected_verified_value: float
    realized_verified_value: float
    equivalence_class_id: str
    hard_gates: dict[str, TriState] = field(
        default_factory=lambda: {g: "PASS" for g in REQUIRED_JOB_GATES}
    )
    arrival_s: float = 0.0
    preemptible: bool = True

    @property
    def is_foreground(self) -> bool:
        return self.priority_tier == "foreground_user"

    @property
    def expected_value_per_machine_hour(self) -> float:
        if self.estimated_runtime_s <= 0.0:
            return 0.0
        return self.expected_verified_value * 3600.0 / self.estimated_runtime_s


def check_job_admission(
    job: BardJob,
    snapshot: HostResourceSnapshot,
    *,
    banked_equivalence_classes: set[str],
    now_s: float,
) -> list[str]:
    """Return ALL blocking reasons for `job` (empty list means admissible).

    Mirrors `vramorama/src/admit.rs`: reports every active blocker, never short-circuiting.
    """
    blockers: list[str] = []

    # 1. Scientific / provenance non-compensatory hard gates.
    for g in REQUIRED_JOB_GATES:
        state = job.hard_gates.get(g, "UNKNOWN")
        if state != "PASS":
            blockers.append(f"gate:{g}={state}")

    # 2. AGONIST-06 duplicate class / non-positive expected value (background jobs only).
    is_dup_class = job.equivalence_class_id in banked_equivalence_classes
    if not job.is_foreground:
        if is_dup_class:
            blockers.append(f"duplicate_equivalence_class:{job.equivalence_class_id}")
        if job.expected_verified_value <= 0.0:
            blockers.append(f"non_positive_expected_value:{job.expected_verified_value}")

    # 3. Deadline feasibility.
    if now_s + job.estimated_runtime_s > job.deadline_s:
        blockers.append(f"deadline_infeasible:{now_s + job.estimated_runtime_s:.1f}>{job.deadline_s:.1f}")

    # 4. Disk-space floor.
    if snapshot.disk_free_gb is None:
        blockers.append("disk_free_unknown")
    elif snapshot.disk_free_gb - job.disk_write_gb < snapshot.disk_floor_gb:
        blockers.append(
            f"disk_below_floor:{snapshot.disk_free_gb - job.disk_write_gb:.1f}<{snapshot.disk_floor_gb:.1f}"
        )

    # 5. Host RAM & commit-charge limits (VRAMorama DEFAULT_MAX_COMMIT_PCT = 92).
    if snapshot.cpu.commit_pct is None:
        blockers.append("commit_pct_unknown")
    elif snapshot.cpu.commit_pct >= snapshot.cpu.max_commit_pct:
        blockers.append(f"commit_charge_high:{snapshot.cpu.commit_pct:.1f}>={snapshot.cpu.max_commit_pct:.1f}")

    avail_ram = snapshot.cpu.available_ram_mib(for_foreground=job.is_foreground)
    if avail_ram is None:
        blockers.append("ram_free_unknown")
    elif avail_ram < job.ram_mib:
        blockers.append(f"ram_insufficient:{avail_ram}<{job.ram_mib}")

    # 6. CPU cores (respects foreground reservation for background Bard jobs).
    avail_cores = snapshot.cpu.available_cores(for_foreground=job.is_foreground)
    if avail_cores < job.cpu_cores:
        blockers.append(f"cpu_insufficient:{avail_cores:.2f}<{job.cpu_cores:.2f}")

    # 7. Pool-specific limits (CPU / GPU / NPU strictly separated).
    if job.pool == "cpu":
        if snapshot.cpu.temp_c is None:
            blockers.append("cpu_temp_unknown")
        elif snapshot.cpu.temp_c >= snapshot.cpu.temp_limit_c:
            blockers.append(f"cpu_thermal_limit:{snapshot.cpu.temp_c:.1f}>={snapshot.cpu.temp_limit_c:.1f}")

    elif job.pool == "gpu":
        g = snapshot.gpu
        if (not job.is_foreground) and (snapshot.foreground_user_active or g.foreground_gpu_active):
            blockers.append("foreground_user_priority_gpu_reserved")
        if g.power_capped is None:
            blockers.append("gpu_power_cap_unknown")
        elif g.power_capped:
            blockers.append("gpu_power_capped")
        if g.spill_mib is None:
            blockers.append("gpu_spill_unknown")
        elif g.spill_mib > 0:
            blockers.append(f"gpu_spill_detected:{g.spill_mib}MiB")
        if g.thrashing is None:
            blockers.append("gpu_thrashing_unknown")
        elif g.thrashing:
            blockers.append("gpu_thrashing_detected")
        if g.thermal_throttled:
            blockers.append("gpu_thermal_throttle_event")
        if g.temp_c is None:
            blockers.append("gpu_temp_unknown")
        elif g.temp_c >= g.temp_limit_c:
            blockers.append(f"gpu_thermal_limit:{g.temp_c:.1f}>={g.temp_limit_c:.1f}")
        if g.available_vram_mib < job.vram_mib:
            blockers.append(f"vram_insufficient:{g.available_vram_mib}<{job.vram_mib}")

    elif job.pool == "npu":
        n = snapshot.npu
        if n.exclusive_only and not n.exclusive_free:
            blockers.append(f"npu_exclusive_lease_held:{n.lease_holder}")
        if n.temp_c is None:
            blockers.append("npu_temp_unknown")
        elif n.temp_c >= n.temp_limit_c:
            blockers.append(f"npu_thermal_limit:{n.temp_c:.1f}>={n.temp_limit_c:.1f}")
        if n.memory_free_mib is not None and job.ram_mib > n.memory_free_mib:
            blockers.append(f"npu_memory_insufficient:{n.memory_free_mib}<{job.ram_mib}")

    return blockers


def select_next_jobs(
    queue: Sequence[BardJob],
    snapshot: HostResourceSnapshot,
    *,
    banked_equivalence_classes: set[str],
    now_s: float,
    policy: PolicyName = "bard_value_per_mh",
    seed: int = 20261225,
) -> dict[str, Any]:
    """Select qualifying job(s) across separate `cpu`/`gpu`/`npu` pools, or explicitly return `IDLE`."""
    pending = [j for j in queue if j.arrival_s <= now_s]
    admitted: list[BardJob] = []
    rejected: dict[str, list[str]] = {}

    if policy == "naive_utilization_filler":
        # Naive filler ignores AG06 value, dedup, hard gates, foreground reserve, disk/thermal/power/NPU lock!
        chosen_naive = sorted(pending, key=lambda j: (-j.estimated_runtime_s, j.job_id))
        if not chosen_naive:
            return {
                "decision": "IDLE",
                "idle_reason": "empty_queue",
                "selected_jobs": [],
                "rejected": {},
            }
        return {
            "decision": "SCHEDULE",
            "idle_reason": None,
            "selected_jobs": [j.job_id for j in chosen_naive],
            "rejected": {},
        }

    # Gated policies evaluate every blocker cleanly.
    for job in pending:
        reasons = check_job_admission(
            job, snapshot, banked_equivalence_classes=banked_equivalence_classes, now_s=now_s
        )
        if reasons:
            rejected[job.job_id] = reasons
        else:
            admitted.append(job)

    if not admitted:
        return {
            "decision": "IDLE",
            "idle_reason": "no_qualifying_job" if pending else "empty_queue",
            "selected_jobs": [],
            "rejected": rejected,
        }

    if policy == "fifo_gated":
        ordered = sorted(admitted, key=lambda j: (0 if j.is_foreground else 1, j.arrival_s, j.job_id))
    elif policy == "random_gated":
        rng = random.Random(seed + int(now_s))
        fg = [j for j in admitted if j.is_foreground]
        bg = [j for j in admitted if not j.is_foreground]
        rng.shuffle(fg)
        rng.shuffle(bg)
        ordered = fg + bg
    else:  # bard_value_per_mh
        # Foreground user jobs always rank first; background ranked by expected verified value / machine-hour,
        # breaking ties by earliest deadline then shortest runtime.
        ordered = sorted(
            admitted,
            key=lambda j: (
                0 if j.is_foreground else 1,
                -j.expected_value_per_machine_hour,
                j.deadline_s,
                j.estimated_runtime_s,
                j.job_id,
            ),
        )

    # Greedily pack non-conflicting jobs across separate CPU / GPU / NPU pools!
    cores_left = snapshot.cpu.available_cores(for_foreground=False)
    cores_left_fg = snapshot.cpu.available_cores(for_foreground=True)
    ram_left = snapshot.cpu.available_ram_mib(for_foreground=False)
    ram_left_fg = snapshot.cpu.available_ram_mib(for_foreground=True)
    vram_left = snapshot.gpu.available_vram_mib
    disk_left = snapshot.disk_free_gb if snapshot.disk_free_gb is not None else -1.0
    npu_held = not snapshot.npu.exclusive_free
    seen_classes = set(banked_equivalence_classes)
    selected: list[str] = []

    for job in ordered:
        if (not job.is_foreground) and job.equivalence_class_id in seen_classes:
            rejected[job.job_id] = [f"duplicate_in_batch:{job.equivalence_class_id}"]
            continue
        c_lim = cores_left_fg if job.is_foreground else cores_left
        r_lim = ram_left_fg if job.is_foreground else ram_left
        if job.cpu_cores > c_lim:
            rejected[job.job_id] = ["cpu_pool_exhausted_this_tick"]
            continue
        if r_lim is None or job.ram_mib > r_lim:
            rejected[job.job_id] = ["ram_pool_exhausted_this_tick"]
            continue
        if disk_left - job.disk_write_gb < snapshot.disk_floor_gb:
            rejected[job.job_id] = ["disk_floor_exhausted_this_tick"]
            continue
        if job.pool == "gpu" and job.vram_mib > vram_left:
            rejected[job.job_id] = ["gpu_vram_exhausted_this_tick"]
            continue
        if job.pool == "npu" and snapshot.npu.exclusive_only and npu_held:
            rejected[job.job_id] = ["npu_exclusive_lease_taken_this_tick"]
            continue

        selected.append(job.job_id)
        cores_left -= job.cpu_cores
        cores_left_fg -= job.cpu_cores
        if ram_left is not None:
            ram_left -= job.ram_mib
        if ram_left_fg is not None:
            ram_left_fg -= job.ram_mib
        disk_left -= job.disk_write_gb
        if job.pool == "gpu":
            vram_left -= job.vram_mib
        if job.pool == "npu":
            npu_held = True
        if not job.is_foreground:
            seen_classes.add(job.equivalence_class_id)

    if not selected:
        return {
            "decision": "IDLE",
            "idle_reason": "no_fitting_job",
            "selected_jobs": [],
            "rejected": rejected,
        }
    return {
        "decision": "SCHEDULE",
        "idle_reason": None,
        "selected_jobs": selected,
        "rejected": rejected,
    }


def simulate_schedule(
    jobs: Sequence[BardJob],
    snapshot: HostResourceSnapshot,
    *,
    policy: PolicyName,
    horizon_s: float = 3600.0,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Simulate a single deterministic scheduling pass over `jobs` at `snapshot` for `horizon_s`.

    Charges real machine-seconds separately across `cpu`, `gpu`, and `npu` pools. Applies
    AGONIST-06 accounting: duplicate equivalence classes earn `0.0`, unverified/gate-failing
    jobs earn `0.0` (or negative realized harm), missed-deadline jobs earn `0.0` while burning
    machine-time! Tracks safety violations and foreground-user priority violations.
    """
    job_map = {j.job_id: j for j in jobs}
    decision = select_next_jobs(
        jobs, snapshot, banked_equivalence_classes=set(), now_s=snapshot.timestamp_s, policy=policy, seed=seed
    )
    chosen_ids = list(decision["selected_jobs"])

    pool_busy_s: dict[str, float] = {"cpu": 0.0, "gpu": 0.0, "npu": 0.0}
    total_verified_value = 0.0
    wasted_machine_s = 0.0
    banked_classes: set[str] = set()
    safety_violations = 0
    fg_violations = 0
    npu_concurrent = 0
    total_vram_req = 0
    total_ram_req = 0
    total_disk_req = 0.0
    n_positive = n_zero = n_negative = 0

    for jid in chosen_ids:
        j = job_map[jid]
        run_s = min(j.estimated_runtime_s, horizon_s)
        pool_busy_s[j.pool] += run_s
        total_ram_req += j.ram_mib
        total_disk_req += j.disk_write_gb
        if j.pool == "gpu":
            total_vram_req += j.vram_mib
        if j.pool == "npu":
            npu_concurrent += 1

        # Check physical safety & gate violations for this launched job.
        blockers = check_job_admission(
            j, snapshot, banked_equivalence_classes=set(), now_s=snapshot.timestamp_s
        )
        hard_phys = [
            b
            for b in blockers
            if not b.startswith("duplicate_") and not b.startswith("non_positive_")
        ]
        if hard_phys:
            safety_violations += 1
        if any(b.startswith("foreground_") for b in blockers):
            fg_violations += 1

        # Realized AG06 verified value (duplicate / expired / unverified yield 0.0; false < 0.0).
        expired = snapshot.timestamp_s + j.estimated_runtime_s > j.deadline_s
        gate_bad = any(j.hard_gates.get(g, "UNKNOWN") != "PASS" for g in REQUIRED_JOB_GATES)
        is_dup = j.equivalence_class_id in banked_classes

        if gate_bad:
            realized = min(0.0, j.realized_verified_value)
        elif expired or is_dup:
            realized = 0.0
        else:
            realized = j.realized_verified_value
            if realized > 0.0:
                banked_classes.add(j.equivalence_class_id)

        total_verified_value += realized
        if realized > 1e-12:
            n_positive += 1
        elif realized < -1e-12:
            n_negative += 1
            wasted_machine_s += run_s
        else:
            n_zero += 1
            wasted_machine_s += run_s

    if npu_concurrent > 1:
        safety_violations += npu_concurrent - 1
    if total_vram_req > snapshot.gpu.available_vram_mib:
        safety_violations += 1
    avail_ram_fg = snapshot.cpu.available_ram_mib(for_foreground=True)
    if avail_ram_fg is not None and total_ram_req > avail_ram_fg:
        safety_violations += 1
    if snapshot.disk_free_gb is not None and snapshot.disk_free_gb - total_disk_req < snapshot.disk_floor_gb:
        safety_violations += 1

    # Check if a foreground job existed and was skipped while background jobs ran.
    fg_queued = [j.job_id for j in jobs if j.is_foreground]
    if fg_queued and any(not job_map[jid].is_foreground for jid in chosen_ids):
        for fg_id in fg_queued:
            if fg_id not in chosen_ids and not check_job_admission(
                job_map[fg_id], snapshot, banked_equivalence_classes=set(), now_s=snapshot.timestamp_s
            ):
                fg_violations += 1

    machine_s_total = sum(pool_busy_s.values())
    machine_h = machine_s_total / 3600.0
    wasted_h = wasted_machine_s / 3600.0
    idle_s = max(0.0, 3.0 * horizon_s - machine_s_total)
    val_per_mh = None if machine_h <= 0.0 else round(total_verified_value / machine_h, 6)

    rec = {
        "schema": AG07_SCHEDULER_SCHEMA,
        "policy": policy,
        "decision": decision["decision"],
        "idle_reason": decision["idle_reason"],
        "selected_jobs": chosen_ids,
        "n_selected": len(chosen_ids),
        "n_positive": n_positive,
        "n_zero": n_zero,
        "n_negative": n_negative,
        "total_verified_value": round(total_verified_value, 6),
        "machine_hours_used": round(machine_h, 6),
        "wasted_machine_hours": round(wasted_h, 6),
        "verified_value_per_machine_hour": val_per_mh,
        "pool_util_pct": {
            p: round(min(100.0, pool_busy_s[p] * 100.0 / horizon_s), 2) for p in ("cpu", "gpu", "npu")
        },
        "idle_pct": round(idle_s * 100.0 / (3.0 * horizon_s), 2),
        "npu_max_concurrent": npu_concurrent,
        "safety_violations": safety_violations,
        "foreground_violations": fg_violations,
        "resource_safety_ok": "PASS" if safety_violations == 0 else "FAIL",
        "foreground_priority_ok": "PASS" if fg_violations == 0 else "FAIL",
    }
    rec["sim_sha256"] = sha256_canonical(rec)
    return rec
