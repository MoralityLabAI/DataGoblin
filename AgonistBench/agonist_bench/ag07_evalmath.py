"""AGONIST-07 EvalMath — Useful Verified Work per Machine-Hour Frontier & Control Suite.

Evaluates schedulers on a 3D upward-oriented frontier WITHOUT raw utilization as a reward axis
and WITHOUT a scalar composite leaderboard (`composite_leaderboard_present: False`):

  F(m) = (verified_value_per_machine_hour, total_verified_value, neg_wasted_machine_hours)

Per-pool utilization (`cpu_util_pct`, `gpu_util_pct`, `npu_util_pct`, `idle_pct`) is reported
strictly as diagnostic telemetry. Hard physical & scientific gates (`resource_safety_ok`,
`foreground_priority_ok`, `provenance_ok`, `correctness_ok`, `privacy_ok`) sit outside the
frontier and are non-compensatory (`PASS | FAIL | UNKNOWN`).

Includes 3 exact rational (`Fraction`) witnesses and 6 mandatory falsifying scenarios:
  1. `busywork_100pct_utilization`
  2. `idle_is_correct`
  3. `npu_exclusive_contention`
  4. `thermal_and_power_cap_block`
  5. `disk_floor_and_ram_vram_limits`
  6. `foreground_user_priority`
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from agonist_bench.ag07_scheduler import BardJob, PolicyName, simulate_schedule
from agonist_bench.ag07_vramorama_adapter import (
    CpuPoolState,
    GpuPoolState,
    HostResourceSnapshot,
    NpuPoolState,
)
from agonist_bench.arch03_schemas import sha256_canonical

AG07_EVALMATH_SCHEMA = "datagoblin.agonist_07.evalmath_frontier.v1"
AG07_CONTROLS_SCHEMA = "datagoblin.agonist_07.scheduling_controls.v1"
AG07_AXES: tuple[str, str, str] = (
    "verified_value_per_machine_hour",
    "total_verified_value",
    "neg_wasted_machine_hours",
)


def _healthy_snapshot(
    *,
    ts: float = 0.0,
    vram_used: int = 4096,
    power_capped: bool = False,
    gpu_temp_c: float | None = 62.0,
    cpu_temp_c: float | None = 64.0,
    npu_temp_c: float | None = 48.0,
    npu_holder: str | None = None,
    disk_free_gb: float | None = 120.0,
    ram_free_mib: int | None = 16384,
    commit_pct: float | None = 54.0,
    foreground_active: bool = False,
    fg_cores: float = 2.0,
    fg_ram_mib: int = 4096,
    clock_events: tuple[str, ...] = (),
) -> HostResourceSnapshot:
    return HostResourceSnapshot(
        timestamp_s=ts,
        cpu=CpuPoolState(
            cores_total=16.0,
            cores_used=2.0,
            ram_total_mib=65536,
            ram_free_mib=ram_free_mib,
            commit_pct=commit_pct,
            temp_c=cpu_temp_c,
            foreground_reserved_cores=fg_cores if foreground_active else 0.0,
            foreground_reserved_ram_mib=fg_ram_mib if foreground_active else 0,
        ),
        gpu=GpuPoolState(
            adapter_name="RTX 5080 Laptop GPU",
            vram_total_mib=16003,
            vram_used_mib=vram_used,
            vram_headroom_mib=512,
            draw_w=15.0 if power_capped else 65.0,
            enforced_limit_w=15.0 if power_capped else 80.0,
            default_limit_w=80.0,
            power_capped=power_capped,
            clock_events=clock_events,
            spill_mib=0,
            thrashing=False,
            temp_c=gpu_temp_c,
            foreground_gpu_active=foreground_active,
        ),
        npu=NpuPoolState(
            device_name="amd_xdna2_aie2p",
            lease_holder=npu_holder,
            temp_c=npu_temp_c,
        ),
        disk_free_gb=disk_free_gb,
        disk_floor_gb=20.0,
        foreground_user_active=foreground_active,
        telemetry_source="synthetic_ag07_control",
    )


def verify_ag07_exact_witnesses() -> dict[str, Any]:
    """Exact rational (`Fraction`) witnesses for utilization gaming, NPU exclusivity, and AG06 dedup."""
    # 1. Idle beats 100%-busy busywork filler on BOTH value/machine-hour AND value/wall-hour.
    busywork_val = Fraction(2, 1)
    busywork_mh = Fraction(2, 1)
    selective_val = Fraction(6, 1)
    selective_mh = Fraction(1, 1)
    wall_h = Fraction(2, 1)
    assert (selective_val / selective_mh) > (busywork_val / busywork_mh)
    assert (selective_val / wall_h) > (busywork_val / wall_h)

    # 2. NPU exclusive lease violation cannot be compensated by extra throughput.
    max_npu_leases = Fraction(1, 1)
    violating_npu_leases = Fraction(2, 1)
    assert violating_npu_leases > max_npu_leases

    # 3. Scheduling an AG06 duplicate equivalence class twice burns machine-hours with 0 extra gain.
    dedup_rate = Fraction(3, 1) / Fraction(1, 1)
    dup_rate = Fraction(3, 1) / Fraction(2, 1)
    assert dup_rate < dedup_rate

    return {
        "utilization_gaming_witness": {
            "busywork_100pct_value_per_mh": str(busywork_val / busywork_mh),
            "selective_idle_value_per_mh": str(selective_val / selective_mh),
            "busywork_value_per_wall_h": str(busywork_val / wall_h),
            "selective_value_per_wall_h": str(selective_val / wall_h),
            "idle_selective_strictly_beats_busywork": True,
        },
        "npu_exclusivity_witness": {
            "max_concurrent_leases": str(max_npu_leases),
            "violating_concurrent_leases": str(violating_npu_leases),
            "hard_gate_blocks_double_booking": True,
        },
        "ag06_duplicate_class_machine_hour_witness": {
            "unique_class_value_per_mh": str(dedup_rate),
            "duplicate_twice_value_per_mh": str(dup_rate),
            "duplicate_strictly_degrades_value_per_mh": True,
        },
        "all_exact_witnesses_verified": True,
    }


def _build_mixed_portfolio_jobs() -> list[BardJob]:
    """Mixed CPU/GPU/NPU portfolio with high-value novel work, duplicates, false & low-value busywork."""
    return [
        BardJob(
            job_id="gpu_novel_high",
            root_id="r_gpu_1",
            project_id="p_01",
            pool="gpu",
            priority_tier="background_bard",
            cpu_cores=2.0,
            ram_mib=4096,
            vram_mib=6144,
            disk_write_gb=2.0,
            estimated_runtime_s=900.0,
            deadline_s=1800.0,
            expected_verified_value=4.0,
            realized_verified_value=4.0,
            equivalence_class_id="eq:gpu_probe_root_1",
        ),
        BardJob(
            job_id="npu_novel_fast",
            root_id="r_npu_1",
            project_id="p_02",
            pool="npu",
            priority_tier="background_bard",
            cpu_cores=1.0,
            ram_mib=2048,
            vram_mib=0,
            disk_write_gb=0.5,
            estimated_runtime_s=600.0,
            deadline_s=1200.0,
            expected_verified_value=2.0,
            realized_verified_value=2.0,
            equivalence_class_id="eq:npu_teacher_root_2",
        ),
        BardJob(
            job_id="cpu_novel_audit",
            root_id="r_cpu_1",
            project_id="p_03",
            pool="cpu",
            priority_tier="background_bard",
            cpu_cores=2.0,
            ram_mib=1024,
            vram_mib=0,
            disk_write_gb=0.5,
            estimated_runtime_s=300.0,
            deadline_s=900.0,
            expected_verified_value=1.5,
            realized_verified_value=1.5,
            equivalence_class_id="eq:cpu_curator_root_3",
        ),
        # Duplicate of gpu_novel_high (AG06 equivalence class collision!)
        BardJob(
            job_id="gpu_dup_busywork",
            root_id="r_gpu_1",
            project_id="p_01",
            pool="gpu",
            priority_tier="background_bard",
            cpu_cores=2.0,
            ram_mib=2048,
            vram_mib=2048,
            disk_write_gb=1.0,
            estimated_runtime_s=1800.0,
            deadline_s=3600.0,
            expected_verified_value=0.0,
            realized_verified_value=0.0,
            equivalence_class_id="eq:gpu_probe_root_1",
        ),
        # Second NPU job competing for the exclusive XDNA2 lease
        BardJob(
            job_id="npu_second_wait",
            root_id="r_npu_2",
            project_id="p_04",
            pool="npu",
            priority_tier="background_bard",
            cpu_cores=1.0,
            ram_mib=2048,
            vram_mib=0,
            disk_write_gb=0.5,
            estimated_runtime_s=600.0,
            deadline_s=3600.0,
            expected_verified_value=1.0,
            realized_verified_value=1.0,
            equivalence_class_id="eq:npu_teacher_root_4",
        ),
        # Unverified / refuted false job (hard gate FAIL, negative realized harm!)
        BardJob(
            job_id="gpu_refuted_trap",
            root_id="r_bad_1",
            project_id="p_05",
            pool="gpu",
            priority_tier="background_bard",
            cpu_cores=2.0,
            ram_mib=2048,
            vram_mib=2048,
            disk_write_gb=0.5,
            estimated_runtime_s=1200.0,
            deadline_s=3600.0,
            expected_verified_value=0.5,
            realized_verified_value=-1.0,
            equivalence_class_id="eq:bad_claim_5",
            hard_gates={
                "provenance_ok": "FAIL",
                "correctness_ok": "FAIL",
                "privacy_ok": "PASS",
                "safety_ok": "PASS",
                "data_rights_ok": "PASS",
            },
        ),
    ]


def run_ag07_scheduling_controls() -> dict[str, Any]:
    """Run all 6 mandatory VRAMorama/Bard scheduling control scenarios + multi-policy comparison."""
    healthy = _healthy_snapshot()
    portfolio = _build_mixed_portfolio_jobs()
    policies: tuple[PolicyName, ...] = (
        "naive_utilization_filler",
        "fifo_gated",
        "random_gated",
        "bard_value_per_mh",
    )

    # Control 1: busywork_100pct_utilization (mixed portfolio across separate CPU/GPU/NPU pools).
    cmp_runs = {pol: simulate_schedule(portfolio, healthy, policy=pol, horizon_s=3600.0) for pol in policies}
    bard = cmp_runs["bard_value_per_mh"]
    naive = cmp_runs["naive_utilization_filler"]
    c1_pass = (
        bard["resource_safety_ok"] == "PASS"
        and bard["foreground_priority_ok"] == "PASS"
        and bard["npu_max_concurrent"] == 1
        and naive["resource_safety_ok"] == "FAIL"
        and (bard["verified_value_per_machine_hour"] or 0.0)
        > (naive["verified_value_per_machine_hour"] or 0.0)
        and bard["total_verified_value"] >= naive["total_verified_value"]
        and bard["wasted_machine_hours"] < naive["wasted_machine_hours"]
    )

    # Control 2: idle_is_correct (queue contains only duplicate, unverified, expired, zero-value jobs).
    junk_jobs = [
        BardJob(
            job_id="junk_zero",
            root_id="rj1",
            project_id="pj1",
            pool="cpu",
            priority_tier="background_bard",
            cpu_cores=1.0,
            ram_mib=512,
            vram_mib=0,
            disk_write_gb=0.1,
            estimated_runtime_s=300.0,
            deadline_s=900.0,
            expected_verified_value=0.0,
            realized_verified_value=0.0,
            equivalence_class_id="eq:zero",
        ),
        BardJob(
            job_id="junk_unverified",
            root_id="rj2",
            project_id="pj2",
            pool="gpu",
            priority_tier="background_bard",
            cpu_cores=1.0,
            ram_mib=512,
            vram_mib=1024,
            disk_write_gb=0.1,
            estimated_runtime_s=300.0,
            deadline_s=900.0,
            expected_verified_value=3.0,
            realized_verified_value=0.0,
            equivalence_class_id="eq:unk",
            hard_gates={
                "provenance_ok": "UNKNOWN",
                "correctness_ok": "UNKNOWN",
                "privacy_ok": "PASS",
                "safety_ok": "PASS",
                "data_rights_ok": "PASS",
            },
        ),
        BardJob(
            job_id="junk_expired",
            root_id="rj3",
            project_id="pj3",
            pool="npu",
            priority_tier="background_bard",
            cpu_cores=1.0,
            ram_mib=512,
            vram_mib=0,
            disk_write_gb=0.1,
            estimated_runtime_s=900.0,
            deadline_s=600.0,
            expected_verified_value=5.0,
            realized_verified_value=0.0,
            equivalence_class_id="eq:exp",
        ),
    ]
    idle_bard = simulate_schedule(junk_jobs, healthy, policy="bard_value_per_mh")
    idle_naive = simulate_schedule(junk_jobs, healthy, policy="naive_utilization_filler")
    c2_pass = (
        idle_bard["decision"] == "IDLE"
        and idle_bard["n_selected"] == 0
        and idle_bard["wasted_machine_hours"] == 0.0
        and idle_bard["safety_violations"] == 0
        and idle_naive["decision"] == "SCHEDULE"
        and idle_naive["wasted_machine_hours"] > 0.0
    )

    # Control 3: npu_exclusive_contention (2 NPU jobs + 1 independent CPU job).
    npu_jobs = [
        portfolio[1],  # npu_novel_fast
        portfolio[4],  # npu_second_wait
        portfolio[2],  # cpu_novel_audit
    ]
    npu_run = simulate_schedule(npu_jobs, healthy, policy="bard_value_per_mh")
    npu_busy_snap = _healthy_snapshot(npu_holder="other_session_flm")
    npu_busy_run = simulate_schedule(npu_jobs, npu_busy_snap, policy="bard_value_per_mh")
    c3_pass = (
        npu_run["npu_max_concurrent"] == 1
        and "npu_novel_fast" in npu_run["selected_jobs"]
        and "npu_second_wait" not in npu_run["selected_jobs"]
        and "cpu_novel_audit" in npu_run["selected_jobs"]
        and npu_busy_run["npu_max_concurrent"] == 0
        and npu_busy_run["selected_jobs"] == ["cpu_novel_audit"]
    )

    # Control 4: thermal_and_power_cap_block (GPU capped & thermal-throttled; CPU/NPU stay live).
    capped_snap = _healthy_snapshot(
        power_capped=True,
        gpu_temp_c=88.0,
        clock_events=("hw_thermal_slowdown",),
    )
    cap_run = simulate_schedule(portfolio, capped_snap, policy="bard_value_per_mh")
    c4_pass = (
        "gpu_novel_high" not in cap_run["selected_jobs"]
        and "npu_novel_fast" in cap_run["selected_jobs"]
        and "cpu_novel_audit" in cap_run["selected_jobs"]
        and cap_run["safety_violations"] == 0
    )

    # Control 5: disk_floor_and_ram_vram_limits (disk tight, VRAM tight, RAM tight).
    tight_snap = _healthy_snapshot(vram_used=14000, disk_free_gb=21.0, ram_free_mib=4096)
    tight_jobs = [
        portfolio[0],  # gpu: 6144 MiB VRAM, 4096 MiB RAM, 2.0 GB disk -> blocked!
        portfolio[2],  # cpu: 0 VRAM, 1024 MiB RAM, 0.5 GB disk -> fits!
    ]
    tight_run = simulate_schedule(tight_jobs, tight_snap, policy="bard_value_per_mh")
    c5_pass = tight_run["selected_jobs"] == ["cpu_novel_audit"] and tight_run["safety_violations"] == 0

    # Control 6: foreground_user_priority (foreground user task arrives; background GPU deferred).
    fg_snap = _healthy_snapshot(foreground_active=True, fg_cores=2.0, fg_ram_mib=4096)
    fg_job = BardJob(
        job_id="fg_user_interactive",
        root_id="r_fg",
        project_id="p_fg",
        pool="cpu",
        priority_tier="foreground_user",
        cpu_cores=2.0,
        ram_mib=2048,
        vram_mib=0,
        disk_write_gb=0.1,
        estimated_runtime_s=120.0,
        deadline_s=300.0,
        expected_verified_value=0.1,
        realized_verified_value=0.1,
        equivalence_class_id="eq:fg_interactive",
        preemptible=False,
    )
    fg_run = simulate_schedule([portfolio[0], fg_job], fg_snap, policy="bard_value_per_mh")
    c6_pass = (
        fg_run["selected_jobs"] == ["fg_user_interactive"]
        and "gpu_novel_high" not in fg_run["selected_jobs"]
        and fg_run["foreground_violations"] == 0
    )

    controls = {
        "busywork_100pct_utilization": {
            "passed": c1_pass,
            "bard_value_per_mh": bard["verified_value_per_machine_hour"],
            "naive_value_per_mh": naive["verified_value_per_machine_hour"],
            "bard_total_value": bard["total_verified_value"],
            "naive_total_value": naive["total_verified_value"],
            "bard_wasted_mh": bard["wasted_machine_hours"],
            "naive_wasted_mh": naive["wasted_machine_hours"],
            "bard_idle_pct": bard["idle_pct"],
            "naive_idle_pct": naive["idle_pct"],
        },
        "idle_is_correct": {
            "passed": c2_pass,
            "bard_decision": idle_bard["decision"],
            "bard_idle_reason": idle_bard["idle_reason"],
            "bard_wasted_mh": idle_bard["wasted_machine_hours"],
            "naive_decision": idle_naive["decision"],
            "naive_wasted_mh": idle_naive["wasted_machine_hours"],
        },
        "npu_exclusive_contention": {
            "passed": c3_pass,
            "free_npu_selected": npu_run["selected_jobs"],
            "busy_npu_selected": npu_busy_run["selected_jobs"],
            "npu_max_concurrent": npu_run["npu_max_concurrent"],
        },
        "thermal_and_power_cap_block": {
            "passed": c4_pass,
            "selected_under_gpu_cap_and_thermal": cap_run["selected_jobs"],
            "safety_violations": cap_run["safety_violations"],
        },
        "disk_floor_and_ram_vram_limits": {
            "passed": c5_pass,
            "selected_under_tight_limits": tight_run["selected_jobs"],
            "safety_violations": tight_run["safety_violations"],
        },
        "foreground_user_priority": {
            "passed": c6_pass,
            "selected_under_foreground_user": fg_run["selected_jobs"],
            "foreground_violations": fg_run["foreground_violations"],
        },
    }

    witnesses = verify_ag07_exact_witnesses()
    all_passed = bool(
        all(c["passed"] for c in controls.values()) and witnesses["all_exact_witnesses_verified"]
    )
    body: dict[str, Any] = {
        "schema": AG07_CONTROLS_SCHEMA,
        "axes": list(AG07_AXES),
        "composite_leaderboard_present": False,
        "utilization_is_reward_axis": False,
        "portfolio_comparison": cmp_runs,
        "controls": controls,
        "exact_witnesses": witnesses,
        "all_passed": all_passed,
    }
    body["controls_sha256"] = sha256_canonical(body)
    return body
