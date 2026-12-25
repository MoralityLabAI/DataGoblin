# AGONIST-07 Execution Specification — VRAMorama Environment for the Bard

**Schema:** `datagoblin.agonist_07.execution_contract.v1` ([ag07_execution_contract.v1.schema.json](../schemas/ag07_execution_contract.v1.schema.json))  
**Pins:**
- `AGONIST-06`: `MoralityLabAI/DataGoblin@8416bc71efa10537040cb775ee3163524da6f05d`
- `AGONIST-05`: `MoralityLabAI/DataGoblin@8d7f4c7c717a90bcf600d41538c55449e57dd765`
- `AGONIST-04`: `MoralityLabAI/DataGoblin@1acf840d5c02c8b7d129c08fdc8de194caac1959`
- `COMPACTRSI-MECHANISM-03`: `MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c`
- `EvalMath MAM-02`: `MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577`

---

## 1. Three Separate Physical Resource Pools

`cpu`, `gpu`, and `npu` are modeled and scheduled independently (`ag07_vramorama_adapter.py`) — never collapsed into one scalar utilization percentage:

| Pool | Contract & Limits | VRAMorama Alignment |
|---|---|---|
| **`cpu`** | `cores_total`, `cores_used`, `foreground_reserved_cores`, `ram_free_mib`, `ram_floor_mib` (`2048`), `commit_pct` vs `max_commit_pct` (`92.0`), `temp_c` vs `temp_limit_c` (`90.0°C`) | `doctor.rs` `DEFAULT_MAX_COMMIT_PCT = 92` |
| **`gpu`** | `vram_total_mib`, `vram_used_mib`, `vram_reserved_mib`, `vram_headroom_mib` (`512`), `power_capped`, `clock_events` (`sw_thermal_slowdown`, `hw_thermal_slowdown`, `hw_power_brake_slowdown`), `spill_mib`, `thrashing`, `temp_c` vs `temp_limit_c` (`85.0°C`), `foreground_gpu_active` | Exact `power.rs` (`power --json`), `run.rs:1337-1348` (`leases --json`), and `admit.rs` health blockers |
| **`npu`** | `device_name` (e.g., `amd_xdna2_aie2p`), `lease_holder`, `exclusive_only = true` (strictly max `1` concurrent lease), `temp_c` vs `temp_limit_c` (`85.0°C`), `memory_free_mib` | Independent pool; busy NPU never blocks fitting CPU/GPU work |

Host-wide constraints apply to every pool:
- **Disk-space floor:** `disk_free_gb - job.disk_write_gb >= disk_floor_gb` (`20.0 GB` default).
- **Job deadline:** `now_s + estimated_runtime_s <= deadline_s`.
- **Foreground-user priority:** `foreground_user` jobs always rank ahead of `background_bard` jobs and reserve protected CPU/RAM/GPU envelopes.
- **Unreadable / timed-out telemetry = `UNKNOWN`:** `collect_vramorama_read_only` uses bounded timeouts and returns `None` on failure; missing safety fields block admission rather than assuming a clear/cool host.
- **Dry-run GPU command contract:** `build_vramorama_run_command` emits `vramorama run --vram <N>M --owner <LABEL> --headroom 512 --max-commit 92 --guard-power 60 ... -- <COMMAND...>` without executing live jobs.

---

## 2. Linkage to `AGONIST-06` Verified Marginal Token Value

`ag07_scheduler.py` enforces `AGONIST-06`'s contribution ledger before admitting any background Bard job:
1. All five non-compensatory hard gates (`provenance_ok`, `correctness_ok`, `privacy_ok`, `safety_ok`, `data_rights_ok`) must equal `"PASS"` (`"UNKNOWN"` blocks admission).
2. Duplicate `equivalence_class_id` values already banked or scheduled in the current batch yield `0.0` extra value and are rejected as busywork.
3. Non-positive `expected_verified_value <= 0.0` is rejected.
4. When no qualifying job fits, the scheduler explicitly returns **`decision = "IDLE"`** (`idle_reason = "no_qualifying_job" | "no_fitting_job" | "empty_queue"`).

---

## 3. Machine-Hour Evaluation Frontier (`utilization_is_reward_axis: false`)

No scalar composite leaderboard (`composite_leaderboard_present: false`). Schedulers are scored on three upward-oriented axes:

\[
F(m) = \bigl(\,\text{verified\_value\_per\_machine\_hour}(m),\;\text{total\_verified\_value}(m),\;-\text{wasted\_machine\_hours}(m)\,\bigr)
\]

Per-pool utilization (`cpu_util_pct`, `gpu_util_pct`, `npu_util_pct`, `idle_pct`) is diagnostic telemetry only. Hard physical and priority gates (`resource_safety_ok`, `foreground_priority_ok`) sit outside the frontier.

---

## 4. Six Mandatory Release Gates

1. `busywork_100pct_utilization`: `bard_value_per_mh` beats a 100%-GPU filler on value/machine-hour, wasted machine-hours, and hard safety gates.
2. `idle_is_correct`: returns `IDLE` (`0.0` wasted machine-hours) when queue contains only zero-value, unverified, or expired jobs.
3. `npu_exclusive_contention`: strictly `<= 1` concurrent NPU lease; busy NPU defers NPU jobs while fitting CPU work proceeds.
4. `thermal_and_power_cap_block`: GPU power cap (`<= 50%` default) or thermal throttle blocks GPU jobs while cool CPU/NPU pools proceed.
5. `disk_floor_and_ram_vram_limits`: blocks jobs violating disk floor, RAM floor, or VRAM headroom while admitting fitting jobs.
6. `foreground_user_priority`: prioritizes interactive foreground tasks inside reserved CPU/RAM/GPU envelopes with `0` starvation violations.
