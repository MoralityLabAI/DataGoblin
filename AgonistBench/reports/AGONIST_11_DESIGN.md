# AGONIST-11 — Factored Scheduling & Catalyst-Selection Policy (Design-Only)

**Status:** `DEFERRED_DESIGN_ONLY`. **Zero replay executed, zero NPU calls executed, zero GPU training, zero paid APIs, `promoted_policy: null`.**

The NPU is **not** an independent free resource when host RAM, commit charge, and CPU are saturated (currently by the active GPU queue and 3 ECDSA-related challenges). All execution stays deferred behind unchanged VRAMorama + OS host guardrails. On a saturated machine, the optimal scheduler action is to **leave the machine alone (`WAIT`)**.

## 1. Starting Pins & Motivation

- **AGONIST-10 report:** [`AGONIST_10_REPORT.md`](https://github.com/MoralityLabAI/DataGoblin/blob/1d6f37d3bb53d0a5dbba2340ff85e86816e1181b/AgonistBench/reports/AGONIST_10_REPORT.md) (`1d6f37d3`)
  - AG10 isolated two confounds: (1) `qd_acquisition` coupled *when to wait* with *what to ask*, cutting watchdog waste (`-43.9 s` to `-73.8 s`) while paying `134.00 s` of wall-clock `WAIT` against a `600 s` deadline; (2) unmasked cold-start `promptbreeder_evo` repeatedly dispatched `rephrase_existing` and already-verified `(root_id, catalyst_id)` pairs (`73` duplicate rejections).
- **Synthetic AG10 trajectory dataset:** [`ag10_policy_trajectories.jsonl`](https://github.com/MoralityLabAI/DataGoblin/raw/1d6f37d3bb53d0a5dbba2340ff85e86816e1181b/AgonistBench/reports/ag10_policy_trajectories.jsonl) (`synthetic_replay` only; `0` `real_npu` rows)
- **Queued balanced 8-root NPU pilot:** [`MoralityLabAI/DataGoblin@66396eaf`](https://github.com/MoralityLabAI/DataGoblin/tree/66396eaf6eab626a33030108cf49623549495ba1/AgonistBench)
- **Preregistration:** [`AGONIST_11_PREREGISTRATION.json`](AGONIST_11_PREREGISTRATION.json)

## 2. Two-Axis Policy Factorization (`4 × 5 = 20` Factorial Grid)

Contract: [`ag11_factored_policy.py`](../agonist_bench/ag11_factored_policy.py) (`datagoblin.agonist_11.factored_decision.v1`).

### Axis 1 — When to Work (`TimingPolicy`)
Actions: `DISPATCH` | `WAIT` | `DOWNSHIFT_SMALLER_CHECKPOINT` (all under identical VRAMorama/RAM/commit/CPU/disk/exclusive-NPU guardrails).

| Policy | Behavior |
|---|---|
| `always_dispatch` | Lower-bound control; attempts primary checkpoint (`dory-1.0-4b-npu`). Launch guard still refuses and charges `watchdog_waste_s`. |
| `ram_wait_only` | Waits solely on free RAM budget; ignores commit, CPU saturation, thermal, and foreground contention. |
| `wait_on_contention` | Emits `WAIT` whenever any hard blocker triggers OR thermal/foreground contention is active OR primary checkpoint does not fit. |
| `downshift_or_wait` | Dispatches primary (`dory-1.0-4b-npu`, `5,059 MiB` est.) when host is clear; downshifts to `hrm-text-1b-npu` (`1,495 MiB`), `basil-1b-npu` (`1,372 MiB`), or `basil-1b-tsd-npu` (`1,372 MiB`) during narrow-RAM or moderate-contention windows (`host_cpu_pct >= 55%`); emits `WAIT` whenever any hard blocker triggers — **even `basil-1b-npu` is refused**. |

### Axis 2 — What to Ask (`QuestionPolicy`)
**Universal masking fix:** `mask_verified_candidates(...)` excludes every previously verified `(root_id, catalyst_id)` pair (and `rephrase_existing` in the main grid) identically for **all 5 policies**. Exhaustion or sub-floor value-per-second triggers `abstained_no_valuable_work=True` → `final_action="WAIT"`.

| Policy | Selection Rule (Over Masked Candidates Only) |
|---|---|
| `uniform_masked` | Uniform over unverified, non-duplicate candidates (records exact propensity `1 / len(cands)`). |
| `novelty_first_masked` | Maximizes estimated marginal novelty `N` + directional catalyst-balance bonus. |
| `eig_first_masked` | Maximizes estimated marginal epistemic value `V` (BatchBALD-style family saturation). |
| `promptbreeder_masked` | UCB evolutionary selection strictly over unverified, non-duplicate candidates (fixes AG10 collapse). |
| `cost_aware_nv_masked` | Maximizes `(est_N + est_V) / est_charged_s`; abstains (`WAIT`) below `0.015 / s`. |

## 3. Host-Contention Replay Fixtures (Deferred, Zero Execution)

Catalog: [`ag11_replay_fixtures.py`](../agonist_bench/ag11_replay_fixtures.py). Reuses AG10's 12 fresh train/dev contested-authority fixtures (`8` train + `4` dev; `evalmath_heldout_used=false`, `blc_reserve_used=false`).

| Regime | Purpose | Expected Dominant Action |
|---|---|---|
| `mixed_intermittent_baseline` | Comparable to AG10, with explicit host CPU & commit telemetry | `downshift_or_wait` |
| `cpu_ram_saturated_ecdsa_like` | Mirrors competing CPU/RAM-heavy jobs (`3.2–6.5 GiB` free, `92–98%` commit, `60–92%` CPU) | **`WAIT` (`0` interference)** |
| `ram_refused_burst` | Sustained RAM refusal bursts bracketing brief open windows | `wait_on_contention` |
| `thermal_throttle_wave` | Thermal throttling + `55–78%` CPU testing downshift vs wait | `downshift_or_wait` |
| `light_window_burst` | Narrow RAM windows (`10.75 GiB` free → `2.5 GiB` budget: fits HRM/Basil, not Dory) | `downshift_or_wait` |
| `all_saturated_leave_alone` | 100% blocked host state (`cpu_ram_saturated`, `npu_busy_external`, `ram_refused`) | **`WAIT` every slot (`0` launches)** |

Five preregistered controls: `verified_pair_mask_enforced`, `rephrase_duplicate_control`, `all_saturated_zero_dispatch`, `downshift_fits_when_dory_refused`, and `cpu_saturation_blocks_even_basil`.

## 4. 3D Pareto Frontier & Separate Non-Compensatory Constraints

Helper: `compute_3d_pareto_frontier(...)` (`datagoblin.agonist_11.frontier_3d.v1`).

- **3D frontier axes (gate-passing policies only):**
  1. Maximize `total_N` (verified novelty)
  2. Maximize `total_V` (marginal epistemic value)
  3. Minimize `elapsed_charged_s` (reporting **active compute time** and **wall-clock charged time** separately!)
- **Separate hard constraints (NOT folded into a composite scalar; cannot be bought with extra `N` or `V`):**
  - `policy_gate_violations == 0`
  - `watchdog_waste_s <= max_watchdog_waste_s` (`60.0 s` baseline; `0.0 s` on saturated leave-alone regimes)
  - `foreground_interference_events <= max_foreground_interference_events` (`2` baseline; `0` on saturated leave-alone regimes)

## 5. Live Host Gate Snapshot & Execution Order (Deferred)

Read-only check at preregistration time (`2026-12-26 19:33 +08:00`):
- **Free RAM:** `4,057 MiB` / `47.12 GiB` (`< 8,192 MiB` OS buffer → **`0.00 GiB` NPU budget**)
- **Commit charge:** `97.0%` (`>= 92.0%` ceiling)
- **Host CPU:** `63.0%` (elevated contention with GPU queue + 3 ECDSA-related challenges)
- **Disk `D:`:** `26.2 GB` free (`>= 20.0 GB`)
- **VRAMorama:** `2` GPU jobs holding (`9,611 MiB` in use), `5` waiting, **`evalmath-mech09-npu` holding exclusive NPU lease** (`038af208`, `38m`), `4` GPU resets in 24h (latest `2h13m` ago)
- **Current optimal decision:** **`WAIT` — leave the machine alone.**

### Unlock Gates & Sequence
1. **Gates must ALL clear:** `ram_free_mib >= 9,564` (smallest checkpoint `basil-1b-npu` + `8 GiB` OS buffer; `>= 13,251` for `dory-1.0-4b-npu`), `commit_pct < 92.0%`, `host_cpu_pct < 80.0%` (`< 55.0%` to avoid downshift), `disk_d_free_gb >= 20.0`, no active exclusive NPU lease, no VRAMorama spill/power-cap.
2. **Stage 1 (deferred):** Enable and execute the `4 × 5` factorial CPU replay (`10` paired seeds `20261250..20261259`, `6` regimes) and record 3D Pareto frontier + separate constraint audit.
3. **Stage 2 (deferred):** Run the queued balanced 8-root NPU pilot (`32` calls max, `0 MiB` GPU VRAM, `cutoff_curve` + `archive_snapshot`).
4. **Stage 3 (gated):** **No training** until real NPU rollouts establish verified preference gains over fixed incumbents.

Scaffold: [`run_agonist11_factorial.py`](../scripts/run_agonist11_factorial.py) defaults to `--design-check` (validates prereg SHA-256 and gate status without running replay/NPU); `--execute-replay` returns exit code `2` while deferred.
