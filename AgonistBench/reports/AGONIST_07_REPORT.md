# AGONIST-07 Report — VRAMorama Physical Execution Environment for the Bard

**Branch:** `feat/agonist-07` (branched cleanly from `feat/agonist-06` @ `8416bc71efa10537040cb775ee3163524da6f05d`)  
**Status:** `PREREGISTERED_NOT_LAUNCHED` — **`live_gpu_jobs_launched: 0`**, **`paid_api_calls: 0`**, **`training_launched: false`**, **`historical_receipts_modified: false`**  
**Unified Receipt:** [ag07_unified_receipt.json](./ag07_unified_receipt.json) (`sha256`: `59512fda4bdfd7cc3e6172a27443ec17d1b1df82739467efb3c01ba597d85a1a`)  
**Execution Spec:** [AGONIST_07_EXECUTION_SPEC.md](./AGONIST_07_EXECUTION_SPEC.md)  
**Validation Prereg:** [ag07_validation_preregistration.json](./ag07_validation_preregistration.json) (`sha256`: `d4789b8332a0897c0a2c395c455f3e9f1442cc19b9f66ca132780c01e89f291e`)  
**Contract Schema:** [ag07_execution_contract.v1.schema.json](../schemas/ag07_execution_contract.v1.schema.json)

---

## Executive Summary

`AGONIST-07` connects `AGONIST-06`'s clone-proof Verified Marginal Token Value ledger directly to **VRAMorama** as the Bard's physical execution environment, treating **`cpu`, `gpu`, and `npu` as strictly separate resource pools** and evaluating **useful verified work per machine-hour** rather than raw `%` utilization.

During read-only host inspection, `vramorama ps --json` (`20 s`) and `vramorama power --json` (`15 s`) timed out under live GPU contention; `ag07_vramorama_adapter.py` therefore enforces bounded timeouts and treats unreadable telemetry strictly as `UNKNOWN` (`None`), blocking admission instead of assuming a clear/cool card. Parser schemas were grounded directly in VRAMorama's Rust source (`src/power.rs`, `src/run.rs:1337-1348`, `src/admit.rs`, `src/doctor.rs`).

---

## Mixed CPU / GPU / NPU Portfolio Comparison (`horizon = 3600 s`)

| Policy | Selected | Total Verified Value | Machine-Hours Used | Wasted MH | Value / MH | Pool Util (`CPU / GPU / NPU`) | Idle % | NPU Max | Safety / FG Gates |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `naive_utilization_filler` | `6` | `7.5` | `1.50` | `0.833333` | `5.0` | `8.33% / 100.0% / 33.33%` | `50.00%` | `2` | **`FAIL` (2 violations)** / `PASS` |
| `fifo_gated` | `3` | `7.5` | `0.50` | `0.000000` | `15.0` | `8.33% / 25.0% / 16.67%` | `83.33%` | `1` | `PASS` / `PASS` |
| `random_gated` | `3` | `7.5` | `0.50` | `0.000000` | `15.0` | `8.33% / 25.0% / 16.67%` | `83.33%` | `1` | `PASS` / `PASS` |
| **`bard_value_per_mh`** | **`3`** | **`7.5`** | **`0.50`** | **`0.000000`** | **`15.0`** | **`8.33% / 25.0% / 16.67%`** | **`83.33%`** | **`1`** | **`PASS` / `PASS`** |

*Note:* `naive_utilization_filler` only matched `7.5` total value by **illegally double-booking the NPU** (`+1.0` offsetting `-1.0` from the refuted trap job) while pegging the GPU at `100%` and burning `3×` the machine-hours (`5.0` vs `15.0` value/MH). On this non-saturated 6-job fixture, all three gated policies tie at `15.0` because all three valid novel jobs fit simultaneously across the three separate pools; value-per-MH ordering separates `bard_value_per_mh` from FIFO/random once eligible jobs contend for a pool.

---

## Six Mandatory Scheduling Controls (`controls_sha256`: `419e2c9f3eac485829caabeff6032f37ba74982a13b76cba626d7b513c8fcce9`)

| Control | Outcome | Key Evidence |
|---|---|---|
| `busywork_100pct_utilization` | **PASS** | `bard` `15.0` val/MH (`83.33%` idle, `0.0` wasted MH) vs `naive` `5.0` val/MH (`100%` GPU, `0.833333` wasted MH, `2` safety violations) |
| `idle_is_correct` | **PASS** | `bard` returns `IDLE` (`no_qualifying_job`, `0.0` wasted MH) vs `naive` `SCHEDULE` (`0.416667` wasted MH) |
| `npu_exclusive_contention` | **PASS** | Free NPU picks `cpu_novel_audit` + `npu_novel_fast` (`npu_max_concurrent = 1`); busy NPU runs `cpu_novel_audit` alone |
| `thermal_and_power_cap_block` | **PASS** | GPU `15W/80W` cap + `88°C` + `hw_thermal_slowdown` blocks GPU job while CPU + NPU proceed (`0` violations) |
| `disk_floor_and_ram_vram_limits` | **PASS** | Tight disk (`21 GB`), VRAM (`14,000/16,003 MiB`), RAM (`4,096 MiB`) blocks heavy GPU job and admits fitting CPU job (`0` violations) |
| `foreground_user_priority` | **PASS** | Foreground interactive task runs first inside reserved envelope; background GPU deferred (`0` violations) |

### Exact Rational (`Fraction`) Witnesses (`all_exact_witnesses_verified: true`)
- `utilization_gaming_witness`: selective idle (`6/1 = 6` val/MH, `6/2 = 3` val/wall-h) strictly beats 100%-busy busywork (`2/2 = 1` val/MH, `2/2 = 1` val/wall-h).
- `npu_exclusivity_witness`: `2 > 1` concurrent NPU leases triggers hard-gate failure.
- `ag06_duplicate_class_machine_hour_witness`: scheduling a duplicate AG06 class twice halves efficiency (`3/2 < 3`).

---

## Live `vramorama run` Command Preview (Dry-Run Only)

```text
vramorama run --vram 6144M --owner bard_ag07_preview --headroom 512 --max-commit 92 --guard-power 60 --restart 3 -- python -u worker.py
```

Historical receipts (`ag06_unified_receipt.json`, `ag05_unified_receipt.json`, `agonist_04_eval_receipt.json`) were verified SHA-256 unchanged. Live autonomous Bard dispatch remains **`PREREGISTERED_NOT_LAUNCHED`** pending read-only shadow-mode validation against real VRAMorama logs.
