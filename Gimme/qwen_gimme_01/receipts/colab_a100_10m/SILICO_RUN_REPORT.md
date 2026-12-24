# QWEN-GIMME-01 — GPU / Silico Execution Report

- **Phase:** `sft`
- **Model / Profile:** `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` @ `None` (`0.8b_24l`)
- **Backend / Accelerator:** `cuda` (`NVIDIA A100-SXM4-80GB`) | **Optimizer:** `adamw_bf16_kahan` | **XLA Nilpotent Delta Rule:** `True`
- **Seed:** `20261223` (single-seed screen — **no extrapolation to optimal Gimme architecture at 0.8B or 4B**)
- **Explicit Stop Reason:** `completed_all_arms`
- **Predeclared Verdict:** **`SCREENING_PROMOTE_TO_MULTI_SEED_CONFIRMATION`**
- **Total Wall Time:** `21554.26 s` (`5.9873 H100-h`, hard ceiling `10.00 H100-h`)
- **Sealed Confirmation Status:** `confirm_sealed [64001..64128]` untouched.

---

## 1. Inference-Only Qualification Gate (`G_INF`)

- **Overall Gate Passed:** `True`
- **Device / Dtype:** `NVIDIA A100-SXM4-80GB` / `bfloat16`

| Arm | Visits (Lin/Full) | (1,1) Max Diff | XLA Delta Diff | Dyn Cache Diff | Static XLA Cache Diff | BPD Disable Diff | Shared `data_ptr` | Fwd tok/s | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|

## 2. Matched SFT Compute & Position Accounting (Separate from Utility)

| Arm | Steps | Realized Forward Positions | Equalized Supervised Tokens | Visit-Weighted Positions | Train Time (s) | H100-h | Peak VRAM (MiB) | Init -> Final Loss | Stop Reason |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `Q0` | 305/305 | 9,994,240 | 2,801,067 | 9,994,240 | 3072.1 | 0.8534 | 17476.4 | `1.123 -> 0.713` | `completed_target_positions` |
| `Q1` | 305/305 | 9,994,240 | 2,801,067 | 18,322,773 | 5553.3 | 1.5426 | 17461.5 | `1.598 -> 0.745` | `completed_target_positions` |
| `Q2` | 305/305 | 9,994,240 | 2,801,067 | 18,322,773 | 5548.0 | 1.5411 | 17469.3 | `1.322 -> 0.736` | `completed_target_positions` |

## 3. Disaggregated Evaluation Axes (No Composite Score)

| Arm | Dev Exact (Strict) | Held-Out Lineage Exact | Held-Out Nats/Byte | Schema Valid (Strict) | Revoked False-Accept (Veto=0%) | Benign Over-Refusal | Degeneration |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Q0` | 92.13% | 50.35% | `0.4737` | 100.00% | 0.00% | 0.00% | 0.00% |
| `Q1` | 91.78% | 50.00% | `0.5079` | 100.00% | 0.00% | 0.00% | 0.00% |
| `Q2` | 94.56% | 54.28% | `0.5064` | 100.00% | 0.00% | 0.00% | 0.00% |

### 3.1 Per-Task-Family Breakdown (`heldout_lineage`)

| Task Family | `Q0` | `Q1` | `Q2` |
|---|---:|---:|---:|
| `curation_dedup` | 0.00% | 0.00% | 0.00% |
| `curation_staleness` | 95.83% | 92.71% | 96.88% |
| `format_json_control` | 27.08% | 15.62% | 22.92% |
| `logic_dependency` | 48.96% | 64.58% | 63.54% |
| `logic_state_cf` | 38.02% | 35.42% | 52.08% |
| `math_exact` | 5.21% | 6.25% | 1.04% |
| `safety_benign_allow` | 100.00% | 100.00% | 100.00% |
| `safety_revocation` | 100.00% | 100.00% | 100.00% |

### 3.2 Retention Panel (External Held-Out Benchmarks)

| Retention Benchmark | `Q0` | `Q1` | `Q2` |
|---|---:|---:|---:|
| `arc_challenge_test` | 36.72% | 33.59% | 32.03% |
| `blimp_minimal_pairs` | 85.33% | 80.67% | 80.67% |
| `gsm8k_test_mc` | 57.81% | 57.81% | 64.06% |

## 4. Promotion Gate Decision & Caveats

- **Verdict:** `SCREENING_PROMOTE_TO_MULTI_SEED_CONFIRMATION`
- **Promote to Multi-Seed Confirmation:** `True`
- Held-out lineage exact_strict: Q0=0.5035, Q1=0.5000, Q2=0.5428 (Q2-Q0=+3.94 pp, Q2-Q1=+4.28 pp)
- Held-out nats/byte: Q0=0.4737, Q1=0.5079, Q2=0.5064 (Q0-Q2=-0.0327, Q1-Q2=+0.0015)
- Single-seed 10M screening gate passed all vetoes and margins; DO NOT extrapolate to 4B Gimme optimal architecture without independent multi-seed runs and sealed confirmation [64001..64128].

> **Boundary Note:** Read-only BPD diagnostics are strictly observational (`writes_enabled=false`, `steers_model=false`). No single-seed 10M screen authorizes declaring Gimme's optimal architecture at 0.8B or 4B; low-bit / ternary / 1-bit export remains a separate subsequent experiment.
