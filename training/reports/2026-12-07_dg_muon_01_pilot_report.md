# DG-MUON-01 Pilot Report (2026-12-07)

**Verdict: `HOLD`** (incomplete qualification — Colab TPU `v5e-1` allocation blocked by an already-active unrelated `v5e-1` assignment on the account; zero retries attempted; `0.00 CU` billed to `dg-muon-01`).

## Source & Scope Pins

- **Repository:** `MoralityLabAI/DataGoblin`
- **Branch:** `research/aleph-2b-muon-tpu-plan-20261207`
- **Pinned baseline commit:** `c2e1c1ea23712a3d19bf5e829a0a863ad1324fd0`
- **Draft PR:** [#310](https://github.com/MoralityLabAI/DataGoblin/pull/310)
- **Probe entrypoint:** `training/aleph_next/muon01/probe.py`
- **Runbook:** `training/aleph_next/muon01/README.md`

## Phase A — Zero-CU Preflight

Minimal portability/lint fixes applied to `training/aleph_next/muon01/probe.py` (no algorithmic or TPU runtime behavior change on Linux):
- Guarded Unix-only `import resource` so `--self-test` runs cleanly on Windows hosts (`ru_maxrss` behavior on Linux TPU VMs unchanged).
- Fixed two Ruff findings (`SIM300` Yoda condition on `session_elapsed_seconds >= 0`, `I001` local import ordering).

Verification results:
- `python training/aleph_next/muon01/probe.py --self-test`: **PASS** (`torch 2.15.0+cpu`)
- `ruff check .`: **PASS** (0 errors)
- CLI guard checks (`missing_watchdog`, `excessive_budget`, `full2b_forbidden`): **PASS** (all exit code `2`)
- `python -m pytest -q`: **PASS for all Aleph / continuation10b tests** (1 unrelated pre-existing Windows CRLF newline failure in `tests/unit/test_rlt_gym_pretrained_exit_ingest.py::test_cross_split_leakage_rejected`, where `write_text` writes `\r\n` vs SHA-256 over `\n`).

## Phase B — Single TPU v5e-1 Allocation Attempt

- **Independent external watchdog:** Armed on host at `2026-12-07T13:37:19Z` before allocation; disarmed cleanly at `2026-12-07T13:40:19Z` after verifying no `dg-muon-01` session existed.
- **Colab CLI:** `colab v0.8.0` (authenticated Pro+ account).
- **Pre-allocation audit (`2026-12-07T13:36:48Z`):**
  - Balance: `226.07 CU`
  - Live usage rate: **`3.43 CU/hr`** (note: higher than historical `3.26 CU/hr`; at `3.43 CU/hr`, 1 CU = `1,049 s`, leaving `929 s` max wall after the `120 s` disconnect reserve)
  - Active assignments: `1` (pre-existing unrelated `V5E1` TPU session, left completely untouched)
- **Allocation attempt (`2026-12-07T13:37:19Z`):**
  - Command: `colab new --tpu V5E1 -s dg-muon-01` (180 s timeout)
  - Outcome: Timed out after `180.0 s` without provisioning a second TPU `v5e-1` runtime (account already held an active `v5e-1` assignment).
  - Retries: **0** (strictly prohibited by DG-MUON-01 hard spend envelope).
- **Post-attempt audit (`2026-12-07T13:40:28Z`):**
  - Balance: `225.80 CU` (`0.27 CU` account delta over `3m 46s` attributable to the pre-existing `3.43 CU/hr` TPU assignment; `0.00 CU` billed to `dg-muon-01`)
  - Active assignments: `1` (only the pre-existing unrelated `V5E1` session; `dg-muon-01` absent)

### Benchmark Matrix Status

| Step | Scope | Status |
|---|---|---|
| 1 | Width-2048 matrix benchmarks (`AdamW` vs TPU-assisted hybrid `Muon`) | UNRUN (allocation blocked) |
| 2 | Matched full-size Aleph 1B synthetic training groups (`AdamW` vs `Muon`) | UNRUN (allocation blocked) |
| 3 | Optional width-3072 individual matrix benchmarks | UNRUN (allocation blocked) |

No model checkpoints were downloaded, no production data was consumed, no active training was modified, and no full 2B model was allocated.

## Phase C — Decision

**Official TPU `v5e-1` Verdict: `HOLD`** (incomplete TPU qualification because a second Colab TPU `v5e-1` runtime could not be provisioned while an existing `v5e-1` assignment was active; zero automatic retries).

**Local RTX 5080 CUDA Characterization: `MEMORY_ONLY`** (see below — GPU-assisted hybrid Muon reduces host optimizer state by `3.60 GB` at 1B and speeds up the host-offload optimizer step by `11–20%`, but because forward+backward dominates group wall time, end-to-end throughput gain is `<1%` vs the `>=10%` `SPEED_CANDIDATE` threshold).

## Local RTX 5080 CUDA Validation (Zero-CU)

Executed via `training/aleph_next/muon01/probe_cuda.py` (reusing exact `shapes()`, `is_muon()`, `ns()`, `adam_step()`, `muon_step()`, `Aleph`, `prepare_tpu_working_model()`, `HostOffloadFP32AdamW`, and `make_tpu_loss_fn(..., remat=True)`):
- **Hardware / Runtime:** `NVIDIA GeForce RTX 5080 Laptop GPU` (`sm_120`, `17.09 GB` VRAM, `15.69 GB` free), `PyTorch 2.11.0+cu128`, `20` host CPU threads.
- **Direction parity (CPU vs CUDA BF16 5-step Newton–Schulz):**
  - `(32, 96)`: relative L2 = `0.000195` (<= `0.15` PASS)
  - `(96, 32)`: relative L2 = `0.004352` (<= `0.15` PASS)
  - `(32, 32)`: relative L2 = `0.000000` (PASS); zero-matrix exact `0` (PASS).

### Streamed Per-Shape Matrix Benchmarks (RTX 5080)

| Width | Shape Group | Shape | Count | AdamW median (s) | Muon median (s) | Pure GPU NS (ms) |
|---|---|---|---:|---:|---:|---:|
| 2048 (1B) | `q_o` | `[2048, 2048]` | 28 | 0.031 | 0.016 | 5.0 |
| 2048 (1B) | `k_v` | `[512, 2048]` | 28 | 0.000 | 0.000 | 0.0 |
| 2048 (1B) | `core_up_gate` | `[8960, 2048]` | 20 | 0.125 | 0.110 | 15.7 |
| 2048 (1B) | `core_down` | `[2048, 8960]` | 10 | 0.109 | 0.094 | 15.3 |
| 2048 (1B) | `shell_up_gate` | `[8192, 2048]` | 8 | 0.094 | 0.094 | 15.7 |
| 2048 (1B) | `shell_down` | `[2048, 8192]` | 4 | 0.094 | 0.094 | 15.3 |
| 2048 (1B) | `tied_embed` (AdamW) | `[49152, 2048]` | 1 | 0.954 | 0.954 | — |
| **2048 (1B)** | **Projected group sum** | — | **128** | **6.540 s** | **5.670 s (-13.3%)** | **780 ms total** |
| 3072 (2B) | `q_o` | `[3072, 3072]` | 28 | 0.062 | 0.047 | 10.3 |
| 3072 (2B) | `k_v` | `[768, 3072]` | 28 | 0.016 | 0.015 | 5.0 |
| 3072 (2B) | `core_up_gate` | `[11520, 3072]` | 20 | 0.219 | 0.187 | 31.0 |
| 3072 (2B) | `core_down` | `[3072, 11520]` | 10 | 0.203 | 0.188 | 41.7 |
| 3072 (2B) | `shell_up_gate` | `[12288, 3072]` | 8 | 0.234 | 0.219 | 47.0 |
| 3072 (2B) | `shell_down` | `[3072, 12288]` | 4 | 0.219 | 0.203 | 41.7 |
| 3072 (2B) | `tied_embed` (AdamW) | `[49152, 3072]` | 1 | 1.188 | 1.188 | — |
| **3072 (2B)** | **Projected group sum** | — | **128** | **12.530 s** | **11.108 s (-11.3%)** | **2,000 ms total** |

### End-to-End Direct-A Training on RTX 5080 (`B=1`, `remat=True`, Fused SDPA, 128 microbatches = 262,144 positions)

- **Full Aleph 1B (`d=2048`, `999,352,320` params) Hybrid Muon warmup:** Passed forward + remat backward + on-GPU FP32 gradient accumulation with **`8.88 GB` peak allocated / `9.38 GB` reserved VRAM** (`7.71 GB` headroom on 17.09 GB GPU) and **`10.34 GB` host peak RSS** (vs host Windows virtual commit limit `13.28 GB`, which rejected 1B AdamW's `12+ GB` host state at init and 1B Muon's full-model D2H grad list copy at step end; 49.3 GB cloud hosts have ample headroom).
- **Matched Direct-A (`d=1024`, `275,018,752` params, 14 physical / 24 executed blocks, identical seed `137` & packed inputs, separate processes):**

| Metric | Incumbent AdamW | Hybrid Muon | Delta |
|---|---:|---:|---:|
| Pre-update loss | `11.300660642859` | `11.300660642859` | `0.0` (exact) |
| Global grad norm | `0.482215434` | `0.482220590` | `+1.07e-5` rel |
| Optimizer wall (s) | `7.672` | `6.156` | **`-19.8%`** |
| Full group wall (s) | `67.734` | `67.234` | `-0.74%` |
| End-to-end throughput (`pos/s`) | `3,870.20` | `3,898.98` | **`+0.74%`** |
| Peak VRAM alloc / reserved (GB) | `3.73 / 4.05` | `3.73 / 4.05` | `0.00` |
| Host peak RSS (GB) | `6.75` | `5.96` | **`-11.8%` (`-795 MB`)** |

**Engineering implication:** Eliminating the second moment `v` on the 98 hidden matrices saves host memory bandwidth (making the hybrid Muon optimizer step `11–20%` faster than host AdamW even with the GPU BF16 Newton–Schulz round-trip) and cuts host/checkpoint state by `3.60 GB` at 1B (`11.99 -> 8.40 GB`). Because forward+backward dominates group wall time, wall-clock `pos/s` gain is `<1%` on RTX 5080 (and idealized upper bound on TPU `v5e-1` is `~2–3%` from optimizer time alone). Any `>=10%` CU-to-loss win from Muon on Aleph would therefore need to come from **token efficiency** (faster loss per token) rather than raw step throughput.

## Phase D — Midstream Migration

**Status: SKIPPED / HOLD.** Midstream migration preparation and execution remain gated on a completed TPU `v5e-1` qualification run demonstrating `SPEED_CANDIDATE` (>=10% measured end-to-end throughput improvement with adequate HBM headroom).

## Reproduction (When `Active assignments: 0`)

Verify `colab usage` shows `Active assignments: 0` and record the live rate `R` (currently `3.43 CU/hr`), arm an independent host-side `colab stop -s dg-muon-01` watchdog at `<= min(900, floor(3600/R) - 120)` seconds, then run from a fresh TPU `v5e-1` session with receipt output outside the Git checkout:

```bash
# 1. Width-2048 matrix benchmarks
timeout --signal=TERM --kill-after=5s "${WALL}s" python3 training/aleph_next/muon01/probe.py \
  --execute --outer-watchdog-confirmed --mode matrix --width 2048 \
  --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED" \
  --wall-seconds "$WALL" --out "$RECEIPT_DIR/1b_matrix.jsonl"

# 2. Matched full1b synthetic groups (only if remaining budget covers both arms)
timeout --signal=TERM --kill-after=5s "${WALL_ADAMW}s" python3 training/aleph_next/muon01/probe.py \
  --execute --outer-watchdog-confirmed --mode full1b --arm adamw --groups 1 --width 2048 \
  --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED_A" \
  --wall-seconds "$WALL_ADAMW" --out "$RECEIPT_DIR/1b_adamw.jsonl"

timeout --signal=TERM --kill-after=5s "${WALL_MUON}s" python3 training/aleph_next/muon01/probe.py \
  --execute --outer-watchdog-confirmed --mode full1b --arm muon --groups 1 --width 2048 \
  --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED_M" \
  --wall-seconds "$WALL_MUON" --out "$RECEIPT_DIR/1b_muon.jsonl"
```
