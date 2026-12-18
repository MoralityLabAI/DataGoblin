# DG-CUDA-04 Phases A–C Report: First Verified Real-Data Aleph 1B Hybrid Muon Continuation on RTX 5080

- **Date:** 2026-12-08
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (`sm_120`, 16 GiB VRAM), 48 GiB physical RAM, 40 GiB Windows pagefile (`89.2 GiB` commit limit)
- **Branch / PR:** `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Driver:** `training/aleph_next/muon01/real_data_continuation.py` (pinned to DG-CUDA-04A native-stream implementation + `_state_norms` and `--expected-v2-manifest-sha256`)
- **Resource Wrapper:** `vramorama` (`--vram 12.5G --min-avail-commit-gib 32 --settle 120 --strict-fifo --after pid:<active_gpu_job>`) + independent Windows Job Object watchdog
- **Runtime Caps:** `12.5 GiB` CUDA allocator cap, `1.5 GiB` host physical/commit reserve
- **Colab CUs Consumed:** `0`
- **Production Pointer Promoted:** `false` (canonical checkpoint and `LATEST.json` untouched)
- **Floodgates Extraction During Training:** `disabled`
- **Overall Verdict:** **`PASS`** (Phases A, B, and C all passed pre-registered exact and numerical parity gates; execution stopped after Phase C per charter)

---

## 1. Phase A — Checkpoint Custody & Corpus Lineage

### Parent Checkpoint Selection & Verification
- **Source Checkpoint:** Native TPU v5e-1 AdamW `v1` checkpoint `stage_400m_gold_tpu_v5e1/group_1528_8a77ed2989af` (already resident locally on scratch storage; its `7,929,897`-byte `state.pt` was fetched from `AlephFunk/aleph-10b-stage-100m-checkpoints` and verified bit-for-bit against `manifest.json` before staging into isolated scratch).
  - *Transparency note:* Newer checkpoints (`stage_next450m_tpu_v5e1` and `stage_neon3110m_tpu_v5e1`) exist in the remote Hugging Face repository, but were not resident on local disk. Using the locally verified `400M` (`step=1528`) checkpoint paired with the locally resident `400M -> 450.07M` (`shard_01`) 9-lane corpus release avoided a 12 GiB network download while exercising a 100% authentic native AdamW `v1` checkpoint and admitted stage transition.
- **Schema:** `aleph.direct-a.continuation.v1`
- **Clocks at Parent:** `step = 1528`, `absolute_positions = 400,000,000`
- **Verified Hashes:**
  - `manifest_sha256`: `dd1ea607548f1b73e2666e8828323dc0b841408701eaa5825481848f1f7ee79e`
  - `recipe_sha256`: `58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87`
  - `tokenizer_sha256`: `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`
  - `state_sha256`: `3c0120b29ebff0dd6d3213e997d7bf37c5ff44bb4f2ffd8e4f86375769c43d40` (`7,929,897` bytes)
  - `handoff_sha256`: `344053f1a775b49284548aad79411c0730e47daad85368dfe939e1057b18fd03`
  - **Shards Verified:** `128 / 128` parameter shards (`12,000,442,444` bytes total staged into isolated scratch; `74.29 GiB` free remaining on staging drive).

### Admitted Corpus Release & Stage Transition
- **Release:** `400M -> 450.07M` (`shard_01`, 9 lanes: `frontier_reasoning`, `general_edu`, `general_math`, `general_sci`, `native_research`, `owned_formal_lean`, `owned_games`, `research_taste`, `titrated_synthetic`).
- **Stage Transition Classification:** **Registered stage transition** (`stage_start_positions = 400,000,000 == parent.absolute_positions`, executed with `--allow-stage-transition`, `mode = stage_transition_fresh_cursor`).
- **Verified Corpus Hashes:**
  - `index_sha256`: `1e4d69aafb4c66f5a3231942d81fd20c5bcd7bd018a57cad8d6fdc3609c43cd8`
  - `replay_sha256`: `ef6576fdbeab2d889eb1cbb0f36549f56c1d7232592a88b35419a9f00f85967e`
- **Cross-Backend RNG Note:** Parent `v1` was saved on TPU v5e (`torch 2.14.1+cpu` XLA backend). On migration to RTX 5080 CUDA (`torch 2.11.0+cu128`), native Python/NumPy/CPU Torch RNG states were restored from `state.pt` and the CUDA generator was deterministically seeded from `global_step = 1528`. Subsequent `v2` save/restore on CUDA preserved and restored the full native Python/NumPy/CPU/CUDA RNG payload.

### Canonical Custody Verification (Post-Run)
- Canonical `manifest.json` SHA-256 unchanged: `dd1ea607548f1b73e2666e8828323dc0b841408701eaa5825481848f1f7ee79e`
- Canonical `LATEST.json` unchanged (`step = 1528`, `sha256 = dd1ea607548f1b73e2666e8828323dc0b841408701eaa5825481848f1f7ee79e`, file SHA-256 `6895b8df6ac0f674af4035e941ef567c156b76e7abbd880973a921c8dff341e6`).

---

## 2. Phase B — Disposable Two-Microbatch Real-Data Smoke

Executed in a disposable process from the isolated `400M` parent with `arm = muon`, `migration_policy = zero` (`98` Muon tensors / `898,629,632` params, `30` AdamW tensors / `100,722,688` params; `assignment_sha256 = 8ddc948d6788f2e8f0c4653c38c01497f885dff3575f1fdc5bf95557b3f3ed2b`).

| Metric | Value |
| --- | --- |
| Packs / Positions / Valid Labels | `2` / `4,096` / `4,093` |
| Learning Rate | `2.5e-4` |
| Real-Data Loss | `3.386542` |
| Global Grad Norm / Clip | `1.925099` / `0.519454` |
| Forward+Backward / Optimizer Time | `2.953 s` / `6.193 s` (`NS roundtrip 1.740 s`) |
| Clocks After Smoke | `global_step = 1529`, `adamw_step = 1529`, `muon_step = 1`, `abs_pos = 400,004,096` |
| Peak CUDA Reserved / Allocated | `8.74 GiB` (`9,386,852,352 B`) / `8.27 GiB` (`8,876,320,256 B`) |
| Host Peak RSS | `11.47 GiB` (`12,027,472 KiB`) |

---

## 3. Phase C — Full-Group Execution, Scratch `v2` Checkpoint & Restart Parity

### Pre-Registered Numerical Tolerances (Declared Before Execution)
- **Exact (`0` tolerance):** `saved_v2_manifest_sha256 == restored_v2_manifest_sha256`, `group_sha256`, `cursor_sha256`, `positions`, `labels`, `lr`, and all optimizer/token clocks (`global_step`, `adamw_step`, `muon_step`, `absolute_positions`).
- **CUDA BF16 Tolerances (Uninterrupted vs Fresh-Process Restored Group 2):**
  - `loss_rel_diff <= 1e-4`
  - `grad_norm_rel_diff <= 1e-3`
  - `master_l2_rel_diff <= 1e-5`
  - `muon_m_l2`, `adamw_m_l2`, `adamw_v_l2` relative diff `<= 1e-3`

### Group 1 (Fresh Parent Restore -> Save `v2`)
- **Group Digest:** `21e4f5862c717f0c1057da581a518c8e651566ff44f56f53c324314dec225891` (matched `REPLAY.json` step 1)
- **Packs / Positions / Valid Labels / Padding:** `128` / `262,144` / `261,685` / `0` (9 active lanes)
- **Loss / Grad Norm / Clip / LR:** `3.194209` / `0.774491` / `1.0` / `2.5e-4`
- **Timing / Throughput:** `112.344 s` (`fwd+bwd 106.031 s`, `opt 6.314 s`, `NS 1.755 s`) -> **`2,333.4 pos/s`**
- **Clocks After Group 1:** `global_step = 1529`, `adamw_step = 1529`, `muon_step = 1`, `absolute_positions = 400,262,144`
- **Cursor SHA-256:** `2165c1c2fd295953e384fb3e7aa1bbe6de1e94db41add1977e2eac6aadaf0a3d`
- **Saved Scratch `v2` Checkpoint:**
  - Directory: `v2_step_1529_8a156531c151`
  - Pinned `manifest_sha256`: `e66f3abf1579bb5800bbef741bc72bde22e7ecfba9c018472478872f086563d7`
  - Total Size: `8,405,912,455` bytes (`7.829 GiB` — 30% smaller than `v1` AdamW `11.18 GiB` due to single Muon momentum buffer on 898.6M hidden parameters)
  - Save Time: `49.3 s`

### Group 2 Parity: Uninterrupted vs Fresh-Process Restored (`--expected-v2-manifest-sha256` Pinned)

| Check | Uninterrupted (C.1) | Fresh-Process Restored (C.2) | Diff / Match | Gate | Status |
| --- | --- | --- | --- | --- | --- |
| `v2` Manifest SHA-256 | `e66f3abf1579bb58...` | `e66f3abf1579bb58...` | Exact | Exact | **PASS** |
| Resume Mode | — | `same_stage_resume` | Exact | Exact | **PASS** |
| `group_sha256` | `b3a8f22f702cbc54...` | `b3a8f22f702cbc54...` | Exact | Exact | **PASS** |
| `cursor_sha256` | `fb133ecac5402cc4...` | `fb133ecac5402cc4...` | Exact | Exact | **PASS** |
| Packs / Positions / Labels / Pad | `128 / 262,144 / 261,686 / 0` | `128 / 262,144 / 261,686 / 0` | Exact | Exact | **PASS** |
| Clocks (`global / adamw / muon / pos`) | `1530 / 1530 / 2 / 400,524,288` | `1530 / 1530 / 2 / 400,524,288` | Exact | Exact | **PASS** |
| Learning Rate | `0.00025` | `0.00025` | Exact | Exact | **PASS** |
| **Real-Data Loss** | `3.2110288435197623` | `3.2110288435197623` | **`0.0`** | `<= 1e-4` | **PASS** |
| **Grad Norm** | `0.5129777193069458` | `0.5129767060279846` | **`1.98e-6`** | `<= 1e-3` | **PASS** |
| **FP32 Master L2** | `536.8621725876525` | `536.8621729032476` | **`5.88e-10`** | `<= 1e-5` | **PASS** |
| **Muon Momentum L2** | `0.0435961552623374` | `0.0435961831884353` | **`6.41e-7`** | `<= 1e-3` | **PASS** |
| **AdamW `m` L2** | `0.0743210959976624` | `0.0743208007812214` | **`3.97e-6`** | `<= 1e-3` | **PASS** |
| **AdamW `v` L2** | `0.0003626076544244` | `0.0003626078101452` | **`4.29e-7`** | `<= 1e-3` | **PASS** |
| Throughput (`pos/s`) | `2,373.7` (`110.44 s`) | `2,186.5` (`119.89 s`) | — | — | Observed |

---

## 4. Hardware & Host Telemetry (5-Second Sampling, 106 Samples, 532.3 s Total)

| Telemetry Metric | Observed Range / Peak | Bound / Cap |
| --- | --- | --- |
| GPU Temperature | `61.0 – 85.0 °C` | Safe (no thermal shutdown) |
| GPU Power Draw | `15.44 – 107.92 W` | Nominal RTX 5080 Laptop |
| GPU Graphics Clock | `180 – 1,500 MHz` | Nominal |
| Peak VRAM (`nvidia-smi` / Torch Reserved) | `9,200 MiB` (`8.98 GiB`) / `8.74 GiB` | `<= 12.5 GiB` cap |
| Min Available Physical RAM | `10.45 GiB` | `>= 1.5 GiB` reserve |
| Min Available Windows Commit | `29.57 GiB` (admitted at `> 46 GiB`) | `>= 32 GiB` launch / `>= 1.5 GiB` reserve |
| Peak Process RSS | `11.47 GiB` (`12,028,628 KiB`) | Bounded |

---

## 5. Reproducibility Instructions

1. Stage and verify an isolated copy of the `v1` parent checkpoint outside the Git checkout (`--phase stage_parent` or SHA-256 verification of `manifest.json`, `state.pt`, and all 128 parameter shards).
2. Queue execution behind any active GPU workload via `vramorama`:
   ```powershell
   vramorama run --vram 12.5G --owner dg-cuda-04-bc --min-avail-commit-gib 32 --settle 120 --strict-fifo --wait 14400 -- \
     python training/aleph_next/muon01/real_data_continuation.py \
       --execute --outer-watchdog-confirmed --arm muon --migration-policy zero \
       --phase <smoke|restart_save|restart_restore> \
       --isolated-parent-dir <ISOLATED_PARENT_DIR> \
       --expected-parent-sha256 dd1ea607548f1b73e2666e8828323dc0b841408701eaa5825481848f1f7ee79e \
       --expected-recipe-sha256 58fd8c2805f04ed918b4547d5a177624f839648c6be98dc749426ba39cd32e87 \
       --stage-base <STAGE_SHARD_DIR> --stage-index <STAGE_SHARD_DIR>/index.json \
       --expected-index-sha256 1e4d69aafb4c66f5a3231942d81fd20c5bcd7bd018a57cad8d6fdc3609c43cd8 \
       --stage-replay <STAGE_SHARD_DIR>/REPLAY.json \
       --expected-replay-sha256 ef6576fdbeab2d889eb1cbb0f36549f56c1d7232592a88b35419a9f00f85967e \
       [--allow-stage-transition] [--scratch-ckpt-root <SCRATCH_V2_ROOT>] \
       [--expected-v2-manifest-sha256 <PINNED_SAVED_V2_SHA256>] \
       --gpu-cap-gib 12.5 --host-reserve-gib 1.5 --wall-seconds 1200 --out <EXTERNAL_RECEIPT_JSONL>
   ```
3. Run Phase B (`smoke`), Phase C.1 (`restart_save`), verify `LATEST_V2.json` matches the `saved_v2` receipt hash, then run Phase C.2 (`restart_restore`) with `--expected-v2-manifest-sha256` pinned to the independent save receipt hash.

---

## 6. Next Gate (Deferred Pending Human Review)

Per the DG-CUDA-04 Phases A–C charter, execution stopped immediately after Phase C parity verification. Phase D (bounded 1M-position continuation + frozen development panel before/after + matched AdamW / mapped-momentum Muon controls) and Phase E (isolated read-only Floodgates extraction) remain gated on human review of these results.
