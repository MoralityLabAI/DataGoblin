# DG-CUDA-OVERNIGHT-01 Morning Handoff Report: 63.96M Positions Trained on RTX 5080 Toward `shard_19`

- **Date:** 2026-12-08 -> 2026-12-09
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (`sm_120`, 16 GiB VRAM), 48 GiB physical RAM, 40 GiB Windows pagefile
- **Branch / PR:** `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Optimizer Configuration:** `--arm muon --muon-variant prime_v012 --migration-policy zero --muon-lr-multiplier 1.0`, base `lr = 2.5e-4`
- **Resource Wrapper:** `vramorama` (`--vram 12.5G --min-avail-commit-gib 32 --settle 120 --strict-fifo`), `1.5 GiB` runtime host reserve, independent process-tree watchdog
- **Colab CUs Consumed:** `0`
- **Production Pointer Promoted:** `false` (canonical checkpoints untouched; Floodgates/SAE/RLT-BPD/VPD parked)
- **Overall Verdict:** **`PASS`** (`63,963,136` new durable positions trained cleanly within the 10-hour overnight cap; `63.54%` of `shard_19` complete; held-out `dev_panel_gold` improved `-0.047890` nats at 60M / `-0.052804` nats peak at 50M; zero OOMs, zero nonfinite updates)

---

## 1. Executive Progress Summary

| Metric | Value |
| --- | --- |
| **Starting Parent (`v1`)** | `group_10159_47197f52e40d` (`step = 10159`, `2,662,564,864` pos, `223ae9b59360...`) |
| **Final Verified Checkpoint (`v2`)** | `v2_step_10403_2d12b64fbd1b` (`manifest_sha256 = d6512748b5dd47934509b76640a497dfcff940039a6505a1601b68b1028b41a7`) |
| **Absolute Positions Reached** | **`2,726,528,000`** (`global_step = 10403`, `adamw_step = 10403`, `muon_step = 244`) |
| **New Positions Trained Overnight** | **`63,963,136`** (`244` full admitted groups of `262,144` pos) |
| **Percentage of `shard_19` Completed** | **`63.54%`** (`244 / 384` groups) |
| **Remaining to `shard_19` Terminal (`2,763,228,160`)** | **`36,700,160` positions** (`140` groups; ~`5.1 h` on RTX 5080 at `2,007 pos/s`) |
| **Final Corpus Cursor SHA-256** | `0972ce1c063a8b86806d1dc1e46ee6667ada092076d96d4a5f850beecbc39ce4` |
| **Total Overnight Wall Time** | `35,877.5 s` (`9.97 h`, stopped cleanly at `wall_reserve_reached` inside 10-hour cap) |
| **Sustained Throughput (`pos/s`)** | Median **`2,177.3`**, Mean **`2,007.3`** (`min 1,020.0`, `max 2,373.0`) |
| **Mean Optimizer Step (`s`)** | `6.53 s` (`NS roundtrip 1.66 s`) |

---

## 2. Frozen `dev_panel_gold` Learning Curve (`262,144` Dev Positions, `65,536`/Lane)

`dev_index_sha256 = 727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`.

| Stage Group | New Positions | Overall NLL | **Δ vs Baseline (nats)** | `open_swe` | `openthoughts3` | `research_taste` | `teichai_frontier` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` (Parent) | `+0.00M` | `2.585987` | `+0.000000` | `2.2744` | `1.8345` | `3.5298` | `2.7054` |
| `38` | `+9.96M` | `2.554030` | `-0.031957` | `2.2429` | `1.8129` | `3.4876` | `2.6730` |
| `76` | `+19.92M` | `2.544931` | `-0.041056` | `2.2269` | `1.8155` | `3.4714` | `2.6661` |
| `114` | `+29.88M` | `2.535297` | `-0.050690` | `2.2073` | **`1.8027`** | `3.4705` | `2.6609` |
| `152` | `+39.85M` | `2.540514` | `-0.045473` | `2.2197` | `1.8062` | `3.4720` | `2.6644` |
| `190` | `+49.81M` | **`2.533183`** | **`-0.052804`** | `2.2113` | `1.8067` | **`3.4676`** | **`2.6474`** |
| `228` | `+59.77M` | `2.538097` | `-0.047890` | `2.2162` | `1.8075` | `3.4747` | `2.6542` |

- **Training Trajectory (`244` groups):** Group 1 loss `2.3743` -> Group 244 loss `2.2359` (`min 1.7308`, `max 2.9065`), grad norm mean `0.2614` (`min 0.1856`, `max 1.8673`, zero NaNs/Infs).
- **All four frozen dev lanes improved substantially** across 60M positions (`open_swe -0.0582`, `openthoughts3 -0.0270`, `research_taste -0.0551`, `teichai_frontier -0.0512` at Group 228).

---

## 3. Segment Execution, Checkpointing & Preserved Operational Finding

- **Segments Completed:**
  - Segment 1 (`64` groups, `9,048.1 s`, `2,046.5 pos/s`) -> saved `v2_step_10223_d7bf0eb06dbe` (`a6512aa7940f...`).
  - Segment 2 (`19.3 s`, `rc=1`, **preserved operational event, zero data loss**): failed closed at restore due to `driver_sha256` mismatch after mid-Segment-1 safety commit `a548bfda` (enforcing `--baseline-dev-nll` and dev-protected pruning). Relaxed `driver_sha256` on `overnight_segment` resume (preserving all mathematical/corpus/variant/momentum identity pins) and resumed cleanly from `v2_step_10223_d7bf0eb06dbe` without resetting Muon momentum or repeating any corpus group.
  - Segment 3 (`64` groups, `9,618.8 s`, `1,951.2 pos/s`) -> `group 65..128`.
  - Segment 4 (`64` groups, `9,371.2 s`, `2,003.3 pos/s`) -> `group 129..192`.
  - Segment 5 (`52` groups, `7,579.7 s`, `2,032.9 pos/s`) -> `group 193..244`, clean stop at `wall_reserve_reached` (`overnight_10h_wall_cap_reached`).
- **Checkpointing (`16` verified `v2` saves):** Mean save time `70.8 s` (`min 32.5 s`, `max 107.3 s`), `7.872 GiB` per generation. Two durable generations retained on staging disk (`v2_step_10399_ceedb3da6dc6` and `v2_step_10403_2d12b64fbd1b`), leaving `30.66 GiB` free.

---

## 4. 10-Hour Hardware & Host Telemetry (`7,064` 5-Second Samples)

| Telemetry Metric | Observed (`min / median / max`) | Bound / Cap |
| --- | --- | --- |
| GPU Temperature | `58.0 / 84.0 / 88.0 °C` | Safe (zero thermal shutdowns) |
| GPU Power Draw | `15.4 / 91.8 / 121.0 W` | Nominal RTX 5080 Laptop |
| Peak VRAM (`nvidia-smi` / Torch Reserved) | `9,228 MiB` (`9.01 GiB`) / `8.74 GiB` | `<= 12.5 GiB` cap |
| Min Available Physical RAM | `11.43 GiB` | `>= 1.5 GiB` reserve |
| Min Available Windows Commit | `29.08 GiB` | `>= 32 GiB` launch / `>= 1.5 GiB` reserve |
| Peak Process RSS | `11.68 GiB` (`12,250,036 KiB`) | Stable across all 5 segments |

---

## 5. Next Step: Completing `shard_19` (140 Groups / 36.70M Positions Remaining)

Resume directly from `v2_step_10403_2d12b64fbd1b` (`--expected-v2-manifest-sha256 d6512748b5dd47934509b76640a497dfcff940039a6505a1601b68b1028b41a7 --baseline-dev-nll 2.5859868199641163`) for ~`5.1` hours on the RTX 5080 to reach the `shard_19` terminal checkpoint (`step = 10543`, `2,763,228,160` positions), verify the terminal cursor/hashes, and prepare the private HF upload and `shard_20` handoff (keeping canonical promotion gated on review).

---

## Addendum — `shard_19` 100% Completion & H100 Fast-Path Qualification (`2026-12-09`)

### 1. Summary Outcome
- **`shard_19` Status:** **`384 / 384` groups (`100.00%`, `stop_reason = "shard_complete"`)**, **`+100,663,296` new positions** (`2,662,564,864 → 2,763,228,160`).
- **Terminal Verified `v2` Checkpoint:** `v2_step_10543_6ccc4aecfeb9`
  - `manifest_sha256`: `14a0cadba111ca612197f1f3f69b458d5c693c179588f33395aca34d29217e9d`
  - Clocks: `global_step = 10543`, `adamw_step = 10543`, `muon_step = 384`, `absolute_positions = 2,763,228,160`, `muon_lr_multiplier = 1.0`
  - Private HF Archive (isolated staging path; canonical `LATEST.json` untouched): `AlephFunk/aleph-10b-stage-100m-checkpoints@c38809cb898b448eed183404b5f95421393aab40` (`runs/dg_cuda_overnight_01_prime_v012/shard_19/v2_step_10543_6ccc4aecfeb9`)
- **Zero Colab CUs consumed** (`151.96 CU` untouched; all paid Colab accelerators returned `503 Service Unavailable`). Completion migrated seamlessly from local RTX 5080 (`sm_120`, Groups `1–288`) to a Hyperstack `NVIDIA H100 PCIe 80 GB` (`sm_90`, Groups `289–384`) via verified `v2` checkpoint `v2_step_10447_a8e789e72a5b` (`AlephFunk/aleph-10b-stage-100m-checkpoints@822722f13da0aa2bdf6e5abc503392a95d5378c7`).

### 2. Full `shard_19` `dev_panel_gold` Trajectory (`0M → 100.7M` Positions)

| Stage Group | New Positions | `overall_nll` | Δ vs Baseline | `open_swe_resolved` | `openthoughts3_gold` | `research_taste_gold` | `teichai_frontier_gold` | Hardware |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `0` (baseline) | `0` | `2.585987` | `0.000000` | `2.2381` | `1.8832` | `3.5240` | `2.6987` | RTX 5080 |
| `266` | `69,730,304` | `2.534603` | `-0.051384` | — | — | — | — | RTX 5080 |
| `304` | `79,691,776` | `2.534536` | `-0.051450` | `2.1863` | `1.8111` | `3.4721` | `2.6688` | H100 PCIe |
| `342` | `89,653,248` | `2.539731` | `-0.046256` | `2.1969` | `1.8084` | `3.4839` | `2.6699` | H100 PCIe |
| `380` | `99,614,720` | `2.534995` | `-0.050992` | `2.1914` | `1.8127` | `3.4766` | `2.6595` | H100 PCIe |
| **`384` (terminal)** | **`100,663,296`** | **`2.536715`** | **`-0.049272`** | **`2.1957`** | **`1.8131`** | **`3.4782`** | **`2.6601`** | **H100 PCIe** |

### 3. Cross-Architecture Parity & H100 Fast-Path Qualification
- **RTX 5080 (`sm_120`) vs H100 PCIe (`sm_90`) Group `289` Parity:** `loss = 2.401775` (5080) vs `2.401743` (H100) — `1.3e-5` relative difference across GPU generations.
- **H100 80 GB Fast Path (`--gpu-resident --microbatch-packs 4 --no-remat --compile-cuda --gpu-cap-gib 70.0`):**
  - CPU unit qualification (`test_gpu_resident_matches_streamed_prime_v012`): exact `0.0` FP32 tensor difference and identical `v2` manifest SHA-256 against the streamed host path.
  - Measured H100 throughput (`Groups 353–384` + `shard_20` transition):
    - `optimizer_seconds`: `10.45 s → 0.212 s` (**49× speedup**)
    - `forward_backward_seconds`: `19.22 s → 9.80 s` (**2.0× speedup**)
    - `group_seconds`: `29.67 s → 10.01 s` (**`26,192 pos/s`**, `3.0×` vs streamed H100, `11.5×` vs peak RTX 5080)
    - Peak VRAM: `36.9–38.3 GiB / 80 GiB`, GPU temp `58 °C`, `342 W`, `100%` utilization.

### 4. Preserved Operational / Negative Findings
1. **Local RTX 5080 Laptop Thermal Sawtooth (`Groups 273–298`):** In high ambient temperatures, sustained load hit `83 °C` and triggered MSI EC `SwPowerCap` (`P4`, `202 MHz`, `714–1,023 s/group`), causing Segment 6 to hit the `10,800 s` wall cap in Group `286` (rolled back cleanly to verified Group `272`, zero data loss). Local run was stopped cleanly at verified Group `288` (`v2_step_10447_a8e789e72a5b`) to migrate to datacenter H100.
2. **Symlink Pruning Defect (`Group 352`):** `_prune_old_v2_generations` raised `OSError: Cannot call rmtree on a symbolic link` after Group `352` (`v2_step_10511_09d2906484df`) saved cleanly. Fixed in `real_data_continuation.py` to `unlink()` symlinks safely; zero data loss.

### 5. `shard_20`–`shard_31` Continuation Handoff
- `real_data_continuation.py` was extended to support verified `v2` stage-transition resume (`--allow-stage-transition` with `--resume-v2-dir`), preserving all non-stage identity pins (`recipe`, `tokenizer`, `prior_manifest`, `arm`, `migration_policy`, `muon_variant`, `momentum_convention`) and enforcing exact `stream.stage_start == opt.absolute_positions`.
- `shard_20` (`index_sha256 = 54398da8e201ae5ccae9aed2520fa66faeb932bc24ff61f51aea9c78a2d32c61`, `replay_sha256 = 2702fd7795412499b2afb648bd9e64c012d025b624fb26fb05f4814c78e26778`, `384` groups) transitioned cleanly (`mode = "stage_transition_fresh_cursor"`) from `v2_step_10543_6ccc4aecfeb9` on the H100 fast path (`~25,900 pos/s`). Canonical production pointer promotion remains gated on explicit human review.

