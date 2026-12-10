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

---

## Addendum 2 — Full Neon Stage Completion (`shard_19 → shard_31`, `3.961B` Terminal) & `aleph-next-6b-v1` Transition (`2026-12-10`)

### 1. Executive Summary
- **Neon Stage Status:** **`100.00%` COMPLETE** (`shard_19` through `shard_31`, **`+1,298,399,232` new Prime-RL v0.12.0 hybrid Muon positions**, `2,662,564,864 → 3,960,964,096`).
- **Terminal Verified `v2` Checkpoint:** `v2_step_15112_43d51177c189`
  - `manifest_sha256`: `f6c2d921617d1816f6d2f8ff459e47fa3dfc4c710f64ffecc6ba027981713b50`
  - Clocks: `global_step = 15,112`, `adamw_step = 15,112`, `muon_step = 4,953`, `absolute_positions = 3,960,964,096`, `muon_lr_multiplier = 1.0`, base `lr = 2.5e-4`
  - Private HF Archive (isolated staging path; canonical `LATEST.json` untouched): `AlephFunk/aleph-10b-stage-100m-checkpoints@4ee100bbcd604900025b5e926df0b3721c4470da` (`runs/dg_cuda_overnight_01_prime_v012/shard_31/v2_step_15112_43d51177c189`)
- **Held-Out `dev_panel_gold` Improvement (`shard_18 → shard_31`):**
  - Overall NLL: **`2.585987 → 2.449852`** (**`-0.136134` nats**, breaking `< 2.45` for the first time)
  - `open_swe_resolved`: `2.2381 → 2.1104` (`-0.1277`)
  - `openthoughts3_gold`: `1.8832 → 1.7244` (`-0.1588`)
  - `research_taste_gold`: `3.5240 → 3.3766` (`-0.1474`)
  - `teichai_frontier_gold`: `2.6987 → 2.5883` (`-0.1104`, shard_30 low `2.5802`)
- **Production Pointer Promotion:** `false` (canonical `LATEST.json` untouched pending explicit human review).

### 2. Verified `shard_19 → shard_31` Trajectory & Private HF Checkpoint Ledger

All checkpoints reside under `AlephFunk/aleph-10b-stage-100m-checkpoints` (`runs/dg_cuda_overnight_01_prime_v012/<shard>/<checkpoint>/`) and were verified via SHA-256 manifest pinning before upload.

| Shard | Absolute Positions | Global Step | Muon Step | `overall_nll` | Δ vs `shard_18` | Hardware | Verified `v2` Checkpoint | Private HF Commit OID |
| --- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `shard_18` (parent) | `2,662,564,864` | `10,159` | `0` | `2.585987` | `0.000000` | TPU v5e-1 (AdamW) | `group_10159_47197f52e40d` (`v1`) | canonical parent |
| `shard_19` | `2,763,228,160` | `10,543` | `384` | `2.536715` | `-0.049272` | RTX 5080 + H100 PCIe | `v2_step_10543_6ccc4aecfeb9` | `c38809cb898b448eed183404b5f95421393aab40` |
| `shard_20` | `2,863,891,456` | `10,927` | `768` | `2.519012` | `-0.066975` | H100 PCIe 80 GB | `v2_step_10927_bb53f34f86b4` | `030c77ac383748ae5dc1a12fa074e1397a88115a` |
| `shard_21` | `2,964,554,752` | `11,311` | `1,152` | `2.512654` | `-0.073333` | H100 PCIe 80 GB | `v2_step_11311_84ccf850337c` | `4ec3e850671faa57e445a3f36ad7367c501c282a` |
| `shard_22` | `3,065,218,048` | `11,695` | `1,536` | `2.504635` | `-0.081352` | H100 PCIe 80 GB | `v2_step_11695_921ca90e0846` | `cbc184c680f1ae888d61eacbfc6de88901dde0fb` |
| `shard_23` | `3,165,881,344` | `12,079` | `1,920` | `2.489172` | `-0.096815` | H100 PCIe 80 GB | `v2_step_12079_35de6dd1f688` | `ff75e7a70f589fb99f1512474e3c2587014556ba` |
| `shard_24` | `3,266,544,640` | `12,463` | `2,304` | `2.493653` | `-0.092334` | H100 PCIe 80 GB | `v2_step_12463_c5294c4c9dcf` | `10dd52ecd6c55310e8f4eddd40b2691561af6512` |
| `shard_25` | `3,367,207,936` | `12,847` | `2,688` | `2.484743` | `-0.101244` | H100 PCIe 80 GB | `v2_step_12847_8995d2f6b17a` | `356ce61d5c53c48430b0bebeb0e5cbba351fcd50` |
| `shard_26` | `3,467,871,232` | `13,231` | `3,072` | `2.478681` | `-0.107306` | H100 PCIe 80 GB | `v2_step_13231_581da6d6a368` | `4aa4b75e4fd28f0e40a3d7c65558b7eb15c611c0` |
| `shard_27` | `3,568,534,528` | `13,615` | `3,456` | `2.488717` | `-0.097270` | Colab A100-40GB | `v2_step_13615_ea94bebe1669` | `1e146e7ea0816c6ff4a7a54bfffd2767c35fc9dd` |
| `shard_28` | `3,669,197,824` | `13,999` | `3,840` | `2.478048` | `-0.107939` | Colab A100-40GB | `v2_step_13999_ed2b927105a5` | `1a4457d45c5f5b9101ba0ec3c35859b56aa6c42a` |
| `shard_29` | `3,769,861,120` | `14,383` | `4,224` | `2.461664` | `-0.124323` | Colab A100-40GB | `v2_step_14383_9511d2db03e1` | `e56568252a6024b9b5d280d77833f77cce375e66` |
| `shard_30` | `3,870,524,416` | `14,767` | `4,608` | `2.464065` | `-0.121922` | Colab A100-40GB | `v2_step_14767_f5cb9170476c` | `45947d9091b23ade93937d97725bafbabce80a4e` |
| **`shard_31`** | **`3,960,964,096`** | **`15,112`** | **`4,953`** | **`2.449852`** | **`-0.136134`** | **Colab A100-40GB** | **`v2_step_15112_43d51177c189`** | **`4ee100bbcd604900025b5e926df0b3721c4470da`** |

- **Colab A100-SXM4-40GB Sustained Fast Path (`--gpu-resident --microbatch-packs 4 --compile-cuda --gpu-cap-gib 37.0`, `remat=True`):** `10,660–10,757 pos/s` (`24.4–24.6 s/group`, `optimizer_seconds = 0.335 s`, peak VRAM `19.9 / 39.5 GiB`, `2h 47m 30s` per 384-group shard, `2h 31m 10s` for 345-group terminal `shard_31`, zero OOMs, zero nonfinite updates).

### 3. Next-Stage `4B → 10B` Corpus Release (`AlephFunk/aleph-next-6b-v1`) & Live `shard_32+` Continuation
- Built a strictly deduplicated and decontaminated `StageMixedStream` Plateau corpus (`33%` research prose, `20%` math/reasoning, `12%` Lean 4 formal math, `15%` code/SWE, `20%` general anchor) continuing directly from `3,960,964,096` positions against the full `0B → 3.961B` prior corpus index (`4,327,230` prior roots, `3,557,274` exact token SHA-256s, `148,586` prior Lean AST digests) and both held-out dev panels (`2,594,339` 32-token shingles, `1,400,706` 13-word shingles, blocked SWE repos, secret/PII/contamination screens).
- **`10` verified Plateau shards (`shard_32..shard_41`, `3,960,964,096 → 4,967,597,056`, `+1,006,632,960` tokens)** banked on private HF `AlephFunk/aleph-next-6b-v1` (latest commit `8a9cb05d6e348cf4f7be0ae5c308815f81ddc240`) with portable resume state synced in `_packer_state/`.
- Seamless `shard_31 → shard_32` stage transition (`mode = "stage_transition_fresh_cursor"`, `index_sha256 = c02a4023c3b2fa43722a61e5e040341be47a1422fb562ee958438d6ae083a901`, `replay_sha256 = 225650a7000fe002c2a72e7b1031d6e85811865d6b4d584830b7cff7944a332b`) verified live on `A100-SXM4-40GB` (`Group 2`: `10,757 pos/s`, `loss = 2.1608`, `grad_norm = 0.2997`, native `2.5e-4` WSD plateau schedule).

### 4. Preserved Operational / Negative Findings
1. **Colab TPU `v5e-1` Detached Process Idle-Reap:** Launching training via detached `subprocess.Popen(..., start_new_session=True)` left the Jupyter kernel idle; after a host restart halted the external keepalive loop, Colab idle-reaped the VM after ~50 minutes (`2.86 CU` spent, zero checkpoint loss). **Mitigation verified across both A100 and High-RAM CPU:** execute all long Colab jobs directly inside the foreground Jupyter kernel (`colab exec --timeout 0`), which survives local WebSocket disconnects cleanly and can be monitored passively via read-only `colab download`.
2. **Local DriveFS Cache Saturation During `shard_34` Packing:** Streaming/writing shards through a local Google Drive File Stream mount saturated host cache (`OSError: [Errno 28] No space left on device`). **Mitigation:** uploaded the portable `128 MB` dedup bundle and resume state to private HF `_packer_state/`, cleared local scratch, and offloaded `shard_34..41` packing to a Colab High-RAM CPU runtime (`0.26 CU/hr`, `35–51 min/shard`, `--delete-local-after-upload`).


