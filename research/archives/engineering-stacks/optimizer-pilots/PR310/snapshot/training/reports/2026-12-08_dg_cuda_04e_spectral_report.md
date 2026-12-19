# DG-CUDA-04E Report: Read-Only Floodgates, BPD, and VPD Signal Extraction on RTX 5080

- **Date:** 2026-12-08
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (`sm_120`, 16 GiB VRAM), 48 GiB physical RAM
- **Branch / PR:** `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Protocol:** `training/aleph_next/muon01/DG_CUDA_04E_SPECTRAL_PROTOCOL.md` (`94739094c7cb2ee1bcbc2f3a386a96be933f1a04`)
- **Implementation:** `training/aleph_next/muon01/phase_e_extraction.py` + `training/aleph_next/muon01/test_phase_e_extraction.py`
- **Resource Wrapper:** `vramorama` (`--vram 12.5G --owner dg-cuda-04-e --min-avail-commit-gib 32 --settle 120 --strict-fifo`)
- **Colab CUs Consumed:** `0`
- **Read-Only Constraints:** `steering_interventions = false`, `optimizer_updates = false`, `production_checkpoint_promoted = false`, no raw activations persisted, canonical checkpoints untouched.
- **Missing Controls Explicitly Recorded (Not Retrained):** `adamw_control` and `muon_mapped_m` from Phase D had no saved final scratch checkpoints and were not retrained per protocol.
- **Overall Verdict:** **`PASS`** (Phases E1, E2, and E3 all passed pre-registered invariance, calibration, and split-half null-control checks)

---

## 1. Phase E1 — Matched Checkpoint Observation & Numerical Invariance (`PASS`)

### Verified Checkpoints (Inference-Only Weight Loader, No Optimizer State Allocated)
- **Parent (`400M` native AdamW `v1`):** `step = 1528`, `absolute_positions = 400,000,000`, `manifest_sha256 = dd1ea607548f1b73e2666e8828323dc0b841408701eaa5825481848f1f7ee79e`, `128/128` shards verified.
- **Child (`401.05M` zero-momentum hybrid Muon `v2`):** `v2_step_1532_02e726729061` (`step = 1532/1532/4`, `absolute_positions = 401,048,576`, `manifest_sha256 = aece13b37b130cf7e79f92efdf23455b839c4edc7697f84fe0c078660f0561a6`, `128/128` shards verified).
- **Frozen Panel:** `dev_panel_gold` (`dev_index_sha256 = 727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`), **`32` ordered packs** (`8` packs/lane across 4 lanes = `65,536` nonpadding positions / `65,499` supervised query labels; `replay_sha256 = b6580fcecb34652fc42c3dd4f06362824c03baf71639a4868026715a1fe67f00`).
  - Split allocation: `16` discovery packs (`0..3`/lane), `8` validation packs (`4..5`/lane), **`8` reserved causal holdout packs (`6..7`/lane, untouched by Phase E3)** plus all remaining dev packs.

### Invariance, Schedule, & Resource Receipt

| Checkpoint | 32-Pack NLL | Max `|obs - uninst|` Loss Diff | 24 Visits Exact | Peak VRAM Reserved | Load / Uninst / Obs Time | Overhead Ratio |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| **Parent (`400M v1`)** | `2.952641` | **`0.00e+00`** | `PASS` (20 core + 4 VPD) | `3.561 GiB` | `37.7 s / 8.11 s / 29.84 s` | `3.68×` |
| **Child (`401.05M v2`)** | `2.943184` | **`0.00e+00`** | `PASS` (20 core + 4 VPD) | `3.561 GiB` | `32.9 s / 7.74 s / 30.28 s` | `3.91×` |

- Total wall time across E1 + E2 + E3: **`307.61 s`**, host peak RSS: **`7.55 GiB`** (inference-only loader avoided allocating 8–12 GiB of optimizer state).

---

## 2. Phase E2 — Projection Calibration & Spectral Geometry (`PASS`)

### Exact Full-Dimensional (`d = 2048`) vs Seeded Gaussian Projection Calibration
Calibrated on `4` packs (`1` per lane, `8,192` tokens) across `5` prespecified sites (`b0_v1`, `b5_v1`, `b5_v2`, `b11_v1`, `b13_v1`) and `3` fixed seeds (`20261208`, `20261209`, `20261210`). Exact `b5` paired cross-visit cosine = **`0.809679`**.

- **Exact `d = 2048` Calibration Reference:**
  - `b0_v1` (`input_shell`): `trace = 3,503.90`, `eff_rank = 116.81`, `top_sv = 15.361`
  - `b5_v1` (`core v1`): `trace = 16,279.48`, `eff_rank = 453.41`, `top_sv = 21.314`
  - `b5_v2` (`core v2`): `trace = 45,177.32`, `eff_rank = 471.22`, `top_sv = 39.706`
  - `b11_v1` (`answer`): `trace = 90,889.34`, `eff_rank = 325.93`, `top_sv = 77.005`
  - `b13_v1` (`output_shell`): `trace = 136,648.64`, `eff_rank = 173.32`, `top_sv = 125.131`

| Sketch Width `k` | Mean Trace Rel Err (Max) | Mean Paired Cos Abs Err (Max) | Projected / Exact Eff-Rank Ratio | Protocol Gate (`tr<=0.10`, `cos<=0.02`) |
| ---: | ---: | ---: | ---: | --- |
| `64` | `0.0172` (`0.0450`) | `0.00184` (`0.00273`) | `0.190` (compressed) | **PASS** |
| `128` | `0.0153` (`0.0580`) | `0.00318` (`0.00431`) | `0.306` (compressed) | **PASS** |
| `256` | `0.0114` (`0.0292`) | `0.00046` (`0.00105`) | `0.453` (compressed) | **PASS** |

- **Explicit Rank-Compression Caveat:** Seeded Gaussian sketches preserve covariance trace (`~1–2%` error) and paired cross-visit cosine (`<0.003` error), but systematically compress effective rank when true rank (`~170–470`) exceeds `k`. All 32-pack spectral ranks below are therefore explicitly labeled **`proj_rank (k=128)`**; normalized displacement `||h_2 - h_1|| / (||h_1|| + eps)` is computed in exact full `d = 2048` space.

### Matched Recurrent Core Geometry (`b01..b10`, 32 Packs, Parent `400M` -> Child `401.05M Muon-zero`)

| Core Block | Paired Cos (`P -> C`, Δ) | Mean-Dir Cos (`P -> C`) | Exact Norm. Disp. (`P -> C`, Δ) | `v2` `proj_rank (k=128)` | `v2` RMS (`P -> C`) |
| --- | --- | --- | --- | --- | --- |
| `b01` | `0.5437 -> 0.5476` (`+0.0039`) | `0.3086 -> 0.3128` | `1.7609 -> 1.7433` (`-0.0176`) | `101.80 -> 102.13` | `186.33 -> 185.70` |
| `b02` | `0.6298 -> 0.6345` (`+0.0046`) | `0.3286 -> 0.3272` | `1.4223 -> 1.4106` (`-0.0117`) | `101.47 -> 101.64` | `196.26 -> 196.13` |
| `b03` | `0.7255 -> 0.7291` (`+0.0035`) | `0.3096 -> 0.2748` | `1.2381 -> 1.2252` (`-0.0129`) | `101.48 -> 101.72` | `214.20 -> 214.68` |
| `b04` | `0.7722 -> 0.7743` (`+0.0021`) | `0.2891 -> 0.2468` | `1.1619 -> 1.1540` (`-0.0078`) | `100.94 -> 101.19` | `227.48 -> 228.14` |
| `b05` | `0.8068 -> 0.8063` (`-0.0005`) | `0.3081 -> 0.2435` | `1.1137 -> 1.1132` (`-0.0005`) | `100.00 -> 100.37` | `243.19 -> 244.04` |
| `b06` | `0.8334 -> 0.8312` (`-0.0022`) | `0.3937 -> 0.3238` | `1.0957 -> 1.1016` (`+0.0059`) | `98.39 -> 98.85` | `260.83 -> 261.74` |
| `b07` | `0.8504 -> 0.8468` (`-0.0036`) | `0.4336 -> 0.3628` | `1.0927 -> 1.1032` (`+0.0105`) | `96.72 -> 97.18` | `278.59 -> 279.55` |
| `b08` | `0.8693 -> 0.8652` (`-0.0041`) | `0.5108 -> 0.4571` | `1.0682 -> 1.0823` (`+0.0140`) | `94.22 -> 94.70` | `297.37 -> 298.40` |
| `b09` | `0.8850 -> 0.8807` (`-0.0043`) | `0.6028 -> 0.5636` | `1.0449 -> 1.0620` (`+0.0171`) | `91.65 -> 92.23` | `314.22 -> 315.10` |
| `b10` | `0.8998 -> 0.8954` (`-0.0044`) | `0.7152 -> 0.6874` | `1.0032 -> 1.0220` (`+0.0188`) | `89.48 -> 90.07` | `330.41 -> 331.26` |

- **Fixed-Depth VPD Sites (`b00`, `b11`, `b12`, `b13`):**
  - `b00` (`input_shell`): `rms 66.51 -> 67.07`, `proj_rank 59.57 -> 59.37`, `tr 4,083.9 -> 4,147.3`
  - `b11` (`answer`): `rms 357.18 -> 358.65`, `proj_rank 83.12 -> 83.57`, `tr 122,554.7 -> 123,724.8`
  - `b12` (`answer`): `rms 395.44 -> 398.21`, `proj_rank 73.66 -> 73.73`, `tr 147,158.9 -> 149,343.5`
  - `b13` (`output_shell`): `rms 466.84 -> 472.33`, `proj_rank 52.55 -> 51.89`, `tr 199,188.2 -> 204,098.2`
- **Per-Lane NLL (`32`-pack panel):** `open_swe` `1.7010 -> 1.6926` (`-0.0084`), `openthoughts3` `2.7171 -> 2.7038` (`-0.0133`), `research_taste` `3.8605 -> 3.8541` (`-0.0064`), `teichai_frontier` `3.5322 -> 3.5225` (`-0.0096`).
- **Geometric Observation:** After 4 Muon-zero updates (`1.05M` positions), all 10 core blocks increased projected effective rank, while recurrent displacement tightened in early core (`b01..b04`: `-0.008` to `-0.018`) and expanded in late core (`b06..b10`: `+0.006` to `+0.019`). State geometry is diagnostic only and does not imply causal intervention efficacy.

---

## 3. Phase E3 — Read-Only Candidate Steering Directions (`d = 2048`, Full Sufficient Statistics)

Candidate directions were derived strictly from **full-width `d = 2048` sufficient statistics** (top-quartile vs bottom-quartile paired token NLL improvement `parent_nll - child_nll` on `16` discovery packs) and evaluated for directional alignment on the disjoint `8` validation packs, with `8` causal holdout packs untouched. Candidate basis (`14 × 2048` FP32 unit vectors, `sha256 = 0d22510972df40ec...`) is saved outside Git in local scratch.

| Site (`d = 2048`) | Family | Split-Half Cosine | Shuffled-Label Null Cos | Random Null `p95` `|cos|` | Above `p95` | Discovery Diff L2 |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `bpd_core_b1_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5158` | `+0.0072` | `0.0387` | **PASS** | `3.701` |
| `bpd_core_b2_delta` (`h_2-h_1`) | `recurrent_bpd` | **`+0.5372`** | `+0.0036` | `0.0423` | **PASS** | `3.685` |
| `bpd_core_b3_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5218` | `-0.0204` | `0.0335` | **PASS** | `3.630` |
| `bpd_core_b4_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5243` | `-0.0118` | `0.0429` | **PASS** | `3.703` |
| `bpd_core_b5_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5191` | `-0.0112` | `0.0418` | **PASS** | `3.782` |
| `bpd_core_b6_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5142` | `+0.0009` | `0.0538` | **PASS** | `3.991` |
| `bpd_core_b7_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5078` | `+0.0101` | `0.0416` | **PASS** | `4.219` |
| `bpd_core_b8_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5087` | `+0.0119` | `0.0503` | **PASS** | `4.452` |
| `bpd_core_b9_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5086` | `+0.0022` | `0.0445` | **PASS** | `4.635` |
| `bpd_core_b10_delta` (`h_2-h_1`) | `recurrent_bpd` | `+0.5055` | `+0.0016` | `0.0399` | **PASS** | `4.747` |
| `vpd_input_shell_b0` (`h`) | `fixed_depth_vpd` | `+0.6846` | `-0.1220` | `0.0462` | **PASS** | `1.813` |
| `vpd_answer_b11` (`h`) | `fixed_depth_vpd` | `+0.5522` | `+0.0136` | `0.0415` | **PASS** | `9.293` |
| `vpd_answer_b12` (`h`) | `fixed_depth_vpd` | `+0.6202` | `+0.0105` | `0.0460` | **PASS** | `10.988` |
| `vpd_output_shell_b13` (`h`) | `fixed_depth_vpd` | **`+0.7197`** | `+0.0027` | `0.0413` | **PASS** | `14.512` |

- All `14/14` sites exhibit strong cross-split alignment (`+0.506` to `+0.720`) well above both shuffled-label and random-subspace nulls, establishing concrete, full-dimensional BPD and VPD candidate directions for future preregistered causal intervention tests on the reserved holdout roots. No steering interventions or causal claims are made in Phase E.
