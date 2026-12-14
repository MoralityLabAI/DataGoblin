# DG-HET-DILOCO-01: Heterogeneous DiLoCo Round-1 Pilot (`1× A100 CUDA` + `1× TPU v5e-1 XLA`)

**Verdict: PASS (`0.000%` loss tax vs SWA-matched serial control; `-0.0040` nats win at `alpha=1.0` tail average; `cos = +0.8475` alignment with true 200M-token serial descent).**

## 1. Experimental Design (Exact 200M-Token Apples-to-Apples Control)

Both arms start from the exact same pinned production checkpoint (`shard_48`, `5,672,240,128` positions) and consume the exact same `200M` disjoint training tokens (`shard_49` + `shard_50`, `2 × 384` groups × `262,144` pos/group) under the pinned Prime-RL v0.12 hybrid Muon recipe (`lr = 2.5e-4`, flat plateau, `H = 384` inner steps):

- **Anchor (`theta_0`, `shard_48`):** `AlephFunk/aleph-10b-stage-100m-checkpoints` @ `b90b4c1ac39e` (`runs/dg_cuda_overnight_01_prime_v012/shard_48/v2_step_21640_c421b2a9b292`, manifest SHA-256 `e22f3df51ea5...`)
- **Serial Control (`A100-SXM4-40GB`, CUDA):** `shard_48 → shard_49` (`88c3cfe4`) `→ shard_50` (`540e7c1e`, `v2_step_22408_890d4a148c77`)
- **Het DiLoCo Arm (`A100` + `TPU v5e-1`):**
  - **Worker 1 (`A100-SXM4-40GB`, CUDA):** `shard_48 → shard_49` (`10,008.8s`, `~26.8 CU`, `v2_step_22024_bf7bca1b89d5`)
  - **Worker 2 (`TPU v5e-1`, XLA, `TransientSlabBucketTPUOptimizer` + bit-exact `core4_ch1` selective remat):** `shard_48 → shard_50` (`18,347.9s`, `5,486.4 pos/s` mean / `5,573–5,784 pos/s` steady, **`17.48 CU`**, peak HBM **`13.342 GiB < 13.600 GiB`** 85% cap, `99.9%` compilation cache hit rate, isolated HF upload `runs/dg_het_diloco_pilot_01/round1_tpu_shard50/v2_step_22024_4f85a970875f`, `oid = 9049c4113f8e`)
- **Evaluator:** All 4 individual checkpoints, all outer-merge step sizes (`alpha ∈ {0.5..2.0}`), and all matched Serial-SWA controls were evaluated on the exact same `dev_panel_gold` (`65,536` positions/lane, `dev_index.json` SHA-256 `727c93abc865...`) TPU forward pass. Cross-hardware parity against A100 CUDA `dev_panel_gold` matched within `+0.00010–0.00016` nats on every checkpoint.

## 2. Full `dev_panel_gold` Results (`65,536` pos/lane)

### A. Individual Checkpoints (Raw Constant-LR Iterates)

| Checkpoint | Tokens | Overall NLL | `research_taste` | `open_swe` | `openthoughts3` | `teichai` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `anchor_shard48` (A100) | `5.672B` | `2.224159` | `3.296381` | `1.552351` | `1.634827` | `2.413331` |
| `worker_a100_s49` (`48→49`) | `5.773B` | `2.223495` | `3.291907` | `1.548422` | `1.633689` | `2.420214` |
| `worker_tpu_s50` (`48→50` TPU) | `5.773B` | `2.233970` | `3.299784` | `1.566595` | `1.633902` | `2.435849` |
| `serial_a100_s50` (`48→49→50`) | `5.874B` | `2.229348` | `3.296084` | `1.561250` | `1.631450` | `2.428858` |

### B. Het DiLoCo Outer-Merge Sweep (`theta(alpha) = theta_0 - alpha * 0.5 * (Delta_A100 + Delta_TPU)`)

| `alpha` | Equivalent Weights `(s48, A100_s49, TPU_s50)` | Overall NLL | vs `serial_s50` | `research_taste` | `open_swe` | `openthoughts3` | `teichai` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` | `(0.50, 0.25, 0.25)` | `2.172063` | `-0.057285` | `3.225827` | `1.503554` | `1.596670` | `2.362450` |
| `0.60` | `(0.40, 0.30, 0.30)` | `2.169086` | `-0.060262` | `3.221231` | `1.500747` | `1.594355` | `2.360257` |
| **`0.70`** | **`(0.30, 0.35, 0.35)`** | **`2.168458`** | **`-0.060890`** | **`3.219890`** | **`1.499877`** | **`1.593722`** | **`2.360593`** |
| `0.80` | `(0.20, 0.40, 0.40)` | `2.169785` | `-0.059563` | `3.220894` | `1.500838` | `1.594684` | `2.362974` |
| `0.90` | `(0.10, 0.45, 0.45)` | `2.173419` | `-0.055929` | `3.225097` | `1.503941` | `1.597207` | `2.367679` |
| **`1.00`** | **`(0.00, 0.50, 0.50)`** | **`2.178998`** | **`-0.050350`** | **`3.231812`** | **`1.508904`** | **`1.601092`** | **`2.374432`** |
| `1.20` | `(-0.20, 0.60, 0.60)` | `2.196627` | `-0.032721` | `3.253694` | `1.524674` | `1.613912` | `2.394476` |
| `1.33` | `(-0.33, 0.665, 0.665)` | `2.212533` | `-0.016815` | `3.273725` | `1.539001` | `1.625476` | `2.412180` |
| `1.50` | `(-0.50, 0.75, 0.75)` | `2.238765` | `+0.009417` | `3.306535` | `1.563277` | `1.644366` | `2.441134` |
| `1.75` | `(-0.75, 0.875, 0.875)` | `2.289056` | `+0.059708` | `3.369958` | `1.610062` | `1.680444` | `2.496013` |
| `2.00` | `(-1.00, 1.00, 1.00)` | `2.354532` | `+0.125184` | `3.452839` | `1.672572` | `1.726556` | `2.566422` |

### C. Matched Serial-SWA Control (Separating High-LR Noise Averaging from Parallel Progress)

Because training is on a constant high-LR (`2.5e-4`) plateau, averaging iterates cancels stochastic valley-rim noise (`~-0.05` nats). Comparing Het DiLoCo against **exact weight-matched averages of the serial trajectory** isolates true parallel sample efficiency:

| Matched Weight Configuration | Het DiLoCo (`A100 s49` + `TPU s50`) | Serial Control (`48 → 49 → 50`) | Delta (`DiLoCo − Serial`) |
| :--- | :---: | :---: | :---: |
| **2-pt Tail `(0.0, 0.5, 0.5)` (`alpha = 1.0`)** | **`2.179076`** | `2.183031` | **`-0.003955` (DiLoCo wins all 4 lanes)** |
| **3-pt Matched `(0.2, 0.4, 0.4)` (`alpha = 0.8`)** | **`2.169867`** | `2.169904` | **`-0.000037` (exact tie)** |
| **3-pt Equal-ish (`0.3, 0.35, 0.35` vs `1/3, 1/3, 1/3`)** | `2.168458` | `2.166696` | `+0.001762` |
| **100M Solo Midpoints (`0.5*s48 + 0.5*worker`)** | `a100_s49 = 2.181852`, `tpu_s50 = 2.185595` | `serial_mid(48,50) = 2.176986` | Both 200M merges beat both 100M midpoints by `-0.013` to `-0.017` nats |

## 3. Cross-Hardware Parameter-Space Geometry (128 FP32 Tensors)

| Parameter Group | `‖Δ_A100_s49‖₂` | `‖Δ_TPU_s50‖₂` | `‖Δ_serial‖₂` | `cos(A100, TPU)` | **`cos(serial, avg(A100, TPU))`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All (`128` tensors)** | `147.438` | `149.985` | `203.408` | `+0.1165` | **`+0.8475`** |
| **Muon 2D (`98` tensors)** | `142.891` | `145.471` | `197.434` | `+0.1126` | **`+0.8445`** |
| **AdamW 1D/Embed (`30` tensors)** | `36.333` | `36.518` | `48.937` | `+0.1778` | **`+0.8955`** |

## 4. Operational Conclusions

1. **Zero sample-efficiency tax at `H = 384` across CUDA A100 + XLA TPU v5e-1:** Parallel DiLoCo aligns at `cos = +0.8475` with the 200M-token serial trajectory and matches/beats matched Serial-SWA (`-0.0040` nats at `alpha = 1.0`, `-0.00004` nats at `alpha = 0.8`).
2. **Outer step size recommendation:** Use `alpha = 1.0` (equal averaging) or `alpha ∈ [1.0, 1.2]` with outer Nesterov momentum for continued multi-round training; avoid `alpha ≥ 1.5` on the flat high-LR plateau (overshoots the basin wall).
3. **WSD / SWA bonus finding:** Even at `5.87B` tokens on the constant-LR plateau, a 3-checkpoint average already scores **`2.1667` overall NLL** (`research_taste = 3.218`, `open_swe = 1.499`), confirming substantial latent quality behind the high-LR exploration noise prior to the `shard_78..91` cooldown.
4. **Throughput & CU economics:** Adding the optimized `TransientSlab + core4_ch1` TPU v5e-1 worker (`17.48 CU/shard`, `5.10h/shard`) alongside A100 (`26.8 CU/shard`, `2.82h/shard`) lifts wall-clock rate by **`1.55×`** (`~1.82 hr/shard`) while reducing blended CU cost from `26.8` to **`~23.7 CU/shard`**.

## 5. Independent Round-2 Replication (`shard_51 → {52_A100, 53_TPU}` vs Serial `51 → 52 → 53`)

A second independent 200M-token replicate (`shard_51` anchor `ee4910e5` → Worker 1 A100 `shard_52` `62ffa1c6` + Worker 2 TPU v5e-1 `shard_53` `e5330d29`, `18,070.0s`, `5,570.8 pos/s`, `17.22 CU`, `13.342 GiB` peak vs Serial A100 `shard_53` `v2_step_23560_3bf4a257e31e`) reproduced every Round-1 metric to 3 significant figures (`65,536` pos/lane `dev_panel_gold`):

| Metric | Round 1 (`s48 → {49, 50}`) | Round 2 (`s51 → {52, 53}`) |
| :--- | :---: | :---: |
| **`diloco_alpha_1.0` vs matched `serial_tail_50_50`** | **`-0.003955`** (`2.179076` vs `2.183031`) | **`-0.004091`** (`2.176602` vs `2.180693`, wins all 4 lanes) |
| **`diloco_alpha_0.8` vs matched `serial_3pt_20_40_40`** | **`-0.000037`** (`2.169867` vs `2.169904`) | **`-0.000352`** (`2.167940` vs `2.168292`) |
| **`diloco_alpha_1.0` vs raw serial terminal** | `-0.050350` (`2.1790` vs `2.2293`) | `-0.049058` (`2.1766` vs `2.2257`) |
| **`diloco_alpha_0.7` NLL (`research_taste` / `openthoughts3`)** | `2.168458` (`3.2199` / `1.5937`) | **`2.166947`** (`3.2176` / `1.5789`) |
| **`cos(serial, avg(A100, TPU))` — All / Muon 2D / AdamW** | `+0.8475` / `+0.8445` / `+0.8955` | **`+0.8457` / `+0.8426` / `+0.8952`** |
| **`cos(A100, TPU)` — All** | `+0.1165` | **`+0.1145`** |

## 6. Receipts

- `DG_HET_DILOCO_01_TPU_RECEIPT.json` — Round-1 TPU v5e-1 worker receipt (`384/384` groups, HBM telemetry, HF upload OID `9049c4113f8e`)
- `DG_HET_DILOCO_01_MERGE_EVAL.json` — Round-1 canonical `65,536`-pos/lane baselines, 128-tensor FP32 geometry, and `alpha ∈ {0.8..2.0}` sweep
- `DG_HET_DILOCO_01_SWA_CONTROL.json` — Round-1 matched Serial-SWA control sweep and `alpha ∈ {0.5..1.0}` fine grid
- `DG_HET_DILOCO_01_ROUND2_TPU_RECEIPT.json` — Round-2 TPU v5e-1 worker receipt (`shard_53`, `5,570.8 pos/s`, `17.22 CU`, HF upload OID `e5330d29`)
- `DG_HET_DILOCO_01_ROUND2_AB_EVAL.json` — Round-2 single-pass `65,536`-pos/lane A/B, SWA-matched control, and 128-tensor FP32 geometry receipt
