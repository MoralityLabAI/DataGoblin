# AdamW-Non-Invariant BPD & BabyLM/dev-gb Results (`BG-NESTED-PREREG-01`)

**Status:** Single-seed **screen** (`23/24` primary-seed cells completed, exit 0 on `task-806`, `0 MiB` spill after per-item `.backward()` + `grad_ckpt=True` fix; `direct/traj_bpd` missing because `bg_direct_100m_hf/llama24/model.safetensors` was offloaded to Drive mid-run). `3–5` fresh init seeds are required before Bet's architecture decision.

## 1. Raw 100M BabyLM / `dev-gb` / Procedural / Shifted-Depth Baseline

| Metric | Direct Raw 100M | A2 Raw 100M | `A2 − Dir` | Predeclared Margin |
|---|---:|---:|---:|---|
| **`BLiMP` (600 pairs, 15 subsets)** | **`60.17%`** | `59.67%` | `−0.50 pp` | `2.0 pp` → `PRACTICAL_TIE` |
| **`EWoK`** | *HF-gated* | *HF-gated* | — | Respected gate (no proxy) |
| **`dev-gb` (256 triples, 2-action)** | `triple=0.000` (`always_a`) | `triple=0.000` (`always_a`) | `0.00 pp` | Zero reversal pre-SFT |
| **`procedural_state` (256 items)** | `fc=0.480`, `em=0.000` | `fc=0.477`, `em=0.000` | `−0.35 pp` | `4.0 pp` → `PRACTICAL_TIE` |
| **`dev_panel` `k=1 / k=2 / k=3` (n/B)** | `1.3393 / 1.3000 / 1.3156` | **`1.3243 / 1.2978 / 1.3085`** | `−0.015 / −0.002 / −0.007` | `0.03` → `PRACTICAL_TIE` |
| **`code_tests` `k=1 → k=2 → k=3` (n/B)** | `0.7521 → 0.7521 → 0.8134` (`+0.0612`) | `0.7709 → 0.7240 → 0.7520` (`+0.0280`) | **`−0.0614` @ `k=3`** | **A2 uses 2nd pass & resists `k=3` drift 2.2× better** |

## 2. AdamW-Non-Invariant BPD (`direct`, `a2`, `a2_vsi` × 8 Matched Cells, `seed=20261223`, `3` epochs)

All `23/23` cells achieved **`json_schema_validity = 1.000` (`448/448`)** and broke off the `0%` floor (`em = 0.359–0.397`), unlocking verifiable RL on competent families (`dedup`, `state_tracking`, `dep_graph`, `strict_json_selection`). Exact matching: `n_lora_params = 15,568,896` across all cells (`rank_core_sum = 240`), `lr_mult_core_mean = 1.000000`, `pearson_lr_bpd_vs_shuf = −0.0595`.

### Architecture Means (7 common cells excl. `traj_bpd`)

| Arch | `em` | `fc_acc` | `dec_nll` | `margin` | `dev_panel` (n/B) | `BLiMP` | `proc_fc` | `dev-gb` triple | `fg_cos` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct` | `0.3648` | `0.5121` | `1.2101` | `+0.5276` | `1.3476` | **`0.6055`** | `0.4609` | `0.0000` | `0.798` |
| `a2` | `0.3846` | `0.5131` | **`1.0879`** | **`+0.5572`** | **`1.3367`** | `0.5917` | **`0.4911`** | `0.0000` | **`0.908`** |
| `a2_vsi` | **`0.3874`** | **`0.5214`** | `1.0977` | `+0.5540` | `1.3380` | `0.5914` | `0.4877` | `0.0000` | **`0.908`** |

**Per-family `em`:** `dedup_provenance_curation = 100%`, `state_tracking_counterfactual = 52.3%`, `dependency_graph_reasoning = 40.9–42.0%` across all 3 architectures. **Virtually all of A2 / A2-VSI's lead came from `strict_json_selection` (`20.1% / 20.5%` vs `7.1%` — nearly `3×` Direct)**, plus `evidence_staleness_custody` (`2.7% / 3.6%` vs `1.6%`) and `allocation_feasibility` (`0.9% / 1.1%` vs `0.0%`).

### Full 23-Cell Table

| Arch | Cell | `em` | `fc` | `dec` | `margin` | `ret_cd` | `dp_nB` | `BLiMP` | `proc_fc` | `fg_cos` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct` | `uniform_base` | `0.368` | `0.522` | `1.207` | `+0.541` | `1.4709` | `1.3489` | `0.6050` | `0.4609` | `0.8045` |
| `direct` | `bpd_lr` | `0.364` | `0.511` | `1.210` | `+0.502` | `1.4734` | `1.3605` | `0.6067` | `0.4648` | `0.8261` |
| `direct` | `shuffled_lr` | `0.366` | `0.513` | `1.212` | `+0.544` | `1.4746` | `1.3506` | `0.6017` | `0.4609` | `0.7981` |
| `direct` | `bpd_rank` | `0.359` | `0.511` | `1.210` | `+0.509` | `1.4723` | `1.3495` | `0.6050` | `0.4648` | `0.8129` |
| `direct` | `shuffled_rank` | `0.366` | `0.511` | `1.204` | `+0.543` | `1.4704` | `1.3468` | `0.6050` | `0.4531` | `0.8059` |
| `direct` | `traj_all` | `0.364` | `0.500` | `1.212` | `+0.533` | `1.4565` | `1.3381` | `0.6050` | `0.4648` | `0.7722` |
| `direct` | `traj_wrong` | `0.366` | `0.516` | `1.217` | `+0.521` | `1.4582` | `1.3386` | `0.6100` | `0.4570` | `0.7724` |
| `a2` | `uniform_base` | `0.384` | `0.511` | `1.096` | `+0.556` | `1.4723` | `1.3367` | `0.5850` | `0.4883` | `0.9037` |
| `a2` | `bpd_lr` | **`0.388`** | **`0.525`** | **`1.064`** | `+0.526` | `1.4739` | `1.3447` | **`0.6000`** | **`0.5000`** | `0.9111` |
| `a2` | `shuffled_lr` | `0.386` | `0.516` | `1.076` | `+0.547` | `1.4823` | `1.3484` | `0.5917` | `0.4922` | `0.9003` |
| `a2` | `bpd_rank` | **`0.388`** | `0.518` | `1.092` | `+0.551` | `1.4735` | `1.3385` | `0.5900` | `0.4844` | `0.9020` |
| `a2` | `shuffled_rank` | `0.379` | `0.504` | `1.098` | `+0.583` | `1.4744` | `1.3386` | `0.5933` | `0.4844` | `0.9035` |
| `a2` | `traj_all` | `0.382` | `0.504` | `1.096` | `+0.568` | **`1.4505`** | **`1.3247`** | `0.5900` | `0.4922` | `0.9138` |
| `a2` | `traj_wrong` | `0.384` | `0.513` | `1.093` | `+0.569` | `1.4516` | `1.3254` | `0.5917` | `0.4961` | `0.9155` |
| `a2` | `traj_bpd` | `0.375` | `0.509` | `1.102` | `+0.569` | `1.4612` | `1.3303` | `0.5950` | `0.4805` | `0.9059` |
| `a2_vsi` | `uniform_base` | `0.391` | `0.529` | `1.105` | `+0.555` | `1.4759` | `1.3423` | `0.5950` | `0.4844` | `0.9001` |
| `a2_vsi` | `bpd_lr` | `0.395` | `0.531` | **`1.080`** | `+0.560` | `1.4740` | `1.3444` | `0.5933` | `0.4961` | `0.9115` |
| `a2_vsi` | `shuffled_lr` | **`0.397`** | **`0.533`** | `1.094` | `+0.532` | `1.4773` | `1.3445` | `0.5917` | `0.4922` | `0.9028` |
| `a2_vsi` | `bpd_rank` | `0.382` | `0.531` | `1.109` | `+0.548` | `1.4751` | `1.3415` | `0.5867` | `0.4844` | `0.9036` |
| `a2_vsi` | `shuffled_rank` | `0.377` | `0.500` | `1.100` | `+0.571` | `1.4756` | `1.3405` | `0.5883` | `0.4883` | `0.9013` |
| `a2_vsi` | `traj_all` | `0.388` | `0.520` | `1.096` | `+0.557` | **`1.4519`** | `1.3264` | `0.5933` | `0.4844` | `0.9128` |
| `a2_vsi` | `traj_wrong` | `0.382` | `0.504` | `1.100` | `+0.556` | `1.4526` | **`1.3263`** | `0.5917` | `0.4844` | `0.9153` |
| `a2_vsi` | `traj_bpd` | `0.384` | `0.520` | `1.113` | `+0.561` | `1.4632` | `1.3335` | `0.5967` | `0.4844` | `0.9062` |

## 3. Mechanism Contrasts vs. Predeclared EvalMath Margins

1. **`bpd_lr` / `bpd_rank` vs. matched controls:**
   - **Direct:** both hurt/tied controls (`bpd_lr − shuf`: `−0.0022 em / −0.0419 mg / +0.0100 dp`; `bpd_rank − shuf`: `−0.0067 em / −0.0342 mg`).
   - **A2:** both beat uniform & shuffled controls (`bpd_lr − shuf`: `+0.0022 em / +0.0089 fc / −0.0117 dec / +0.0083 BLiMP`; `bpd_rank − shuf`: `+0.0089 em / +0.0134 fc / −0.0068 dec`).
   - **A2-VSI:** `bpd_rank − shuf` gave **`+3.12 pp` on `fc_acc`** (`0.531 vs 0.500`), while `bpd_lr − shuf` flipped sign (`−0.0022 em / −0.0022 fc`, `+0.0286 mg / −0.0138 dec`).
   - **Status:** Directional `A2 × BPD` advantage over `Direct × BPD`, **but all deltas fall inside the predeclared `4.0–5.0 pp` single-seed margins** → **`PRACTICAL_TIE` / requires `3–5` fresh init seeds before promoting any BPD allocation rule.**
2. **Trajectory protection (`traj_all` vs `traj_bpd`, replicates `BPD #357`):**
   - `traj_all` cut pretraining forgetting on **every architecture** (`dev_panel`: `Direct −0.0108`, `A2 −0.0121`, `A2-VSI −0.0159 nats/B`; `ret_cd`: `−0.014` to `−0.024 nats/B`) with negligible `em` cost (`−0.002` to `−0.004`).
   - `traj_bpd` (4-block subset) **lost to `traj_all` on retention** (`+0.0056` A2, `+0.0071` A2-VSI) → **simplify to generic all-visit trajectory protection.**
3. **Plain-text counterfactual reversal (`dev-gb`):** **`0.000`** across all `23/23` cells — JSON-format SFT did not transfer to plain-text 2-action evidence reversal (`always_a` bias intact).

## 4. Operational Lesson (VRAM Bug Fixed)
The initial `task-777` run pinned `8` full 24-visit forward graphs (`grad_ckpt=False` + batch sum before `.backward()`), spilling `6.15 GiB` into system RAM while co-resident with `nc01-nanbeige-full`. Switching to per-item `.backward()` + `grad_ckpt=True` eliminated all spill (`0 MiB` spilled; `3,629 MiB` resident while co-resident; `min=3.28 GB` allocated).
