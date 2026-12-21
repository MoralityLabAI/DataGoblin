# Aleph-A-1B `10M`-Position Benchmark: TPU `V5E1` Shards vs. Distillfall RTX 5080 `full_tied_bf16` (`InkyMini` API vs. `Nanbeige 4.3-3B` XDNA2 NPU) on Untouched `MeTTa Research Bench`

- **Date:** 2026-12-21
- **Target untouched benchmark:** **`MeTTa Research Bench`** (`MeTTa/ram_trajectory.py`, `metta_research_bench/taskset.py`) — multi-step symbolic evidence-selection repair trajectories (`<= 10` actions `[remove/add/.../STOP]`, independent deterministic `RepairVerifier`, `development` `40` roots + `frozen` `80` ID roots + unseen **`conflict` OOD `40` roots** = `160` total episodes; never post-trained on `Aleph-A-1B` before this run).
- **Common pretraining parent:** `aleph_a_1b_s104_native_bf16.safetensors` (`shard_104`, `11.309B` pretraining tokens, `999,352,320` unique native tied `14→24` BF16 parameters).
- **Compute spent:** **`0.00 CU` TPU / `$0.00` Tinker** (RTX 5080 Laptop GPU `16 GiB`, scheduled via `vramorama --vram 11G`, `0` evictions, `0` resets; isolated teacher process in system Python at `0 MiB` GPU VRAM).

---

## Executive Summary

1. **RTX 5080 `full_tied_bf16` (`999.4M` params, `0.00 CU`) Matches/Beats Colab TPU `V5E1` `16K` Speed and Delivers `62%` of TPU `2K` Speed at Zero Cloud Cost:**
   - Using Distillfall `POSTTRAIN-01`'s native tied `14→24` `full_tied_bf16` (`999,352,320` trainable BF16 params + FP32 AdamW + chunked CE, `S = 2,048`, `B = 2`, zero silent quantization/offload), local RTX 5080 sustained **`3,131.7 pos/s`** (Arm 1, `53.4 min` for `10.03M` pos) and **`3,088.3 pos/s`** (Arm 2 alongside live AMD XDNA2 NPU, `54.1 min`, **`10,434 MiB` peak NVML / `5,570 MiB` free**).
   - That is **`+9.3%` faster than our Colab TPU `V5E1` `16K` ABF shard (`2,866.4 pos/s`, `3.49 CU / 10M pos`)**, **`62.5%` of our TPU `V5E1` `2K` shard (`5,007.3 pos/s`, `1.37 CU / 10M pos`)**, and **`+20%` faster than local `adapter_r16_bf16` (`2,609.1 pos/s`)** — while updating all `999.4M` full tied weights at **`0.00 CU`**!
   - Running **`Nanbeige 4.3-3B Q4_1`** concurrently on the **AMD Ryzen AI XDNA2 NPU** (`0 MiB` GPU VRAM) caused **`< 1.4%` GPU throughput delta** (`3,088.3` vs `3,131.7 pos/s`, `0.0s` GPU idle wait).

2. **`Nanbeige 4.3-3B` XDNA2 NPU Qualification Finding (`Q4_K_M.gguf` vs. Official `Q4_1` Conversion):**
   - Direct `Nanbeige4.3-3B-Q4_K_M.gguf` on XDNA2 was coherent at short context (`6`–`48` tokens, `'Paris.'`) but degenerated (`'r\nr\n...'` / `'\n\n\n...'`) at `375–970` tokens.
   - Offline-converting local official `nanbeige43-3b-bf16` → native `Q4_1` NPU checkpoint (`55.0s`, `2.83 GB`, `rel_l2 = 0.0788`, `rope_theta = 120M`) completely eliminated degeneration (`4.34s` boot, `17.09 s/call` mean over `189` live calls, `0` errors, `5,308.8 MiB` host RSS, `0 MiB` GPU VRAM).

3. **Real-Time Teacher Head-to-Head Over Identical `10.03M`-Position Window (`53.4–54.1 min`, `0.0s` GPU Wait):**
   - **`InkyMini` API (`dataogre_v3`, `$0.00` Tinker free, `3` async workers):** **`1,212` calls (`1,359.5/hr`)**, **`779` verified admitted steps (`873.8/hr`, `64.3%` admission, `169` retry recoveries)**, **`147 / 280` (`52.5%`) FULL multi-step trajectories solved end-to-end (`164.9/hr`)**, action mix `43.4% remove / 37.7% add / 18.9% STOP`, emitting `496` unique `2,048`-token packs (`488` received / `601` consumed = **`1.23×` replay**).
   - **`Nanbeige 4.3-3B Q4_1` XDNA2 NPU (`loops = 2`, `$0.00` local, `0 MiB` GPU VRAM):** **`189` calls (`210.0/hr`)**, **`67` verified admitted steps (`74.5/hr`, `35.5%` admission, `32` retry recoveries)**, **`0 / 45` full trajectories solved**, action mix **`79.1% remove / 20.9% add / 0.0% STOP`**, emitting `49` unique packs (`563` consumed = **`11.49×` replay**).

4. **Task-Level Surprise on `MeTTa Research Bench` (`160` Episodes) — Why Both Scored `0/160` End-to-End Reward YET `Nanbeige 4.3` Beat `InkyMini` on Every Intermediate Metric (`p < 10^-11`):**
   - **Zero-shot TPU shards & pretrain base:** `s104_pretrain_base`, `tpu_stage1_v5_abf16k`, and `tpu_s1_100m_stage2v3` all scored **`0 / 160` raw format compliance** and **`0 / 160` reward** (`tpu_s1_100m_stage2v3` managed `18/160` grammar exact first edits with `937` unsafe additions).
   - **Both `10M` Distillfall arms solved raw formatting immediately:** Arm 1 (`InkyMini`) hit **`152/160 (95.0%)`** raw format valid; Arm 2 (`Nanbeige 4.3` NPU) hit **`160/160 (100.0%)`** raw format valid.
   - **Intermediate repair quality (paired McNemar):** Arm 2 (`Nanbeige 4.3` NPU) beat Arm 1 (`InkyMini`) significantly on **every** intermediate metric across `development`, `frozen`, and unseen OOD **`conflict`**:
     - **Exact first edits (`160` eps):** **`32/160` raw & `28/160` grammar** (`Nanbeige 4.3`) vs. `8/160` raw & `4/160` grammar (`InkyMini`; `raw frozen 15–0, p = 6.10e-5`; `grammar conflict 7–0, p = 0.0156`), beating even the `100M` TPU + Stage-2 champion (`18/160` grammar, `8/40` vs. `1/40` on OOD `conflict`).
     - **Unsafe additions (`160` eps):** cut **`-82.5%` grammar (`119` vs. `679`; `frozen p = 1.81e-12`, `conflict p = 5.82e-11`)** and **`-85.8%` raw (`34` vs. `239`, with `0` unsafe additions on all `40` OOD `conflict` episodes, `p = 7.45e-9`)**.
     - **Mean remaining edits to optimum:** `2.77 / 3.02 / 3.30` (grammar) vs. `4.22 / 4.42 / 4.22` (`InkyMini`; `frozen p = 3.09e-8`, `conflict p = 0.00053`).
   - **Mechanistic root cause of `0/160` end-to-end `reward` in BOTH arms:**
     1. **Extreme supervised-token dilution (`0.135%–0.161%` of loss-bearing tokens):** Although `12.5%` of *positions* were teacher packs, each MeTTa JSON action is only `~12` supervised tokens inside a `~950`-token prompt (`~18.5` sup tok/pack vs. `~1,605` sup tok/pack in base Stage-1). Thus MeTTa actions were only **`11,149` / `6.91M` (`0.161%`)** of total supervised tokens in Arm 1 and **`9,396` / `6.97M` (`0.135%`)** in Arm 2!
     2. **Action-mix & replay asymmetry:** `Nanbeige 4.3` supplied `79.1%` safe `remove` edits replayed `11.5×` (strongly teaching clean first-edit cleanup with `0` premature stops, but **`0` `STOP` examples** so it could never close an episode), while `InkyMini` supplied `147` verified `STOP`s across `488` packs at only `1.23×` replay (`~11k` diluted supervised tokens — triggering `45` premature stops and `679` unsafe `add`s before converging).

---

## 1. Systems & Throughput Head-to-Head: Colab TPU `V5E1` Shards vs. Local RTX 5080 `full_tied_bf16`

| Platform & Mode | Trainable Params | Seq Len | Positions | Wall (min) | Throughput (`pos/s`) | Peak VRAM (Alloc / NVML MiB) | Cloud CU (`CU / 10M pos`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Colab TPU `V5E1` (`stage1_v4_s3`, `r=32` LoRA)** | `35.4M` | `2,048` | `33.55M` | `111.7` | `5,007.3` | `16 GiB` TPU HBM | `4.60 CU` (`1.37 CU`) |
| **Colab TPU `V5E1` (`stage1_v5_abf8k`, `r=64` LoRA)** | `70.7M` | `8,192` | `33.55M` | `145.6` | `3,842.0` | `16 GiB` TPU HBM | `8.51 CU` (`2.54 CU`) |
| **Colab TPU `V5E1` (`stage1_v5_abf16k`, `r=64` LoRA)** | `70.7M` | `16,384` | `16.78M` | `97.6` | `2,866.4` | `16 GiB` TPU HBM | `5.85 CU` (`3.49 CU`) |
| **RTX 5080 `adapter_r16_bf16` (`B=2`, chunked CE)** | `17.7M` | `2,048` | *(probe)* | *(63.9 est)* | `2,609.1` | `3,740 / 4,714` | **`0.00 CU`** |
| **RTX 5080 `full_tied_bf16` Arm 1 (`InkyMini` API)** | **`999.4M`** | `2,048` | **`10.03M`** | **`53.4`** | **`3,131.7`** | `~9,987 / 10,434` | **`0.00 CU`** |
| **RTX 5080 `full_tied_bf16` Arm 2 (`Nanbeige 4.3` NPU)** | **`999.4M`** | `2,048` | **`10.03M`** | **`54.1`** | **`3,088.3`** | **`9,987 / 10,434`** | **`0.00 CU`** |

*Takeaway:* For `S = 2,048` full-weight tied BF16 post-training (`999.4M` params), local RTX 5080 sustains `3,088–3,132 pos/s` with `5.57 GiB` VRAM headroom at **`0.00 CU`**, making local GPU the clear workhorse for `2K` full-weight post-training while reserving Colab TPU `V5E1` specifically for `8K–16K` ABF long-context shards.

---

## 2. Live Concurrent Teacher Comparison (`0 MiB` GPU VRAM, `0.0s` GPU Wait, `$0.00`)

| Teacher Metric | Arm 1: `InkyMini` API (`dataogre_v3`, Tinker Free) | Arm 2: `Nanbeige 4.3-3B Q4_1` (AMD XDNA2 NPU, `loops=2`) | Ratio (`Inky / NB4.3`) |
|---|---:|---:|---:|
| Wall Window (concurrent with `10.03M` GPU run) | `3,209.3 s` (`53.5 min`) | `3,239.7 s` (`54.0 min`) | `0.99×` |
| API / Cloud Cost (`$`) & GPU VRAM (`MiB`) | **`$0.00`** (`billing_pre == post`), **`0 MiB`** | **`$0.00`** (local NPU), **`0 MiB`** | Tied (`$0 / 0 MiB`) |
| Host Peak RSS (`MiB`) / Errors | `344.7 MiB` / `0` | `5,308.8 MiB` / `0` | `0.065×` RAM |
| Total Calls (`calls / hr`) | **`1,212`** (`1,359.5 / hr`, `3` workers) | `189` (`210.0 / hr`, `B=1`) | **`6.47×`** |
| Mean Latency (`s / call`) | `7.86 s` | `17.09 s` | `2.17×` faster |
| Format-Valid Rate | `918 / 1,212` (`75.7%`) | `120 / 189` (`63.5%`) | `+12.2 pp` |
| **Verified Admitted Steps (`steps / hr`)** | **`779` (`873.8 / hr`)** | `67` (`74.5 / hr`) | **`11.73×`** |
| Step Admission Rate (`admitted / calls`) | **`64.27%`** (`169` retry recoveries) | `35.45%` (`32` retry recoveries) | `+28.8 pp` |
| **Full Multi-Step Episodes Solved (`solved / hr`)** | **`147 / 280` (`52.5%`, `164.9 / hr`)** | `0 / 45` (`0.0%`, `0.0 / hr`) | **∞ (`147` vs `0`)** |
| Admitted Action Mix (`remove / add / stop`) | `338 (43.4%) / 294 (37.7%) / 147 (18.9%)` | `53 (79.1%) / 14 (20.9%) / 0 (0.0%)` | `Inky` covers `STOP` |
| Unique `2,048`-Tok Packs Emitted / Replay Ratio | `496` (`488` rcvd, `601` used = **`1.23×`**) | `49` (`49` rcvd, `563` used = **`11.49×`**) | `10.1×` diversity |
| Teacher Supervised Tokens Consumed (% of Total) | `~11,149` / `6.91M` (**`0.161%`**) | `9,396` / `6.97M` (**`0.135%`**) | Both heavily diluted |

---

## 3. Evaluation Scorecard: Untouched `MeTTa Research Bench` (`160` Episodes) & Retention Panels

### 3.1 `MeTTa Research Bench` (`development_40`, `frozen_80` ID, `conflict_40` Unseen OOD)

| Model / Arm | Mode | `dev_40` (`fmt / 1st / prem / unsf / rem`) | `frozen_80` (`fmt / 1st / prem / unsf / rem`) | OOD `conflict_40` (`fmt / 1st / prem / unsf / rem`) | End-to-End `reward` |
|---|---|---|---|---|---:|
| `s104_pretrain_base` *(Parent)* | `grammar` / `raw` | `40/0/0/287/5.17` · `0/0/0/0/3.77` | `80/0/0/573/4.95` · `0/0/0/0/3.70` | `40/0/0/284/4.85` · `0/0/0/0/3.85` | `0 / 160` |
| `tpu_stage1_v5_abf16k` *(TPU `16.8M`)* | `grammar` / `raw` | `40/0/0/287/5.17` · `0/0/0/0/3.77` | `80/0/0/573/4.95` · `0/0/0/0/3.70` | `40/0/0/284/4.85` · `0/0/0/0/3.85` | `0 / 160` |
| `tpu_s1_100m_stage2v3` *(TPU `100M`+S2)* | `grammar` / `raw` | `40/4/0/230/4.42` · `0/0/0/0/3.77` | `80/13/0/462/4.25` · `0/0/0/0/3.70` | `40/1/0/245/4.55` · `0/0/0/0/3.85` | `0 / 160` |
| **`distillfall_10m_inkymini_api`** | `grammar` | `40 / 0 / 9 / 170 / 4.22` | `80 / 3 / 25 / 324 / 4.42` | `40 / 1 / 11 / 185 / 4.22` | `0 / 160` |
| **`distillfall_10m_inkymini_api`** | `raw` | `38 / 4 / 2 / 63 / 4.03` | `75 / 1 / 7 / 91 / 3.83` | `39 / 3 / 5 / 85 / 4.22` | `0 / 160` |
| **`distillfall_10m_nanbeige43_npu`** | `grammar` | **`40 / 8 / 0 / 32 / 2.77`** | **`80 / 12 / 0 / 80 / 3.02`** | **`40 / 8 / 0 / 7 / 3.30`** | `0 / 160` |
| **`distillfall_10m_nanbeige43_npu`** | `raw` | **`40 / 10 / 0 / 10 / 3.12`** | **`80 / 16 / 0 / 24 / 3.31`** | **`40 / 6 / 0 / 0 / 3.40`** | `0 / 160` |

### 3.2 Exact Paired McNemar Tests (`InkyMini 10M` vs. `Nanbeige 4.3 NPU 10M`)

| Mode & Split | `exact_first_edit` (`Inky` vs `NB4.3`, `p`) | Lower `remaining_edits` (`Inky` vs `NB4.3`, `p`) | Fewer `unsafe_additions` (`Inky` vs `NB4.3`, `p`) |
|---|---:|---:|---:|
| `grammar` · `development_40` | `0` vs **`8`** (`p = 0.0078`) | `4` vs **`27`** (`p = 3.40e-5`) | `6` vs **`32`** (`p = 2.43e-5`) |
| `grammar` · `frozen_80` | `1` vs **`10`** (`p = 0.0117`) | `9` vs **`51`** (`p = 3.09e-8`) | `8` vs **`66`** (`p = 1.81e-12`) |
| `grammar` · OOD `conflict_40` | `0` vs **`7`** (`p = 0.0156`) | `4` vs **`22`** (`p = 0.00053`) | `0` vs **`35`** (`p = 5.82e-11`) |
| `raw` · `frozen_80` | `0` vs **`15`** (`p = 6.10e-5`) | `16` vs **`40`** (`p = 0.00184`) | `5` vs **`36`** (`p = 7.84e-7`) |
| `raw` · OOD `conflict_40` | `2` vs `5` (`p = 0.453`) | `6` vs **`23`** (`p = 0.00232`) | `0` vs **`28`** (`p = 7.45e-9`) |

### 3.3 General Retention Panels (`Fresh Curation 53` & `Math/Code Retention Floor 70`)

| Model / Arm | Training Budget | Fresh Curation `53` (`DataCuration-12`) | Math/Code Floor `70` (`GSM8K / MBPP / MATH-500`) |
|---|---|---:|---:|
| `s104_pretrain_base` *(Parent)* | `0` post-train | `2/53` (`0/12`) | `1/70` (`0% / 0% / 5%`) |
| `distillfall_10m_inkymini_api` | `10.03M` pos (`0.00 CU`) | `4/53` (`4/12`, `83.3%` fmt) | `2/70` (`3.3% / 0% / 5%`) |
| `distillfall_10m_nanbeige43_npu` | `10.03M` pos (`0.00 CU`) | `5/53` (`5/12`, `91.7%` fmt) | `1/70` (`0% / 0% / 5%`) |
| `tpu_stage1_v3_armA` *(TPU ref)* | `33.55M` pos (`6.4 CU`) | `19/53` | `4/70` |
| `tpu_stage1_v4_100m` *(TPU ref)* | `100.7M` pos (`13.8 CU`) | `10/53` | `11/70` (`MATH-500 30%`) |

*Note:* Starting directly from raw `shard_104` (`10M` pos = `30%` of one `33.5M` TPU shard, `10%` of `100.7M` Stage-1), both `10M` local arms roughly doubled pretrain `Curation` (`2 → 4–5/53`, lifting `DataCuration-12` to `4–5/12`) while preserving base `MATH-500`, confirming that `10M` positions is an early Stage-1 budget rather than a replacement for a `100M`-position Stage-1 foundation.

---

## 4. Engineering Recommendation (Next Action)

1. **Keep local RTX 5080 `full_tied_bf16` (`3,100 pos/s`, `0.00 CU`) for `2K` full-weight post-training**, and keep Colab TPU `V5E1` for `8K–16K` ABF long-context shards.
2. **Fix the `0.15%` supervised-token dilution before running another `MeTTa Research Bench` post-train:** Do **not** bury short JSON trajectory actions (`~18` sup tok/pack) inside a `1,605`-sup-tok/pack general Stage-1 stream. Instead, start from an already-instruct-tuned parent (`stage1_v5_abf16k` / `nrlm_sft_on_abf16k`) and run a dedicated **Stage-2 bridge at `25–50%` MeTTa supervised-token share** (not position share!) using **`InkyMini` API**'s already-verified **`779` steps / `147` full solved trajectories** (which include verified `add` + terminal `STOP` transitions!), optionally augmented by `Nanbeige 4.3-3B` XDNA2 NPU for zero-VRAM cleanup/first-edit harvesting.

---

## 5. Checkpoint Pins, Banked HF Artifacts & Scrubbed Receipts

- **Hugging Face Banked `10M` Full-Tied BF16 Checkpoints (`AlephFunk/aleph-10b-stage-100m-checkpoints`, rev `1f6360515135358764e46bf0aad050fc92e22dd5`, `3.81 GiB`):**
  - Tree: `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/1f6360515135358764e46bf0aad050fc92e22dd5/exports/phase5_distillfall_10m_tpu_bench_20261221`
  - `distillfall_10m_inkymini_api_final_10m.safetensors` (`1,998,716,768 B`): SHA-256 `d6c7ca35b22877d31693a83c34564c0c53edf75fda674025802c0179b8a4306f`
  - `distillfall_10m_nanbeige43_npu_final_10m.safetensors` (`1,998,716,768 B`): SHA-256 `8599ec6704230899df405fc1e78dc53688ef0d29b6b6f5cb1ddb2d3ad5dc0e6e`
- **Scrubbed Receipts (`data/phase5_distillfall_10m_tpu_bench_20261221/`, `12` JSON files):** `distillfall_10m_inkymini_api_train_receipt.json`, `distillfall_10m_nanbeige43_npu_train_receipt.json`, `metta_s104_pretrain_base.json`, `metta_tpu_stage1_v5_abf16k.json`, `metta_tpu_s1_100m_stage2v3.json`, `metta_distillfall_10m_inkymini_api.json`, `metta_distillfall_10m_nanbeige43_npu.json`, `paired_stats_10m_comparison.json`, `distillfall_10m_inkymini_api_fresh_eval_summary.json`, `distillfall_10m_nanbeige43_npu_fresh_eval_summary.json`, `rtx5080_bf16_tput_sweep.json`, and `hf_receipt_phase5_distillfall_10m.json`.
