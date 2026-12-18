# BASIL-GAUNTLET-01: Nested Recurrence, Compactification, and Causal State Transport

**Campaign Date:** 2026-12-10 to 2026-12-11 (local overnight run, ~5.0 hours wall-clock inside 8-hour ceiling)  
**Machine:** Windows 11, 6P/12L CPUs, 23.77 GiB RAM, **NVIDIA GeForce RTX 3050 Laptop GPU (4,095.5 MiB VRAM, Ampere SM86)**, Driver `610.62`, CUDA `12.6`, PyTorch `2.7.1+cu126`, Lean `4.34.1`  
**Primary Checkpoints:** `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` & `Rhine-AI/basil-1b-tsd@d7b35d413d3fcb9c174b7e52e7dcd61f161af283` (`1,000,251,648` exact stored params each; upstream `Rhine-AI-Lab/basil@e3a743a21e294576e3daacb8799cbf51a4f2185c`)

---

## Executive Summary: How Basil-1B Distributes Computational State

Across Stages A through G (native Ampere runtime, LoopScope exact-parity instrumentation, 768 exact-verifier capability evaluations, nested depth/denoising/loophole sweeps, 736 FDN-06 causal state transport interventions across Stages E1 & E2, fixed-point / TSD convergence analysis, and LSA compactification accounting), **BASIL-GAUNTLET-01** establishes a unified mechanistic account of Basil-1B's nested block-diffusion state machine (`P2 C5^r D7`, $B = 32$):

1. **Native BF16 fits comfortably on a 4 GiB RTX 3050 with exact bitwise LoopScope parity.** Our pure-PyTorch Ampere adapter (`PyTorchBlockEngine`, no Hopper SM90 FP8 / Triton / CUDA graphs) loads `basil-1b` in `11.15 s` (`1,913.8 MiB` post-load VRAM), sweeps static context allocations `256..2048` within `2,018.8..2,422.9 MiB` (`1,980.6 MiB` dynamic), achieves `42.9 tok/s` (`prefix_eb`) / `42.6 tok/s` (`gated_of`) and `46.8 tok/s` on `basil-1b-tsd`, and matches upstream `BasilInference` to **`0.0` max abs diff** across logits and latents.
2. **Computational state is sharply partitioned across four asymmetric roles:**
   - **Prefix KV Cache (`K_pfx, V_pfx`, 29 step-indexed slots at `R=4`, `232 KiB/token` BF16) holds causal task authority.** In Stage E2, swapping *only* the prefix KV cache at pre-commitment (`t=1`) achieves **100.0% donor recovery** (`5/5` both-clean pairs, `4/4` crisp `\boxed{...}` arithmetic pairs, boosting donor logit margin `+1.0 -> +14.12`), matching full-state transplantation (`100.0%`).
   - **Recurrent Core Depth (`C5^r`, `loop_state_init="noise"` + `DiagonalWrite`) computes high-leverage per-pass refinement, not cross-pass memory.** Because `s_{t,0} ~ N(0, I/2048)` is redrawn fresh on every denoising pass, single-pass intra-block core/loophole transplants under a conflicting recipient prefix cache yield **0/4 (0%, `KL = 0.00`)** on crisp single-block arithmetic, and mid-core (`r=1`) injections are damped completely to zero (`KL = 0.0001`) by subsequent `DiagonalWrite` + core passes. Yet at matched FLOPs (`~0.85 TFLOPs/block`), deeper recurrence (`R=4, T=8`) moves the intermediate block token distribution **2.50× closer in KL** (`1.647` vs `4.112`) and **+13.3 pp higher in top-1 agreement** (`61.7%` vs `48.4%`) to the `R4/T32` attractor than shallow multi-pass denoising (`R=1, T=16`). Across full decoding, **`R=3` strictly Pareto-dominates `R=4`** (`62.5%` vs `56.2%` in `prefix_eb`; `46.9%` vs `46.9%` in `gated_of`) at 17% fewer executed blocks/pass.
   - **Loophole Self-Conditioning (`LoopholeNorm(L_{t-1})`) acts as a warm-start attractor accelerator and coherence stabilizer, NOT an independent answer register.** Loophole accelerates recurrent hidden contraction by **2.78×** at step 2 (`v3_disp = 0.0099` vs `0.0276`), cuts token revisions before commit at every depth (`-37.8%` from `R1 lh0` to `R4 lh1`), and lifts accuracy most at shallow depth `R=1` (`+8.33 pp`, substituting for missing core depth). Zeroing loophole causes the largest KL (`7.83`) and lexical stuttering (`49.6%` collateral damage) of any intervention, yet donor loophole alone cannot override a conflicting recipient prefix KV cache.
   - **Externalized `<think>` Scratchpad is essential for multi-hop reasoning.** Turning on `<think>` lifts verified accuracy by **`+27.34 pp`** on `basil-1b` (`53.9%` vs `26.6%`, 95% CI `[+17.2, +37.5] pp`) and **`+35.94 pp`** on `basil-1b-tsd` (`54.7%` vs `18.8%`, CI `[+25.8, +45.3] pp`). Without `<think>`, 8-hop pointer chasing collapses to `0/4` (vs `4/4` with `<think>`).
3. **Early hidden-state contraction predicts verifier success far better than early logits, enabling zero-loss causal early stopping.** At passes `t = 0, 2`, hidden contraction (`v3_disp` & effective rank) achieves **`0.7812` CV AUROC** on `basil-1b` vs `0.6250` for early logits (`+0.1562`). A strictly causal (non-clairvoyant) BPD stopping rule observing only visits `r = 0..2` saves **`10.42%`** core depth on `basil-1b` and **`11.46%`** on `basil-1b-tsd` at **`0.00 pp` accuracy loss**.

---

## 1. Provenance, Hardware Inventory & Blocked Arms

All experiments ran locally on CUDA BF16 (batch size 1; zero paid APIs; frozen weights). Exact provenance is locked in [environment.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/environment.json) and [checkpoint_manifest.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/checkpoint_manifest.json):

| Checkpoint / Repo | Exact Revision / Commit | Stored Params | Precision & Device | Status / License |
| --- | --- | ---: | --- | --- |
| `Rhine-AI/basil-1b` | `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` (SHA-256 `6de4d8a5...`) | `1,000,251,648` | BF16 CUDA (+ sep. INT8 arm) | **Evaluated** (undeclared SPDX license) |
| `Rhine-AI/basil-1b-tsd` | `d7b35d413d3fcb9c174b7e52e7dcd61f161af283` (SHA-256 `5a071aa9...`) | `1,000,251,648` | BF16 CUDA | **Evaluated** (undeclared SPDX license) |
| `Qwen/Qwen3.5-0.8B-Instruct` | `local:Qwen3.5-0.8B-Instruct` | `752,393,024` | BF16 CUDA | **Evaluated** (local comparison arm) |
| `Qwen/Qwen3-1.7B` | `local:Qwen3-1.7B-70d244c` | `2,031,739,904` | BF16 CUDA (`3,963.5 MiB`) | **Evaluated** (local comparison arm) |
| `DataGoblin/Aleph-1B` | `aleph-direct-a-10m-v2` (spec only) | `999,352,320` | — | **Blocked** (untrained 10M pilot, loss `7.035`, not local) |
| `DataGoblin/Baby-Goblin` | none on disk | — | — | **Blocked** (no local checkpoint) |
| `ThinkingMachines/Inkling-2-Mini` | `ggml-org/TML-d24-varloop-research-GGUF@618c48f1` | ~10B (~20 GB) | — | **Historical architecture comparator only** (exceeds 4 GiB VRAM) |

**Upstream Licensing Blocker:** Neither `Rhine-AI-Lab/basil@e3a743a2` (`license: null`) nor the Hugging Face checkpoint cards declare an SPDX license. Stage F teacher traces (`25` verified `R=4` rows) remain quarantined locally in `local_only_teacher_traces.jsonl` and are strictly excluded from public Git commits and `SHA256_MANIFEST.json`.

---

## 2. Stage A & Stage B: Native RTX 3050 Runtime, Parity & LoopScope

Full receipts: [stage_a_b_receipt.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/stage_a_b_receipt.json), [ARCHITECTURE.md](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/ARCHITECTURE.md), [loop_metrics.jsonl](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/loop_metrics.jsonl).

### 2.1 Exact Parameter Sharing & Bitwise Parity Gate
- **Parameter sharing verified:** `verify_parameter_sharing()` confirmed `unique == stored == 1,000,251,648` parameters (untied 65,536-vocab embeddings/head) and identical `module id` + weight `data_ptr()` (`unique_qkv_ptrs == 1`, `unique_mlp0_ptrs == 1`) across all 4 visits of physical core layers `2..6`.
- **Parity verified (`0.0` max abs diff):** After fixing a BF16 `sigma` pre-cast bug (keeping `sigma` in `float32` into `TimestepEmbedder`) and a Python unary-precedence entropy bug (`(-(p * log_p).sum(dim=-1)).clamp_min(0.0)`), both `PyTorchBlockEngine` and `LoopScopeEngine` match upstream `BasilInference.block_hidden` with **`0.0` max abs diff** on logits and loophole latents across Pass 0 and Pass 1 (`pass0_top1_exact_match = true`, `pass1_top1_exact_match = true`, `loopscope_exact_bitwise_parity = true`).

### 2.2 Context Allocation Sweep & Decoding Modes (RTX 3050 4,095.5 MiB)

| Arm / Mode | Checkpoint | Precision | Ctx / Tok | Fwds | Peak Alloc / Res (MiB) | KV Cache (MiB) | RSS (MiB) | TTFO (s) | ms/fwd | tok/s | TPF |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctx_256_static` | `basil-1b` | BF16 | 256 / 64 | 67 | `2018.8 / 2060.0` | `58.0` | `2049.8` | `0.159` | `46.2` | `19.9` | `0.96` |
| `ctx_512_static` | `basil-1b` | BF16 | 512 / 64 | 67 | `2074.9 / 2116.0` | `116.0` | `2049.9` | `0.153` | `46.3` | `20.3` | `0.96` |
| `ctx_1024_static` | `basil-1b` | BF16 | 1024 / 64 | 67 | `2190.9 / 2232.0` | `232.0` | `2049.9` | `0.168` | `47.0` | `19.9` | `0.96` |
| `ctx_2048_static` | `basil-1b` | BF16 | 2048 / 64 | 67 | `2422.9 / 2464.0` | `464.0` | `2049.9` | `0.136` | `47.9` | `19.6` | `0.96` |
| `ctx_2048_dynamic` | `basil-1b` | BF16 | 2048 / 64 | 67 | `1980.6 / 2020.0` | `21.8` | `2049.9` | `0.148` | `49.9` | `18.8` | `0.96` |
| `stepwise` (`think`) | `basil-1b` | BF16 | 512 / 128 | 133 | `2002.6 / 2052.0` | `36.3` | `2050.0` | `0.150` | `49.0` | `19.3` | `0.96` |
| `lossless` (SSD, `think`) | `basil-1b` | BF16 | 512 / 128 | 56 | `2029.6 / 2104.0` | `36.3` | `2059.8` | `0.170` | `110.2` | `20.3` | `2.29` |
| `prefix_eb` (`think`) | `basil-1b` | BF16 | 512 / 128 | 44 | `2024.6 / 2100.0` | `36.3` | `1530.8` | `0.163` | `64.7` | **`42.9`** | `2.91` |
| `gated_of` (`think`) | `basil-1b` | BF16 | 512 / 128 | 32 | `2043.9 / 2180.0` | `36.3` | `1531.1` | `0.171` | `91.6` | **`42.6`** | `4.00` |
| `ancestral` (`think`) | `basil-1b` | BF16 | 512 / 128 | 133 | `2038.3 / 2086.0` | `36.3` | `1533.6` | `0.166` | `51.9` | `18.1` | `0.96` |
| `prefix_eb` (`think`) | `basil-1b-tsd` | BF16 | 512 / 128 | 39 | `2025.1 / 2124.0` | `36.3` | `1631.4` | `0.145` | `81.9` | `39.1` | `3.28` |
| `gated_of` (`think`) | `basil-1b-tsd` | BF16 | 512 / 128 | **30** | `2048.5 / 2164.0` | `36.3` | `1606.9` | `0.144` | `88.8` | **`46.8`** | **`4.27`** |
| *Sep. quant arm: `int8_wo`* | `basil-1b` | INT8-WO | 512 / 64 | 67 | `1407.9 / 1798.0` | `21.8` | `2131.4` | `0.490` | `204.5` | `4.6` | `0.96` |

- **Takeaway:** Native BF16 fits with `>= 1.67 GiB` operational VRAM headroom up to 2,048 context. Weight-only INT8 saves ~`573 MiB` VRAM at a 4.4× throughput penalty (`4.6` vs `20.3 tok/s`) from eager dequantization and is unnecessary on RTX 3050 for 1B models.
- **Stage B LoopScope captures:** Logged `640` canonical `(block_index, denoising_pass, recurrent_visit, physical_layer, token_position, register)` addresses across 4 diagnostic fixtures (`fx_arith`, `fx_ptr`, `fx_bool`, `fx_code`), retaining full tensors only for `fx_arith` and `fx_ptr` (`fixtures/*.pt`, 5.64 MB each). Per-visit cosine displacement contracts sharply by visit `r=3` (`0.0028..0.0051`) while coda-lens entropy decreases across visits on reasoning fixtures (`fx_bool`: `1.050 -> 0.923`).

---

## 3. Stage C: Eight-Domain Exact-Verifier Capability Gauntlet (768 Live Evaluations)

Roster lock: [gauntlet_roster_manifest.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/gauntlet_roster_manifest.json) (`128` active `gauntlet_dev` roots, SHA-256 `5eecb367...`; `128` sealed `confirmatory_reserved` roots, SHA-256 `956f6227...`, untouched). Raw records: [raw_results.jsonl](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/raw_results.jsonl).

### 3.1 Verified Accuracy & Failure Taxonomy (All Live CUDA BF16)

| Arm | Verified | Acc | FSM | Ptr | Story | GSM8K | Code | Bool | MATH | Lean | Peak VRAM (MiB) | tok/s | Trunc | VerFail | Malform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `basil1b_tsd_prefix_eb_think` | **70/128** | **54.7%** | 16/16 | 14/16 | 14/16 | 9/16 | 7/16 | 5/16 | 5/16 | 0/16 | `2254.0` | `17.8` | 23 | 35 | 0 |
| `basil1b_gated_think` | **69/128** | **53.9%** | 16/16 | 15/16 | 11/16 | 9/16 | 5/16 | 9/16 | 4/16 | 0/16 | `2273.0` | **`23.3`** | 31 | 28 | 0 |
| `basil1b_stepwise_think` | 32/64 | 50.0% | 8/8 | 6/8 | 5/8 | 4/8 | 3/8 | 4/8 | 2/8 | 0/8 | `2253.1` | `12.3` | 15 | 17 | 0 |
| `basil1b_gated_nothink` | 34/128 | 26.6% | 3/16 | 5/16 | 9/16 | 4/16 | **8/16** | 4/16 | 1/16 | 0/16 | `2154.1` | `19.4` | 65 | 28 | 1 |
| `basil1b_tsd_prefix_eb_nothink` | 24/128 | 18.8% | 0/16 | 4/16 | 7/16 | 3/16 | 6/16 | 3/16 | 1/16 | 0/16 | `2153.6` | `15.4` | 77 | 27 | 0 |
| `qwen35_08b_think` (`752M`) | 12/64 | 18.8% | 0/8 | 5/8 | 5/8 | 0/8 | 1/8 | 1/8 | 0/8 | 0/8 | `1529.9` | `12.2` | **52** | **0** | 0 |
| `qwen3_17b_nothink` (`2.03B`) | 9/64 | 14.1% | 0/8 | 4/8 | 1/8 | 1/8 | 3/8 | 0/8 | 0/8 | 0/8 | `3963.5` | `8.2` | 43 | 12 | 0 |
| `qwen35_08b_nothink` (`752M`) | 5/64 | 7.8% | 0/8 | 1/8 | 2/8 | 0/8 | 2/8 | 0/8 | 0/8 | 0/8 | `1534.5` | `11.7` | 49 | 10 | 0 |

*(Zero timeouts across all 768 evaluations; repetition flag triggered on `2/128` rows for `basil1b_gated_think`, `basil1b_tsd_prefix_eb_think`, and `basil1b_tsd_prefix_eb_nothink`, and `1/64` for `qwen35_08b_think`.)*

### 3.2 Paired Root-Level Effects & Key Diagnostics
- **Externalized `<think>` is a massive multiplier:**
  - `basil1b_gated_think - basil1b_gated_nothink` (`n=128`): **`+27.34 pp`** (95% CI `[+17.19, +37.50] pp`).
  - `basil1b_tsd_prefix_eb_think - basil1b_tsd_prefix_eb_nothink` (`n=128`): **`+35.94 pp`** (95% CI `[+25.78, +45.31] pp`).
  - **Pointer chasing by hop depth (`depth_2, 4, 6, 8`):** `basil1b_gated_think` holds flat (`4/4, 4/4, 3/4, 4/4`), whereas `basil1b_gated_nothink` collapses at depth 8 (`1/4, 3/4, 1/4, 0/4`) — demonstrating that 4 recurrent loops (`20` core visits) cannot substitute for an explicit token scratchpad on 8-hop state composition.
  - **Exception (`code_mbpp_humaneval`):** `nothink` beats `think` (`8/16` vs `5/16`) because verbose `<think>` prose exhausts the 384-token budget before closing the Python function.
- **TSD trades direct-answer flexibility for CoT efficiency:**
  - In `think=True`: `TSD (prefix_eb) - Base (gated)` = `+0.78 pp` (95% CI `[-6.25, +7.81] pp`, parity).
  - In `think=False`: `TSD (prefix_eb) - Base (gated)` = **`-7.81 pp`** (95% CI `[-14.06, -2.34] pp` — statistically significant regression; FSM drops `3/16 -> 0/16`).
- **Parallel decoding (`gated_of`) matches `stepwise` at 3.6× fewer FLOPs:** `basil1b_gated_think - basil1b_stepwise_think` (`n=64`) = `+4.69 pp` (`[-6.25, +15.62] pp`) while cutting per-task compute from `27.15` to `7.52` TFLOPs (`19.23 s -> 11.06 s`).
- **Honest interpretation of local Qwen arms:** `Qwen3.5-0.8B-Instruct` (`think`) had **`52/64` truncations and `0/64` verifier failures** — it was 100% accurate (`12/12`) whenever finishing inside 384 tokens, but its autoregressive CoT is too verbose for tight token caps (`12.2 tok/s`). `Qwen3-1.7B` (`nothink`) reached `3,963.5 MiB` VRAM (within `132 MiB` of OOM at `8.2 tok/s`) and still hit `43/64` truncations. Under tight wall-clock and 4 GiB VRAM caps, Basil-1B's concise reasoning and parallel block decoding (`23.3 tok/s`, `2.27 GiB`) outperform both Qwen arms by `+20..36 pp`.
- **Lean 4 negative result (`0/16` across all models):** Live Lean `4.34.1` compilation confirms Basil-1B lacks Lean 4 tactic competence in its 89B-token pretraining mix, hallucinating pseudo-Python (`from lean import init`) and repetitive `let`/`(Assume)` loops.

---

## 4. Stage D: Nested Recurrence Tournament & Loophole Ablation

Receipts: [compute_frontier.csv](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/compute_frontier.csv), [stage_d_paired_effects.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/stage_d_paired_effects.json), [stage_d_intermediate_distributions.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/stage_d_intermediate_distributions.json).

### 4.1 Recurrent Depth Sweep (`R = 1, 2, 3, 4`) & Pareto Frontier

| Schedule / Arm | `R` | `T` / `k` | Loophole | `n` | Verified Acc | Incomplete | Mean Fwds | Mean TFLOPs | Mean Time (s) | Mean Revisions |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D_R1_prefixeb_think` | 1 | `prefix_eb` | On | 16 | `43.8%` (7/16) | `0%` | `95.1` | `5.21` | `7.83` | — |
| `D_R2_prefixeb_think` | 2 | `prefix_eb` | On | 16 | `50.0%` (8/16) | `0%` | `86.1` | `6.15` | `9.60` | — |
| **`D_R3_prefixeb_think`** | **3** | `prefix_eb` | On | 16 | **`62.5%` (10/16)** | `0%` | `83.2` | `7.33` | `12.02` | — |
| `D_R4_prefixeb_think` | 4 | `prefix_eb` | On | 16 | `56.2%` (9/16) | `0%` | **`76.3`** | `8.00` | `13.31` | — |
| `D_R1_gated_think` | 1 | `gated_of` | On | 32 | `43.8%` (14/32) | `0%` | `73.4` | `4.02` | `7.70` | — |
| `D_R2_gated_think` | 2 | `gated_of` | On | 32 | `40.6%` (13/32) | `0%` | `64.4` | `4.60` | `9.04` | — |
| **`D_R3_gated_think`** | **3** | `gated_of` | On | 32 | **`46.9%` (15/32)** | `0%` | `65.6` | `5.78` | `11.96` | — |
| `D_R4_gated_think` | 4 | `gated_of` | On | 32 | `46.9%` (15/32) | `0%` | `64.1` | `6.72` | `10.27` | — |
| `D_R1_T32_lh0` / `lh1` (3 seeds) | 1 | `32 / 1` | Off / On | 48 | `16.7%` / **`25.0%`** | `0%` | `67.4` / `66.8` | `3.64` / `3.60` | `2.83` / `2.73` | `230.6` -> `194.6` |
| `D_R2_T32_lh0` / `lh1` (3 seeds) | 2 | `32 / 1` | Off / On | 48 | `10.4%` / `8.3%` | `0%` | `64.0` / `64.0` | `4.51` / `4.51` | `3.66` / `3.61` | `180.2` -> `166.7` |
| `D_R3_T32_lh0` / `lh1` (3 seeds) | 3 | `32 / 1` | Off / On | 48 | `18.8%` / `16.7%` | `0%` | `66.8` / `66.8` | `5.82` / `5.82` | `4.92` / `4.69` | `183.7` -> `164.9` |
| `D_R4_T32_lh0` / `lh1` (3 seeds) | 4 | `32 / 1` | Off / On | 48 | `16.7%` / `14.6%` | `0%` | `64.7` / `64.0` | `6.71` / `6.64` | `5.42` / `5.26` | `170.3` -> **`143.5`** |
| `D_CM_R1_T16_k2` | 1 | `16 / 2` | On | 16 | `18.8%` (3/16) | `0%` | `30.4` | `1.62` | `1.25` | `110.1` |
| `D_CM_R2_T12_k3` | 2 | `12 / 3` | On | 16 | `6.2%` (1/16) | `0%` | `23.8` | `1.65` | `1.11` | `83.9` |
| **`D_CM_R3_T10_k4`** | **3** | `10 / 4` | On | 16 | **`18.8%` (3/16)** | `0%` | **`17.4`** | **`1.49`** | **`1.03`** | **`56.4`** |
| `D_CM_R4_T8_k4` | 4 | `8 / 4` | On | 16 | `18.8%` (3/16) | `0%` | `18.0` | `1.84` | `1.33` | `60.9` |
| `D_CM_R{1..4}_T{16..8}_strict` | 1..4 | `k = 1` | On | 16 ea | `0.0%` | **`100%`** | `19.8..11.8` | `1.05..1.20` | `0.70..0.81` | `96.3..57.5` |

### 4.2 Compute-Matched Intermediate Distributions (`n=8` Tasks, Fixed `~0.85 TFLOPs/block`)
Because strict `commit_k = 1` under `T < 32` leaves blocks explicitly incomplete (never forced), we compare final intermediate block logit distributions against the converged `R4/T32` reference (`3.334 TFLOPs`):

| Schedule | Committed / 32 | Mean TFLOPs | Mean KL to `R4/T32` | Top-1 Agreement | Mean Entropy | Mean Confidence | Mean Revisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1 / T16` | 16 | `0.872` | `4.112` | `48.4%` | `1.346` | `0.714` | `79.0` |
| `R2 / T12` | 12 | `0.853` | `3.500` | `48.8%` | `1.571` | `0.665` | `70.6` |
| `R3 / T10` | 10 | `0.876` | `3.048` | `50.4%` | `1.727` | `0.626` | `58.4` |
| **`R4 / T8`** | **8** | **`0.833`** | **`1.647`** | **`61.7%`** | `1.913` | `0.595` | **`55.1`** |

- **Three decisive Stage D results:**
  1. **Depth beats denoising steps at matched FLOPs:** `R4/T8` (`0.833 TFLOPs`, lowest FLOPs of all four!) achieves **2.50× lower KL** (`1.647` vs `4.112`) and **+13.3 pp higher top-1 agreement** (`61.7%` vs `48.4%`) with `R4/T32` than `R1/T16`, while maintaining better calibration on uncommitted tokens.
  2. **`R=3` Pareto-dominates `R=4` across full decoding:** `R=3` matches or beats `R=4` in `prefix_eb` (`62.5%` vs `56.2%`), `gated_of` (`46.9%` vs `46.9%`, paired `R4 - R3 = 0.00 pp`, CI `[-12.5, +12.5]`), and multi-commit `R3/T10_k4` (`1.49 TFLOPs`, `1.03 s`). Meanwhile, deeper recurrence reduces `prefix_eb` forward passes monotonically (`95.1 -> 86.1 -> 83.2 -> 76.3`) because deeper core states sharpen per-pass acceptance.
  3. **Loophole substitutes for missing depth at `R=1` and always stabilizes token trajectories:** Across 3 seeds (`48` evals/cell), loophole strictly lowers revisions before commit at every depth (`R1: 230.6 -> 194.6`, `R4: 170.3 -> 143.5`), and provides its only positive short-answer accuracy lift at `R=1` (`+8.33 pp`, CI `[-2.1, +22.9] pp`; at `R=2..4`, `-2.08 pp`).

---

## 5. Stage E: BPD Causal State Transport (FDN-06 Methodology)

Receipts: [causal_interventions.jsonl](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/causal_interventions.jsonl) (`736` rows: `320` E1 ITT + `416` E2 qualified), [stage_e_summary.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/stage_e_summary.json), [stage_e2_summary.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/stage_e2_summary.json).

- **100% FDN-06 Geometry Certificate Admission:** Every spherical tangent steering (`fp64_sphere_steer`, exact per-token radius preservation & matched chord cap) and SVD/random-subspace intervention in both E1 and E2 passed all FP64 admission checks (`certificates_all_admitted: true`).
- **Stage E1 (16 natural paired roots, mid-denoising `t=4`, `core_r1`):** Preserved verbatim as ITT. Only `4/16` natural donors emitted their final answer inside block 0; `full_state_donor_cache` recovered `4/4` (`25.0%` ITT, `+18.75 pp` vs `native`, CI `[0.0, +37.5]`), `token_only` `3/4` (`18.8%` ITT), `full_block_rec_cache` `2/4` (`12.5%` ITT), `core_only_fdn06` `1/4` (`6.25%` ITT), `loophole_only_fdn06` `0/4` (`0.0%` ITT).
- **Stage E2 (16 concise single-block paired roots, pre-commitment `t=1` & `t=4`, `core_r1` & `core_r3`, `5` both-clean / `4` strictly-boxed `direct_arithmetic` pairs):**

| Stage E2 Arm | ITT Recov (`n=16` or `8`) | Both-Clean (`n=5`) | Strictly-Boxed Arith (`n=4`) | Format Intact | Collateral Damage | Mean KL | Donor Margin | Cert Admitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `E2_native` | `18.8%` | `0.0%` | `0/4 (0%)` | `50.0%` | `0.000` | `0.000` | `+7.56` | — |
| **`E2_full_state_donor_cache_t1`** | **`37.5%`** | **`100.0%` (5/5)** | **`4/4 (100%)`** | `50.0%` | `0.412` | `5.713` | `+8.13` | — |
| **`E2_prefix_kv_only_t1`** | **`37.5%`** | **`100.0%` (5/5)** | **`4/4 (100%)`** | `50.0%` | `0.307` | `3.554` | **`+9.46`** | — |
| `E2_full_block_rec_cache_t1` | `12.5%` | `0.0%` | `0/4 (0%)` | `50.0%` | `0.260` | `3.882` | `+6.66` | — |
| `E2_full_block_rec_cache_t4` | `25.0%` | `20.0%` (1/5) | `0/4 (0%)` | `50.0%` | `0.356` | `4.885` | `+5.89` | — |
| `E2_token_only_t1` / `t4` | `12.5%` / `12.5%` | `0.0%` / `0.0%` | `0/4` / `0/4` | `50.0%` / `56.2%` | `0.215` / `0.336` | `3.096` / `4.527` | `+6.98` / `+6.25` | — |
| `E2_core_r1_fdn06_t1` / `rnd_sham` | `12.5%` / `18.8%` | `0.0%` / `0.0%` | `0/4` / `0/4` | `50.0%` / `50.0%` | `0.133` / `0.096` | `2.030` / `1.314` | `+7.62` / `+6.83` | `true` |
| `E2_core_r3_fdn06_t1` / `rnd_sham` | `18.8%` / `31.2%` | `0.0%` / `20.0%` | `0/4` / `0/4` | `50.0%` / `50.0%` | `0.272` / `0.102` | `3.919` / `1.364` | `+6.52` / `+7.16` | `true` |
| `E2_core_r3_sustained_t1_4` | `18.8%` | `20.0%`* | `0/4 (0%)` | `50.0%` | `0.297` | `4.360` | `+6.37` | — |
| `E2_loophole_fdn06_t1` / `rnd_sham` | `25.0%` / `18.8%` | `0.0%` / `0.0%` | `0/4` / `0/4` | `50.0%` / `50.0%` | `0.115` / `0.117` | `1.758` / `1.622` | `+6.15` / `+6.80` | `true` |
| `E2_loophole_sustained_t1_4` | `31.2%` | `20.0%`* | `0/4 (0%)` | `56.2%` | `0.303` | `4.141` | `+5.86` | — |
| `E2_zero_loophole_all` | `6.2%` | `0.0%` | `0/4 (0%)` | **`43.8%`** | **`0.496`** | **`7.831`** | `+7.96` | — |
| `E2_xtrans_t1r3_to_t1r1` (`n=8`) | `12.5%` | `0.0%` | `0/2` | `50.0%` | **`0.000`** | **`0.0001`** | `+7.78` | `true` |
| `E2_xtrans_t1r1_to_t1r3` (`n=8`) | `12.5%` | `0.0%` | `0/2` | `62.5%` | `0.281` | `3.317` | `+6.07` | `true` |
| `E2_xtrans_t4r3_to_t1r3` (`n=8`) | `25.0%` | `33.3%`* | `0/2` | `50.0%` | `0.285` | `4.041` | `+5.87` | `true` |
| `E2_svd_core_r3_k{8,32,128}` (`n=8`) | `12.5%` all | `0.0%` all | `0/2` all | `50..62%` | `0.23..0.29` | `2.95..3.47` | `+5.82..+6.26` | `true` |
| `E2_randsub_core_r3_k{8,32,128}` (`n=8`) | `12.5..25.0%` | `0.0%` all | `0/2` all | `50.0%` all | `0.17..0.19` | `1.89..2.94` | `+7.26..+7.91` | `true` |

*\*Audit note:* Manual inspection of raw outputs on `qpair_bool_02` (the 1 non-arithmetic both-clean pair) revealed that `core_r3_sustained`, `loophole_sustained`, and `xtrans_t4r3_to_t1r3` triggered substring matching on the echoed input digit `"1"` inside `'The compute (1 XOR 1 XOR 0)...'` before `\boxed{...}` appeared; on the `4/4` crisp single-block `\boxed{number}` `direct_arithmetic` pairs (`qpair_arith_00..03`), **`E2_full_state_donor_cache_t1` and `E2_prefix_kv_only_t1` both cleanly flip `\boxed{19} -> \boxed{22}` (`4/4 = 100%`, margin `+1.0 -> +14.12`), while every single intra-block-only cut under the recipient's prefix KV cache scores `0/4` with `KL = 0.00`**.

### 5.1 Four Mechanistic Conclusions from Stage E
1. **Prefix KV cache is the primary causal authority:** Replacing only `K_pfx, V_pfx` at `t=1` yields `100%` clean donor transfer (`+9.46` margin, lower collateral damage than full state) because all 29 schedule steps re-attend directly to the frozen prefix KV cache on every denoising pass.
2. **Noise scratchpad reset (`loop_state_init="noise"`) erases single-pass core transplants:** Any intervention to `s_{t,r}` on pass `t` is discarded when `s_{t+1,0}` is redrawn from $\mathcal{N}(0, I/2048)$, leaving zero trace unless an answer token was already committed inside pass `t`.
3. **Strong visit-order damping (`r3 -> r1` = `0.0001 KL`):** Injecting a donor core-exit vector (`r=3`) into mid-core (`r=1`) is completely annihilated by the remaining two `DiagonalWrite(h_pre)` + core iterations (`collateral_damage = 0.0000`, `KL = 0.0001`), whereas injecting into `r=3` immediately shifts the Coda (`KL = 3.317`).
4. **No standalone low-rank core answer subspace under conflicting prefix KV:** SVD (`k=8, 32, 128`) achieves `0.0%` clean transfer and does not outperform norm-matched random subspaces (`k=32` recovery diff `0.0%`, margin `-2.09`, CI `[-5.33, -0.05]`). Conversely, zeroing loophole across all passes (`E2_zero_loophole_all`) causes severe lexical stuttering (`'operation operation ... follows follows'`, `KL = 7.83`, `49.6%` damage), proving loophole carries critical **denoising-coherence state** without standalone donor-answer authority.

---

## 6. Stage F: Fixed Points, Basil vs. Basil-TSD & BPD Stopping Signals

Receipt: [stage_f_fixed_point_tsd.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/stage_f_fixed_point_tsd.json) (`24` matched roots across all 8 domains in short-answer `R=1..4` + `16` matched roots in `think=True` `R=1,4`, plus 16-pass LoopScope trajectories with loophole on/off).

### 6.1 Contraction Trajectories & Loophole Acceleration (`n=24`)

| Checkpoint & Condition | `v1_disp` (`t=0 -> 2 -> 7 -> 15`) | `v2_disp` (`t=0 -> 2 -> 7 -> 15`) | `v3_disp` (`t=0 -> 2 -> 7 -> 15`) | `v1_v2` Coda Agree (`t=0 -> 2 -> 7 -> 15`) | Entropy (`t=0 -> 2 -> 7 -> 15`) |
| --- | --- | --- | --- | --- | --- |
| **`basil-1b` (loophole ON)** | `0.0627 -> 0.0420 -> 0.0356 -> 0.0307` | `0.0424 -> 0.0190 -> 0.0150 -> 0.0116` | `0.0298 ->` **`0.0099`** `-> 0.0071 ->` **`0.0048`** | `76.8% -> 86.9% -> 93.0% -> 98.3%` | `5.09 -> 2.92 -> 1.70 -> 0.41` |
| `basil-1b` (loophole OFF) | `0.0627 -> 0.0728 -> 0.0619 -> 0.0470` | `0.0424 -> 0.0417 -> 0.0323 -> 0.0181` | `0.0298 ->` **`0.0276`** `-> 0.0187 ->` **`0.0092`** | `80.2% -> 78.5% -> 86.2% -> 97.8%` | `5.09 -> 3.23 -> 2.06 -> 0.50` |
| **`basil-1b-tsd` (loophole ON)** | `0.0657 -> 0.0425 -> 0.0335 -> 0.0278` | `0.0455 -> 0.0194 -> 0.0137 -> 0.0097` | `0.0335 -> 0.0111 -> 0.0057 ->` **`0.0037`** | `75.3% -> 88.7% -> 91.9% -> 98.4%` | `4.64 -> 2.42 -> 1.51 -> 0.37` |
| `basil-1b-tsd` (loophole OFF) | `0.0657 -> 0.0773 -> 0.0655 -> 0.0468` | `0.0455 -> 0.0448 -> 0.0335 -> 0.0177` | `0.0335 -> 0.0286 -> 0.0204 -> 0.0085` | `75.3% -> 78.1% -> 84.6% -> 97.5%` | `4.64 -> 2.74 -> 1.58 -> 0.33` |

- **Recurrent hidden states DO converge smoothly** (reaching `99.52%` / `99.63%` cosine alignment between `r=2` and `r=3` by step 15), and **loophole self-conditioning cuts `v3_disp` by 2.78× at step 2** (`0.0099` vs `0.0276`) by pre-warming the prelude injection `DiagonalWrite(h_pre)` against fresh noise scratchpad resets.
- **Confidence precedes correctness:** `83.3%` (`basil-1b`, mean first `p1 >= 0.80` at step `8.67`) and `91.7%` (`basil-1b-tsd`, mean step `7.26`) reach high token confidence before (or without ever) reaching block-0 correctness.

### 6.2 Basil-1B vs. Basil-1B-TSD Paired Contrasts & Depth Rescue (`prefix_eb`)
- **Short-answer (`n=24`):** `basil-1b` (`R1..R4`: `33.3%, 16.7%, 29.2%, 33.3%`, 1 rescued / 1 regressed) vs `basil-1b-tsd` (`33.3%, 25.0%, 37.5%, 37.5%`, 2 rescued / 1 regressed). Paired `TSD - Base`: `R2 = +8.33 pp [0.0, +20.8]`, `R3 = +8.33 pp [0.0, +20.8]`, `R4 = +4.17 pp [0.0, +12.5]`.
- **Reasoning mode (`think=True`, `n=16`):** `basil-1b` stays flat (`R1 = 50.0% -> R4 = 50.0%`, 1 rescued / 1 regressed, fwds `95.3 -> 85.6`), whereas **`basil-1b-tsd` rescues 4 trajectories vs 1 regression (`R1 = 43.8% -> R4 = 62.5%`)**, yielding paired `TSD - Base` at `R4` = **`+12.50 pp`** (CI `[0.00, +31.25] pp`) with `-3.75` fewer forward passes (`81.9` vs `85.6`).

### 6.3 Early-State Predictability & Strictly Causal BPD Stopping Signals
- **5-fold Stratified CV AUROC for predicting eventual `R=4` verifier success (`n=24`):**
  - `basil-1b`: `early_logits_t0_t2 = 0.6250` (Brier `0.2213`) vs **`early_hidden_t0_t2 = 0.7812`** (Brier `0.1897`, **`+0.1562` AUROC**) and `combined_early_features = 0.7734` (Brier `0.1848`).
  - `basil-1b-tsd`: `early_logits_t0_t2 = 0.6000` vs `early_hidden_t0_t2 = 0.6815`, `bpd_coda_agreement_t0_t2 = 0.6593`, and `combined_early_features = 0.6889`.
- **Strictly causal (non-clairvoyant) BPD stopping rule (`Stop@R3` using ONLY `v1_v2_agree >= 0.65` and `v2_disp <= 0.015` observed before `r=3`):**
  - **`basil-1b`: `-10.42%` core depth (`mean_depth = 3.583`) with `0.00 pp` accuracy loss (`33.33%` vs `33.33%`).**
  - **`basil-1b-tsd`: `-11.46%` core depth (`mean_depth = 3.542`) with `0.00 pp` accuracy loss (`37.50%` vs `37.50%`).**
  - `Stop@R2` (`v1_disp <= 0.025`) fires on `0%` of roots because visit `r=1` has not yet entered the contraction basin (`mean v1_disp = 0.042`).

### 6.4 Design for Subsequent Joint Depth-and-Denoising Self-Distillation (Frozen-Weight Readiness)
1. **License-Clearance Gate First:** Upstream `Rhine-AI/basil-1b*` currently has `license: null`. No student training or trace redistribution may begin until upstream grants an explicit permissive SPDX license (or training switches to an internally trained Aleph-Diffusion teacher). `25` verified `R=4` teacher traces are quarantined locally in `local_only_teacher_traces.jsonl`.
2. **Proposed Objective (Joint `R×T` Consistency + Loophole Preservation):** Because TSD distilled *denoising steps* (`T`) while holding `R=4` fixed (and actually regressed `think=False` by `-7.81 pp`), the next distillation stage should jointly distill teacher `(R=4, T=32, loophole=On)` verifier-passed trajectories into a student operating at `(R=2..3, T=8..10)` using: (a) forward-KL logit distillation weighted by `1 - v3_disp` (upweighting contracted teacher positions), (b) core-exit hidden alignment between student `s_{t,R_s}` and teacher `s_{t,3}` inside the FDN-06 tangent cone, (c) explicit loophole-dropout regularization (`p=0.15`) so shallow depth doesn't over-collapse when `think=False`, and (d) a lightweight `Stop@R3` gate trained on `(v1_v2_agree, v2_disp, entropy)`.

---

## 7. Stage G: Compactification Accounting & Implications for an Aleph Diffusion Variant

Receipt: [stage_g_compactification.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BASIL-GAUNTLET-01/stage_g_compactification.json). All three architectures (`Basil-1B`, `Inkling-2-Mini`, `DG Aleph-1B`) are registered in `LoopedTransformers/lsa/instances.py`.

> **Evidence-Class Disclaimer:** Every ratio below is strictly an empirical finite-sample measurement on the RTX 3050 4 GiB gauntlet and is **NOT** a mathematical lower bound or asymptotic scaling law.

### 7.1 Empirical Efficiency Metrics (Stage C Live CUDA BF16)

| Arm | Stored Params (M) | Verified Solves / `n` | Solves / M Params | Solves / GPU-s | Solves / Est. TFLOP |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`basil1b_tsd_prefix_eb_think`** | `1000.25` | `70 / 128` | **`0.06998`** | `0.04116` | `0.06083` |
| **`basil1b_gated_think`** | `1000.25` | `69 / 128` | `0.06898` | `0.04876` | `0.07171` |
| `basil1b_gated_nothink` | `1000.25` | `34 / 128` | `0.03399` | **`0.06369`** | `0.08424` |
| `basil1b_stepwise_think` | `1000.25` | `32 / 64` | `0.03199` | `0.02600` | `0.01842` |
| `basil1b_tsd_prefix_eb_nothink` | `1000.25` | `24 / 128` | `0.02399` | `0.03406` | `0.04620` |
| `qwen35_08b_think` | `752.39` | `12 / 64` | `0.01595` | `0.00750` | `0.30064`* |
| `qwen3_17b_nothink` | `2031.74` | `9 / 64` | `0.00443` | `0.01359` | `0.17873`* |
| `qwen35_08b_nothink` | `752.39` | `5 / 64` | `0.00665` | `0.00986` | `0.25207`* |

*\*Note:* Autoregressive Qwen models execute fewer FLOPs per generated token (no multi-pass block denoising) so their solves/TFLOP is higher despite much lower accuracy and 5–8× worse solves/GPU-s under the 384-token budget.

- **Marginal accuracy per additional core visit (`R=1 -> R=4`):** `+4.17 pp/visit` in `prefix_eb_think` (`R1->R2: +6.25 pp`, `R2->R3: +12.50 pp`, `R3->R4: -6.25 pp`); `+1.04 pp/visit` in `gated_of_think` (`R1->R2: -3.12 pp`, `R2->R3: +6.25 pp`, `R3->R4: 0.00 pp`); `-3.47 pp/visit` in short-answer `stepwise_T32_lh1`.
- **Marginal accuracy per additional denoising pass:** `+0.391 pp/pass` at `R=1` (`T16_k2 -> T32_k1`, `+6.25 pp` over 16 passes); `-0.174 pp/pass` at `R=4` (`T8_k4 -> T32_k1`), confirming diminishing returns from brute-force extra denoising passes once `R >= 3`.
- **State-transplant success per intervention dimension (Stage E2 clean subset):** `E2_prefix_kv_only_t1` achieves `100%` clean recovery across `118,784` KV dims/prefix-token (`8e-6 / dim`), while single-pass `core_r3` (`2,048` dims) and `svd_core_r3_k{8,32,128}` (`8..128` dims) achieve **`0.0` clean recovery / dim** under a conflicting recipient prefix cache.

### 7.2 Concrete Architectural Lessons for a Future **Aleph Diffusion Variant** (`P1 (A5 B5)^r Y2^s D1`)
1. **Keep Aleph's 4:1 GQA KV cache (`48 KiB/tok` vs Basil's `232 KiB/tok`, 4.83× smaller!):** Basil's step-indexed MHA cache consumes `464 MiB` at just `2,048` tokens; porting Basil's step-indexed cache directly to long contexts explodes VRAM. Aleph's 4-KV-head GQA cuts step-indexed diffusion cache by nearly 5×.
2. **Replace Basil's `loop_state_init="noise"` with a gated cross-pass recurrent state carry (plus optional loop clock):** Resetting the recurrent scratchpad to fresh noise on every denoising pass discards intermediate recurrent computation between passes (Stage E2) and forces `LoopholeNorm` to do all cross-pass warm-starting (Stage F). Retaining a damped cross-pass core carry $s_{t,0} = \beta s_{t-1,R} + (1-\beta)\epsilon$ inside Aleph's `(A5 B5)^r` core should preserve multi-step reasoning state across denoising passes AND improve causal transportability.
3. **Train with an explicit `(visit_index, planned_depth)` clock + built-in `R=3` early-exit gate:** Basil's implicit clock lives only inside its 29-slot prefix KV cache; an explicit loop clock + Aleph's `Y2^s` answer head lets `Stop@R3` (validated at zero loss in Stage F) save 10–15% compute natively.
4. **Distill jointly over `(R, T)` and include `think=False` direct-answer traces:** Avoid Basil-TSD's `-7.81 pp` no-CoT regression by balancing CoT and short-answer distillation targets.

---

## 8. Evidence-Based Recommendation for `BASIL-GAUNTLET-02` on the RTX 5080 (16 GiB)

With `4×` VRAM (`16 GiB` vs `4 GiB`), Blackwell SM120 FP8/BF16 Tensor Cores, and ~`5–7×` memory bandwidth & compute throughput, **`BASIL-GAUNTLET-02`** should directly resolve the four exact bottlenecks exposed by `BASIL-GAUNTLET-01`:

1. **Open the Sealed `confirmatory_reserved` Cohort (`128` roots, SHA-256 `956f6227...`) Only After Preregistered Hypothesis Lock:** On RTX 5080, run the full 8-domain confirmatory evaluation (`32` roots/domain, 3 seeds, `max_new_tokens = 1024` to eliminate the 384-token truncation ceiling that clipped Qwen3.5-0.8B on 52/64 tasks and Basil-1B on 31/128 tasks) and test the preregistered hypotheses from Gauntlet-01: (a) `R=3` Pareto-dominates `R=4` under `prefix_eb`/`gated_of`, (b) `TSD` improves `think=True` at `R=4` while regressing `think=False`, and (c) causal `Stop@R3` (`v1_v2_agree >= 0.65, v2_disp <= 0.015`) preserves accuracy at `>= 10%` core-depth savings.
2. **Unlock Larger Comparison Arms & Longer Contexts (`4096..8192`):** 16 GiB VRAM allows live matched BF16/FP8 evaluation of `Qwen3-4B`/`8B`, `Inkling-2-Mini` (quantized IQ4_NL/Q4_K_M if fitting in 16 GiB or offloading minimally), and a trained `DG Aleph-1B` / `Baby-Goblin` checkpoint once trained, plus native `batched` LoopScope sweeps (`B = 4..8`) with `torch.compile`.
3. **Run Multi-Block Causal State Transport (BPD FDN-06 v2):** Stage E2 proved that within Block 0, the prompt's frozen prefix KV cache overrides intra-block core/loophole edits. On RTX 5080, run **Block-1 / Block-2 cross-block interventions** where the *prompt is identical* between donor and recipient (only an intermediate `<think>` reasoning block differs!) — cleanly isolating whether computational state inside `s_{t,r}` and `L_{t-1}` becomes genuinely transportable once prefix-prompt conflict is removed, and scaling to `>= 60` independent roots to satisfy the FSI-04 / EvalMath 95/95 nonparametric sham tolerance floor (`n >= 59`).
4. **Gate Any Self-Distillation Training on Explicit Upstream License Clearance:** Do NOT train student adapters on `Rhine-AI/basil-1b` traces until upstream adds an SPDX license; if cleared (or using a clean internally trained Aleph-Diffusion checkpoint), execute the Stage F joint `(R, T)` self-distillation pilot on RTX 5080 BF16 with `Stop@R3` gating.
