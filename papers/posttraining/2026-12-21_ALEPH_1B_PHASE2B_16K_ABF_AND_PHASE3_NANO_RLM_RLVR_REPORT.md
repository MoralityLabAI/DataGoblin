# Aleph-A-1B Phase 2B (`16K` RoPE ABF) & Phase 3 (`nano-rlm` SFT + INTELLECT-4 RLVR) Technical Report

- **Date:** 2026-12-21
- **Model lineage:** `Aleph-A-1B` (`shard_104`, `11.309B` pretraining tokens) → `s1v4_100m_final` (`100.7M` Stage-1) → `stage1_v5_abf8k_s1_final` (`33.55M` `8K` RoPE ABF) → **`stage1_v5_abf16k_s2_16m_final`** (`+16.78M` native `16K` RoPE ABF, `rope_theta = 1,000,000`) → **`nrlm_sft_on_abf16k`** → **`nrlm_rlvr_v2_on_abf16k`** (strict INTELLECT-4 `Dr.GRPO + IcePop + Exact Score Centering + Mixed-Group Linear Length Penalty`).
- **Compute spent:**
  - **Phase 2B (`stage1_v5_abf16k_s2_16m` on Colab `V5E1`):** **`5.85 CU`** (`336.28 → 330.43 CU` remaining; `0` active sessions; `2,866 pos/s` sustained at full `S = 16,384` on `16 GiB` TPU HBM).
  - **Phase 3 (`nano-rlm` harvests, SFT warm-start, two live RLVR runs, and all sealed evaluations):** **`0.00 CU` / `$0.00` Tinker** (executed locally on RTX 5080 via `vramorama` + `$0.00` free-tier `InkyMini` `dataogre_v3` rollouts).

---

## Executive Summary

1. **Native `16,384`-token RoPE ABF (`stage1_v5_abf16k_s2_16m_final`, `5.85 CU`):**
   - Nested per-query-chunk activation checkpointing (`q_chunk = 1024`) inside `torch_tpu` SDPA eliminated OOM at full `S = 16,384` on `16 GiB` `V5E1`, completing `128/128` steps (`16,777,216` positions, `12,520,602` supervised tokens, `7,474` unique `1.0×` roots disjoint from all `191,986` prior hashes, `0.081%` padding) at `2,866 pos/s`.
   - **Passkey NIAH (`1K..16K`, `21` deterministic probes across `15%/50%/85%` depths):** **`21 / 21 (100.0%)`**, including **`3/3` at `16,384` tokens**.
   - **Held-out `shard_99` per-position NLL (`0..16K`):** improved strictly at **every** position bucket vs. `abf8k` (`0..2K: 1.0312 → 1.0266`, `8K..12K: 0.9842 → 0.9667`, `12K..16K: 1.2019 → 1.1744`).
   - **Retention & honest diagnostic:** ChatML `retention_24` improved (`3.5484 → 3.5415` gold nats, `9/24`) and pre-Stage-2 Fresh Curation rose `17/53 → 18/53`, while pre-SFT Math/Code Floor fell `7/70 → 1/70` because residual `8K..16K` R1 `<think>` math (`5.34%` of supervised tokens) still triggered unclosed `<think>` spirals at `max_tokens = 512`.

2. **Phase 3A `nano-rlm` SFT Warm-Start (`nrlm_sft_on_abf16k`, `0.00 CU`):**
   - Built an append-only token-level structural renderer (`100%` prefix invariance verified across every live rollout), a jailed `2`-tool `nano-rlm` REPL (`ipython` with true IPython AST trailing-expression auto-display + `compact`), and deterministic offline Terminal-Bench suites (`TB-20`: `48` train / `20` strictly sealed eval across `5` families; `Hard-OOD-18`: `24` train / `18` strictly sealed eval across `6` unseen families; `0/110` untouched, `110/110` oracle PASS).
   - Trained `r = 16, alpha = 32` FP32-master LoRA (`160` steps, `lr = 1.2e-4`, `781s`) over `157` verified `nano-rlm` trajectories (`51` `$0.00` `InkyMini` TB-train incl. `3` `compact` handoffs + `100` concise 3-turn TB-train incl. `20` `compact` + `6` `$0.00` `InkyMini` Hard-OOD `1`/family) interleaved with `320` zero-`<think>` retention docs (`0/400` `<think>` verified).
   - **Result:** Restored Math/Code Floor **`9×` (`1/70 → 9/70`, `MATH-500 25%`, `MBPP 15%`)**, lifted Fresh Curation **`18/53 → 20/53`**, lifted Sealed `TB-20` from `0/20` pre-SFT to **`17/20 (85.0%)`** (`fv = 1`), and retained **`21/21 (100.0%)` `1K..16K` Passkey NIAH**.

3. **Phase 3B Live INTELLECT-4 RLVR — Controlled Ablation of Zero-Pass Format-Contrast Filtering (`0.00 CU`):**
   - **Exact train/inference ratio stability:** Across both live RLVR runs (`Q8_0` `llama-server` rollouts → `BF16` PyTorch training with exact score centering over `top_p = 0.99, top_k = 512`), `IcePop [0.2, 5.0]` kept **`99.92%–99.99%`** of tokens with `mean_rho = 1.0017–1.0093` and `100%` prefix invariance.
   - **Ablation 1 (`nrlm_rlvr_on_abf16k`, relaxing `pass_rate == 0.0` filter to keep `[0, 0, 0, -1]` format-violation contrast groups, `5` rounds / `160` rollouts, `lr = 2.5e-5`):**
     - Improved `sqlite_integrity_audit` `3/4 → 4/4` (`3` calls / `406` tok, `-52%` tokens) and lifted `Fresh_Missing_Evidence_Abstention` `6/12 → 9/12 (75.0%, all-time high)`, **but collapsed Sealed `TB-20` `17/20 → 5/20`** (`Floor 70: 9→5/70`, `Cur 53: 20→17/53`).
     - **Verified root cause:** `11 / 17` (`65%`) of Rounds 3–5 updates came from `pass = 0/4` groups with `fv = 1..2`. Under Dr.GRPO (`r_i - mean(r_g)`), a `[0, 0, 0, -1]` group assigns **`+0.25` positive advantage to broken `0.0` trajectories**, reinforcing non-terminating 8-call error loops and spiking `gnorm` to `7.51`.
   - **Ablation 2 (`nrlm_rlvr_v2_on_abf16k`, strict INTELLECT-4 `pass_rate > 0` filter + all `5` `tb_train` families + `lr = 8e-6`, `3` rounds / `120` rollouts, `21` mixed-outcome updates):**
     - **Sealed `TB-20`:** **`19 / 20 (95.0%)`** (**`+10.0` pp over SFT**, `+70.0` pp over Ablation 1), **`0` format violations / `0` format errors**, `python_bugfix` **`2/4 → 4/4 (100%)`**, `sqlite_integrity_audit` **`3/4 → 4/4 (100%)`**, `log_forensics 4/4`, `git_repo_repair 4/4`, `csv_json_repair 3/4`.
     - **Zero forgetting on Math/Code & Long Context:** Math/Code Floor held **`9 / 70 (12.9%)`** with **`MATH-500 = 30.0%` (`6/20`, tied all-time high)** and `MBPP = 15.0%`; **`1K..16K` Passkey NIAH held `21 / 21 (100.0%)`** (`3/3` at `16,384` tokens); Fresh Curation landed `17/53` (`-3` vs. SFT `20/53`, reported transparently).
   - **Honest scientific boundary (`Hard-OOD-18`):** `0/18` across pre-SFT, SFT (`1` trace/family = `3.8%` of SFT), and both RLVR runs — empirically confirming INTELLECT-4 Sec. 3.2.5: on-policy Dr.GRPO cannot bootstrap `0/G` unseen-schema families; SFT must first cross the `>= 20%` competence band before RLVR amplifies them.

---

## 1. Phase 2B: `8K → 16K` RoPE ABF Continuation (`stage1_v5_abf16k_s2_16m`)

### 1.1 Data Composition & Hardware Engineering
- **Pack manifest (`abf16k_pack_manifest.json`):** `1,024 × 16,384 = 16,777,216` positions, `7,474` unique `1.0×` roots (strictly disjoint from all `191,986` Phase 1 + Phase 2A hashes), `12,520,602` supervised tokens, `0.081%` padding, `57.48%` of positions in `8K..16K` ultra-long documents (`ultra_cooldown_8k_16k: 30.42%`, `ultra_openr_code_8k_16k: 10.31%`, `ultra_openr_science_8k_16k: 7.92%`, `ultra_openr_math_8k_16k: 5.34%`, plus `2K..8K` mid-length and `≤ 2K` concise retention anchors).
- **TPU memory optimization:** Wrapping each `q_chunk = 1024` causal doc-isolated SDPA slice in inner `checkpoint(use_reentrant=False)` when `S > 8,192` matched exact FP32/BF16 reference outputs (`fwd diff = 2.38e-7`, `grad diff <= 1.43e-6`) and sustained `2,866 pos/s` (`5,853s` train wall, `gnorm ~ 0.047–0.063`, `0` OOMs) resuming seamlessly from `stage1_v5_abf8k_s1_final` + its FP32 AdamW optimizer (`5d6950d794c2`).

### 1.2 Per-Position NLL (`0..16K`) & Passkey NIAH (`1K..16K`, `21` Probes)

| Model / Stage | `rope_theta` | `0..2K` | `2K..4K` | `4K..6K` | `6K..8K` | `8K..12K` | `12K..16K` | NIAH `1K..12K` | NIAH `16K` | NIAH Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1v4_100m_final` (Pre-ABF) | `10,000` | `1.1235` | `3.6435` | `6.1438` | `6.5763` | `6.6811` | `—` | `6/18` (`33.3%`) | `—` | `6/18` |
| `s1v4_100m_final` (Zero-shot `θ=1M`) | `1,000,000` | `1.2248` | `2.7073` | `4.1981` | `5.0419` | `5.7104` | `—` | `12/18` (`66.7%`) | `—` | `12/18` |
| `stage1_v5_abf8k_s1_final` (`8K` ABF) | `1,000,000` | `1.0312` | `1.0544` | `0.9574` | `0.9663` | `0.9842` | `1.2019` | `18/18` (`100%`) | `—` | `18/18` |
| **`stage1_v5_abf16k_s2_16m_final` (`16K` ABF)** | **`1,000,000`** | **`1.0266`** | **`1.0473`** | **`0.9483`** | **`0.9551`** | **`0.9667`** | **`1.1744`** | **`18/18` (`100%`)** | **`3/3` (`100%`)** | **`21/21` (`100%`)** |

*(Per-bucket delta vs. `abf8k`: `-4.6`, `-7.1`, `-9.1`, `-11.2`, `-17.5`, and `-27.5 mnats` across `0..16K`. `retention_24` = `9/24` (`37.5%`), `3.5415` gold nats vs. `3.5484` on `abf8k`.)*

---

## 2. Phase 3: `nano-rlm` SFT Warm-Start & INTELLECT-4 On-Policy RLVR on `16K` ABF

### 2.1 System Architecture & Sandbox Hardening
- **Append-only structural renderer (`renderer.py`):** Renders `system`/`user`/`assistant`/`environment` turns token-by-token, asserting strict token-ID prefix invariance across every multi-turn rollout (verified `100%` across all `376` eval + RLVR rollouts).
- **2-tool `nano-rlm` REPL (`nano_rlm_env.py`):** Workspace-jailed persistent Python REPL (`rlm.shell.run`, `rlm.ls`, `rlm.read`, `rlm.write`, `rlm.edit`, `rlm.grep`, `rlm.history`, `rlm.done`) plus `compact(handoff_summary)`. Key hardening fixes validated before training:
  1. AST trailing-expression auto-display (prevents silent `(ok, no stdout)` on bare `rlm.ls('.')`).
  2. Automatic surfacing of silent `res = rlm.shell.run(...)` calls.
  3. Per-episode `sys.path` isolation & `pkg`/`pkg.*` module cleanup.
  4. Catching `SystemExit` inside `execute_ipython` as a tool error (discovered live during RLVR Round 3 when a sampled rollout executed `sys.exit("unexpected: artifacts/")`).
  5. Stripping trailing `<|im_end|>` token returned by `llama.cpp` `/completion` before append-only closure (eliminating double `<|im_end|>` tokenization mismatch and driving `mean_rho` to `1.002–1.004`).

### 2.2 Master Evaluation Scorecard (16K ABF Parent → SFT → RLVR Ablation 1 vs. Strict RLVR v2)

| Arm | Sealed `TB-20` | `TB-20` `fv` / `ferr` | `TB-20` By Family (`log / py / csv / git / sql`) | Sealed `Hard-OOD-18` | Fresh Curation `53` | Math/Code Floor `70` (`MATH-500 / MBPP / GSM8K`) | Passkey NIAH `1K..16K` |
|---|---:|---:|---|---:|---:|---:|---:|
| `stage1_v5_abf16k_s2_16m_final` *(Pre-SFT)* | `0/20` *(ref)* | `—` | `0/4 · 0/4 · 0/4 · 0/4 · 0/4` | `0/18` *(ref)* | `18/53` (`34.0%`) | `1/70` (`5% / 0% / 0%`) | **`21/21` (`100%`)** |
| `nrlm_sft_on_abf16k` *(Stage 3A SFT)* | `17/20` (`85.0%`) | `1 / 3` | `4/4 · 2/4 · 4/4 · 4/4 · 3/4` | `0/18` (`fv=1`) | **`20/53` (`37.7%`)** | **`9/70`** (`25% / 15% / 3.3%`) | **`21/21` (`100%`)** |
| `nrlm_rlvr_on_abf16k` *(Ablation 1: `pass==0` bug)* | `5/20` (`25.0%`) | `4 / 12` | `0/4 · 0/4 · 1/4 · 0/4 · 4/4` | `0/18` (`fv=1`) | `17/53` (`Abst 9/12`) | `5/70` (`20% / 5% / 0%`) | **`21/21` (`100%`)** |
| **`nrlm_rlvr_v2_on_abf16k` *(Strict INTELLECT-4 RLVR)*** | **`19/20` (`95.0%`)** | **`0 / 0`** | **`4/4 · 4/4 · 3/4 · 4/4 · 4/4`** | `0/18` (`fv=4`) | `17/53` (`32.1%`) | **`9/70` (`30% / 15% / 0%`)** | **`21/21` (`100%`)** |

### 2.3 RLVR Optimization Telemetry (`nrlm_rlvr_v2_on_abf16k`, Strict `pass_rate > 0`, `lr = 8e-6`)

| Round | Rollouts | Train Pass | `fv` | Kept Mixed Groups | `icepop_kept` | `mean_rho` | `gnorm` Range | Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `40` | `29/40` (`72.5%`) | `0` | `5 / 10` | `0.9999` | `1.0024` | `1.13 – 3.05` | `310.7` |
| `2` | `40` | `21/40` (`52.5%`) | `1` | `9 / 10` | `0.9999` | `1.0032` | `1.17 – 3.78` | `331.8` |
| `3` | `40` | `24/40` (`60.0%`) | `0` | `7 / 10` | `0.9998` | `1.0037` | `1.15 – 7.18` | `338.4` |

*(Total: `120` live on-policy rollouts, `21` mixed-outcome Dr.GRPO updates, `1,106.4s` total wall at `0.00 CU`.)*

---

## 3. Provenance, Banked Checkpoints & Scrubbed Receipts

### 3.1 Hugging Face Model Checkpoints (`AlephFunk/aleph-10b-stage-100m-checkpoints`)
- **Phase 2B `16K` RoPE ABF (`5` files, `1.13 GB`, rev `b853b53a10415a0ae8ea108ab619b81e4c070b2c`):**
  - Tree: `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/b853b53a10415a0ae8ea108ab619b81e4c070b2c/exports/phase2_abf_longctx_20261221/stage1_v5_abf16k_s2_16m`
  - `stage1_v5_abf16k_s2_16m_final_adapter.safetensors`: SHA-256 `4e0799f44de256bf72adab94510cefa859f2be1f94d1caad25485295f3f0c0b4`
  - `stage1_v5_abf16k_s2_16m_mid_adapter.safetensors`: SHA-256 `ac9c70167e81e894a743a32c7af474c0365949ffa833fb24c200e6da0c0d1bb8`
  - `stage1_v5_abf16k_s2_16m_final_optimizer.pt`: SHA-256 `da882d9bccf9dfda8a12235a552a49c2bb89f2a418e977d7569217ab3d13bfaf`
- **Phase 3 `nano-rlm` SFT + RLVR (`6` files, `101.3 MiB`, rev `37de2e0c9884785b4a05093a40a7b0f8dd381109`):**
  - Tree: `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/37de2e0c9884785b4a05093a40a7b0f8dd381109/exports/phase3_nano_rlm_rlvr_20261221`
  - `nrlm_sft_on_abf16k_adapter.safetensors`: SHA-256 `8200dc10593ce9c078c95801864e13909c97f8ae253c44717054b0314f4afd33`
  - `nrlm_rlvr_ablation1_adapter.safetensors`: SHA-256 `f5b075d6d2ad198e07541fb7e0f590d1653c1fa8ec51d6d5b32f348fd16944ca`
  - **`nrlm_rlvr_v2_champion_adapter.safetensors`:** SHA-256 `77768305849b9f990c95d2988cb07aa49c5333cf6a0c32573e7b36ab0a272af5`

### 3.2 Scrubbed Machine-Readable Receipts (`data/phase2b_16k_and_phase3_rlvr_20261221/`)
All `24` scrubbed JSON receipts (pack manifest, TPU receipt, HF bank manifests, `0..16K` NLL & `21`-probe NIAH, `retention_24`, `$0.00` Tinker billing manifests, SFT/RLVR training receipts, sealed `TB-20` & `Hard-OOD-18` evals, Curation `53` / Floor `70` summaries, and post-RLVR `1K..16K` NIAH retention checks) are committed alongside this report under `data/phase2b_16k_and_phase3_rlvr_20261221/`.
