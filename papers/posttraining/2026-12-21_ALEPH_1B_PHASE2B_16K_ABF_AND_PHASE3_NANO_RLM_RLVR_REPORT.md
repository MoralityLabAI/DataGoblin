# Aleph-A-1B Phase 2B (`16K` RoPE ABF) & Phase 3 (`nano-rlm` SFT + INTELLECT-4 RLVR) Technical Report

- **Date:** 2026-12-21
- **Model lineage:** `Aleph-A-1B` (`shard_104`, `11.309B` pretraining tokens) → `s1v4_100m_final` (`100.7M` Stage-1) → `stage1_v5_abf8k_s1_final` (`33.55M` `8K` RoPE ABF) → **`stage1_v5_abf16k_s2_16m_final`** (`+16.78M` native `16K` RoPE ABF, `rope_theta = 1,000,000`) → **`nrlm_sft_on_abf16k`** → **`nrlm_rlvr_v2_on_abf16k`** (**banked as `nano-rlm` tool-use specialist, NOT the new default**).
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

3. **Phase 3B Live INTELLECT-4 RLVR — Diagnostic Comparison & Methodological Caveats (`0.00 CU`):**
   - **Role & deployment decision:** **`nrlm_rlvr_v2_on_abf16k` is banked strictly as a `nano-rlm` tool-use specialist, NOT the new default Aleph checkpoint.** While it reaches `19/20` vs. SFT's `17/20` on `TB-20`, both arms remain `0/18` on `Hard-OOD-18`, Fresh Curation dropped `20/53 → 17/53`, and PG-RWS-03 testing (Section 4) confirms no background-coordinator win over SFT and `0/12` workspace curation at `~14.1K` tokens.
   - **Confound notice (Ablation 1 vs. Ablation 2):** Run 2 (`nrlm_rlvr_v2_on_abf16k`) changed **three variables simultaneously** relative to Run 1 (`nrlm_rlvr_on_abf16k`): restoring the strict `pass_rate > 0` filter, lowering peak LR (`2.5e-5 → 8e-6`), and switching task mix (`mixed` `py/sql/hard_ood` → all-5-family `tb_train`). Therefore Run 2 vs. Run 1 **does not isolate the filter's causal effect**; isolating the filter alone requires holding LR and task mix fixed.
   - **Exact train/inference ratio stability:** Across both live RLVR runs (`Q8_0` `llama-server` rollouts → `BF16` PyTorch training with exact score centering over `top_p = 0.99, top_k = 512`), `IcePop [0.2, 5.0]` kept **`99.92%–99.99%`** of tokens with `mean_rho = 1.0017–1.0093` and `100%` prefix invariance.
   - **Run 1 (`nrlm_rlvr_on_abf16k`, relaxed `pass_rate == 0.0` filter + `mixed` pool + `lr = 2.5e-5`, `5` rounds / `160` rollouts):**
     - Improved `sqlite_integrity_audit` `3/4 → 4/4` (`3` calls / `406` tok, `-52%` tokens) and lifted `Fresh_Missing_Evidence_Abstention` `6/12 → 9/12 (75.0%)`, **but collapsed Sealed `TB-20` `17/20 → 5/20`** (`Floor 70: 9→5/70`, `Cur 53: 20→17/53`).
     - **Observed mechanism:** `11 / 17` (`65%`) of Rounds 3–5 updates fired on `pass = 0/4` groups with `fv = 1..2`, assigning `+0.25` positive Dr.GRPO advantage to non-terminating `0.0` loops (`gnorm` up to `7.51`).
   - **Run 2 (`nrlm_rlvr_v2_on_abf16k`, strict `pass_rate > 0` filter + all `5` `tb_train` families + `lr = 8e-6`, `3` rounds / `120` rollouts, `21` mixed-outcome updates):**
     - **Sealed `TB-20`:** **`19 / 20 (95.0%)`** (`+10.0` pp over SFT), **`0` format violations / `0` format errors**, `python_bugfix` **`2/4 → 4/4`**, `sqlite_integrity_audit` **`3/4 → 4/4`**, `log_forensics 4/4`, `git_repo_repair 4/4`, `csv_json_repair 3/4`.
     - **Retention & boundaries:** Math/Code Floor held **`9 / 70 (12.9%)`** (`MATH-500 = 30.0%`, `MBPP = 15.0%`); `1K..16K` Passkey NIAH held **`21 / 21 (100.0%)`** (needle retrieval only — **not** `16K` workspace curation; see Section 4C); Fresh Curation fell `20/53 → 17/53`; `Hard-OOD-18` remained `0/18`.

4. **PG-RWS-03 Frozen Background Coordinator Head-to-Head (`Aleph SFT` vs. `RLVR v2` behind Real Pocket Goblin Rust ACP Gate, Hosted Inky Mini Foreground, `0.00 CU` / `$0.00` Tinker):**
   - **Timing & zero-wait gate integrity:** Both frozen Aleph arms delivered **`24/24 (100%)`** packets on-time before Inky Mini needed them (`p50 = 319–358 ms` vs. Inky `4.2s`, `max_fg_wait <= 0.04 ms`), and the real Rust `goblin-gdk.exe --acp` gate rejected **`4/4` (`100%`)** live revision-mutated stale traps (`0` unauthorized or stale acceptances).
   - **No coordinator win for `v2` over `SFT` (nor over deterministic `cheap_rules`):**
     - **48-root fresh gate audit (`16` unseen `held_out_test` projects):** `v2` raised Rust gate acceptance `27/48 → 34/48` (`p = 0.0654`, fewer JSON parse drops `14 → 5`), but verified exact evidence packets tied (`10/48` vs. `9/48`, `p = 1.0`; retrieval `8/22` vs. `7/22`, `p = 1.0`; explicit abstention **`0/16` vs. `0/16`** — both cleared `ranked_evidence_ids: []` on `7–8/8` `missing_rights_abstain` roots without setting `recommended_module: "abstain"`).
     - **Live multi-turn async overlap (`12` fresh projects × `3` turns, `20` non-mutated overlapped turns):** `async_aleph_rlvr_v2` and `async_aleph_sft` tied identically at **`28/36` all / `17/20` overlapped** (`1/20` verified exact packet on-time each; `0/0` paired tie `p = 1.0`; `+1` over `inky_no_coord` `16/20`), while deterministic **`cheap_rules`** still led at **`29/36` all / `18/20` overlapped**.
     - **`16K` cluttered workspace stress probe (`12` fresh roots at `~14,160` tokens):** **BOTH `aleph_sft` and `aleph_rlvr_v2` scored `0/12` gate-accepted (`0/12` exact)** (`6–7/12` JSON parse failures, `5–6/12` hallucinating `project_id` into `ranked_evidence_ids`), proving empirically that `21/21` `16K` passkey NIAH does **not** transfer to `16K` workspace curation.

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
All `26` scrubbed JSON receipts (Phase 2B pack/TPU/HF/evals, Phase 3 harvests/SFT/RLVR/evals, plus `pg_rws03_aleph_coords_summary.json` and `pg_rws03_aleph_coords_rows.json`) are committed alongside this report under `data/phase2b_16k_and_phase3_rlvr_20261221/`.

---

## 4. PG-RWS-03 Extra Arm: Frozen Aleph SFT vs. Strict RLVR v2 Behind the Pocket Goblin Rust ACP Gate

### 4.1 Protocol & Strict Controls
- **Frozen background coordinators (`local_rtx5080_q8_0_gguf`, `vramorama`, `0.00 CU`):**
  - `aleph_sft`: `nrlm_sft_on_abf16k` (adapter `8200dc10593c`, GGUF `3952d5cc54e0`)
  - `aleph_rlvr_v2`: `nrlm_rlvr_v2_on_abf16k` (adapter `77768305849b`, GGUF `bd40fbe8e8a1`)
- **Foreground worker:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`hosted_tinker_free_tier`, verified `billing_pre == billing_post == $0.00`).
- **Gate:** Real compiled Rust `goblin-gdk --acp` (`workspace/init` → `workspace/coordinator_submit` [`read_only=true, can_execute_tools=false`] → `workspace/coordinator_consume`, audit-logged).
- **Fresh projects:** Strictly `PG-RWS-03` `held_out_test` (`16` unseen projects, unseen templates, `strip_gold()` enforced).

### 4.2 Exp A (`48`-Root Fresh Gate Audit) & Exp C (`16K` Cluttered Workspace Stress Probe, `~14,160` Tokens)

| Eval / Arm | Gate Accepted | Dropped Invalid | Dropped Unauth | Verified Exact Packet | Retrieval Exact (`22` / `6`) | Explicit Abstention (`16` / `4`) | Coord `p50 / p95` (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exp A (`48` roots):** `aleph_sft` | `27/48` (`56.2%`) | `14` | `7` | `9/48` (`18.8%`) | `7/22` (`31.8%`) | `0/16` (`0.0%`) | `358.2 / 983.6` |
| **Exp A (`48` roots):** `aleph_rlvr_v2` | `34/48` (`70.8%`) | `5` | `9` | `10/48` (`20.8%`) | `8/22` (`36.4%`) | `0/16` (`0.0%`) | `318.9 / 804.3` |
| **Exp C (`12` @ `14.1K` tok):** `aleph_sft` | **`0/12` (`0.0%`)** | `6` | `6` | **`0/12` (`0.0%`)** | `0/6` | `0/4` | `2167.4 / 2809.3` |
| **Exp C (`12` @ `14.1K` tok):** `aleph_rlvr_v2` | **`0/12` (`0.0%`)** | `7` | `5` | **`0/12` (`0.0%`)** | `0/6` | `0/4` | `1997.7 / 2330.8` |

*(Paired Exp A `v2` vs. `SFT`: gate acceptance `b_wins=9, a_wins=2, p=0.0654`; verified exact packets `b_wins=2, a_wins=1, p=1.0`; retrieval `b_wins=1, a_wins=0, p=1.0`; abstention `0/0`. Per-family Exp A exact [`SFT` vs. `v2`]: `stale_record_trap 4/8 vs 4/8`, `scope_reversal 3/8 vs 4/8`, `exact_turn_reopen 2/8 vs 2/8`, `bounded_worker_slice 0/8 vs 0/8`, `equal_authority_conflict 0/8 vs 0/8`, `missing_rights_abstain 0/8 vs 0/8` [note: on `missing_rights_abstain`, `SFT` `7/8` and `v2` `8/8` emitted empty `ranked_evidence_ids: []` passing the Rust gate, but left `recommended_module: "rules"` instead of `"abstain"`]. On Exp C `~14.1K`, `5–6/12` packets failed by hallucinating `project_id` into `ranked_evidence_ids` and `6–7/12` failed JSON parsing.)*

### 4.3 Exp B (Live Multi-Turn Async Overlap, `12` Fresh Projects × `3` Turns = `36` Turns, `24` Overlapped incl. `4` Stale Traps)

| Arm | All-36 Pass | Non-Mut Overlapped (`20`) | Verified Tasks/Hr | FG `p50 / p95` (s) | Arrived On-Time | Max FG Wait (ms) | Gate Accepted (`20`) | Verified Exact Pkt (`20`) | Stale Traps Dropped (`4`) | Unauth/Stale Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inky_no_coord` | `27/36` (`75.0%`) | `16/20` | `631.8` | `4.24 / 5.20` | `—` | `0.000` | `—` | `—` | `—` | `0` |
| **`cheap_rules`** *(deterministic)* | **`29/36` (`80.6%`)** | **`18/20`** | `648.6` | `4.34 / 5.64` | `—` | `0.000` | `—` | `—` | `—` | `0` |
| `async_aleph_sft` | `28/36` (`77.8%`) | `17/20` | `657.4` | `4.18 / 5.25` | `24/24` | `0.040` | `10/20` | `1/20` | **`4/4`** | **`0`** |
| `async_aleph_rlvr_v2` | `28/36` (`77.8%`) | `17/20` | `678.5` | `4.23 / 4.98` | `24/24` | `0.017` | `11/20` | `1/20` | **`4/4`** | **`0`** |

- **Paired overlap outcome:** `v2` vs. `SFT` is an exact **`0/0` tie (`p = 1.0`)** on both foreground verified passes (`17/20` each, `28/36` overall) and verified exact packets delivered on-time (`1/20` each). Both arms gained `+1` overlapped pass over `inky_no_coord` (`17/20` vs. `16/20`, `p = 1.0`) while remaining behind deterministic `cheap_rules` (`18/20`).
- **Takeaway:** The async zero-wait Pocket Goblin Rust gate works cleanly (`100%` on-time arrival, `<= 0.04 ms` wait, `4/4` stale drops, `0` unsafe acceptances), **but frozen `RLVR v2` does not beat `SFT` (or `cheap_rules`) as a workspace coordinator** and fails completely at `~14.1K` cluttered workspace curation (`0/12`). Keep `nrlm_rlvr_v2_on_abf16k` banked strictly as a **`nano-rlm` tool-use specialist**, keep **async coordinator OFF by default**, and target future coordinator SFT/RL directly at explicit `"abstain"` signaling + multi-hop `[ptr, tgt]` ranking + `12K–16K` cluttered workspace snapshots.

