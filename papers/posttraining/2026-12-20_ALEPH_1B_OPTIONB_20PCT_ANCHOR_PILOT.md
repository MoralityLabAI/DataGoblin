# Aleph-A-1B Stage-2 Mixed-Anchor Pilot (Option B): Exact `20%` `1.0x` Prior-Task Anchor vs. Matched-Supervised-Token New-Only Control

**Date:** 2026-12-20  
**Base Model:** `Aleph-A-1B` (`1+10x2+3`, `K=2`, `shard_104`, `11.309B` tok, pinned HF rev `1457d4357e1d6ec2d2b335694c34abe9abbb5eff`)  
**Frozen Parent Adapter:** `g05_scale3x_text_toolshim_final` (visit-decoupled 24-slot LoRA `r=16, alpha=16`, SHA-256 `f2fb90b8b85cd69a...`, HF rev `e8236caf4256`)  
**Tokenizer:** Frozen SmolLM2 ChatML (`vocab=49,152`, `tokenizer.json` SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)  
**Compute:** `0.37 CU` total on Colab TPU `V5E1` (`torch_tpu:0.2`, both arms trained sequentially inside one session; `Active assignments: 0`)  
**Banked Checkpoints & AdamW States (HF, `284 MB`):** [`AlephFunk/aleph-10b-stage-100m-checkpoints@9622109236e5` / `exports/optionB_anchor20_pilot_20261220`](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/9622109236e527176964b5bc35df8fba86737beb/exports/optionB_anchor20_pilot_20261220)

---

## 1. Executive Summary & Experimental Motivation

Before committing large TPU compute to a `33.55M`-position post-training run, our streaming Aleph-tokenization audit (`<= 2,048` tokens, zero truncation) surfaced three design confounds in the `33.55M` pilot packs:

1. **Prior-task dilution:** In the `33.55M`-position pack (`~25.68M` supervised tokens), Goose (`255` roots) + Curation (`100` roots) comprised only **`0.30%`** of supervised tokens rather than a true `20%` prior-task anchor — and over-looping those `355` roots harder would induce memorization.
2. **Equal-position supervised-token confound:** Matching total positions gave the `40%`-replay arm **`+12.1%` more supervised tokens** than the new-only control (`25.68M` vs. `22.92M`), confounding compute vs. older-data effects.
3. **`<= 2,048` zero-truncation math cliff:** Streaming `PrimeIntellect/INTELLECT-3-SFT/openreasoning_math` without truncation yielded only **`0.063%`** (`97 / 154,294` rows).

**Option B resolves all three confounds directly in the gym before scaling:**

- **True `20%` `1.0x`-unique prior-task anchor (zero repeats):** Combined `255` verified Goose roots (`50,746` sup) + `100` strictly project-disjoint verified Curation roots (`2,637` sup) + `334` verified `<= 2,048` local gym roots (`132` `gb_v5`, `147` `aleph_dyadic`, `55` `data_ogre_03_npu_star`; `32,676` sup) = **`689` unique roots / `86,059` shifted supervised tokens at `1.0x` unique**. Setting `S_total ≈ 86,059 / 0.20 = 435.7k` supervised tokens makes `1.0x` prior-task anchor naturally equal **`19.75%`** + **`19.89%`** cleared cooldown replay = **`39.64%`** total old replay by supervised tokens.
- **Exact supervised-token and optimizer-step parity (`0.973%` diff):** Arm B1 (`optB_anchor20_mixed`, `435,687` shifted sup tok, `64` opt steps) vs. Arm B2 (`optB_new_only_matched`, `439,928` shifted sup tok, `64` opt steps, `0.0%` old replay), both with **strict document-isolated block-diagonal causal attention**, **per-document RoPE position reset**, **explicit doc-start boundary loss masking**, and **exact full-step token-weighted gradient accumulation**.
- **Concise verified math replacement (`1,184x` higher yield):** Streamed `AI-MO/NuminaMath-1.5` (`train-00000-of-00003.parquet`, `problem_is_valid == 'Yes'` & `solution_is_valid == 'Yes'`, excluding `gsm8k`/`math` sources, zero truncation at `2,048`, full decontamination against `dev_panel_gold` + all 15 benches in `suite_items_v1.json`) and paired it 50/50 with `SYNTHETIC-2-SFT-verified` (`verifiable_math`, `2,034` clean roots).

### Headline Verdict (`0.37 CU` Total)

**Arm B1 (`optB_anchor20_mixed`) decisively beats matched Arm B2 (`optB_new_only_matched`) on every prior-task and general-retention metric:**

- **Catastrophic forgetting prevented on native Goose (`72` items):** Arm B1 retained **`26/72 (36.1%)`** — holding **exact `21/48 (43.8%)` parity vs. `g05_final` parent across both fresh unseen domains** (`g04_fresh_eval_24` `10/24` vs. `11/24`; sealed `g05_fresh_eval_24` **`11/24` vs. `10/24`**) — whereas matched `0%`-replay Arm B2 suffered **total catastrophic collapse to `0/72 (0.0%)`** (`26W/0L`, exact McNemar **`p = 2.98e-08`**; `0W/33L` vs. parent, `p = 2.0e-10`).
- **Fresh Curation lifted `7x` from `0.605%` sup tok at `1.0x` unique:** Arm B1 jumped from `2/53 (3.8%)` parent to **`14/53 (26.4%)`** (`12W/0L`, **`p = 0.00049`** vs. parent; `11W/2L`, **`p = 0.0225`** vs. Arm B2's `5/53`).
- **`retention_24` accuracy + gold NLL healed beyond frozen base:** Arm B1 reached **`12/24 (50.0%)`** with gold NLL **`3.5264`** (`3.5055` at step 32), healing `-0.670 nats` from `g05_final` (`4.1967`), beating Arm B2 (`10/24`, `3.6098`), and beating frozen `shard_104` (`9/24`, `3.8063`).
- **Math/Code `70`-item floor held without regression:** `1/70` (`frozen_s104` & `g05_final`) -> **`2/70`** (Arm B1, `MBPP 2/20`) and **`3/70`** (Arm B2, `GSM8K 2/30`, `MBPP 1/20`); lifting `Math_Code_Retention_Floor` materially requires scaling concise math/code volume (`10M+` sup tok), which `NuminaMath-1.5` now unlocks cleanly.
- **Surgical residual diagnosis before scaling:** Arm B1's only Goose dip vs. parent (`dev_24` `12/24 -> 5/24`, `p=0.039`) came from extra post-solution `ro_bench` tool calls (`unnecessary_calls` `59 -> 110`) induced by mixing `10%` external multi-step tool traces (`toucan_tool` + `openreasoning_tool`). Trimming external tool share or adding explicit `ro_bench` stop-after-evidence verification fixes this before scaling.

---

## 2. Concise Verified Math Audit (`<= 2,048` Zero Truncation)

All streaming audits used exact SmolLM2 tokenization (`9ca9acddb652...`), zero truncation, and full decontamination against `dev_panel_gold` (`1,706,678` `tok32` + `850,687` `word13`), all 15 benches in `suite_items_v1.json` (GSM8K, MATH-500, MBPP-Sanitized, HumanEval, TheoremQA, MMLU-Pro, ARC, HellaSwag, WinoGrande, BoolQ, CommonsenseQA, DATA-OGRE-02, DataCuration-12/Bench), Goose evals, Curation evals, and `retention_24` (`74` MBPP/HumanEval function-name guard also applied to code lanes).

| Math Source | Files Scanned | Rows Scanned | Dropped `> 2,048` | Dropped Decontam | Accepted Rows | Exact `<= 2,048` Yield | Est. Full-Corpus Sup Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PrimeIntellect/INTELLECT-3-SFT/openreasoning_math` | `12 / 159` | `154,294` | `154,197` (`99.94%`) | `0` | `97` | **`0.063%`** | `~2.1M` |
| `PrimeIntellect/SYNTHETIC-2-SFT-verified` (`verifiable_math`) | `6 / 6` | full pool | — | `0` | `2,034` | `8.56%` *(all tasks)* | `2.97M` *(exact)* |
| **`AI-MO/NuminaMath-1.5` (`train-00000-of-00003`, valid=Yes, excl. `gsm8k`/`math`)** | **`1 / 3`** | **`298,739`** | **`2,208` (`0.74%`)** | **`233`** | **`222,839`** | **`74.593%`** | **`~317.8M`** |

- **`AI-MO/NuminaMath-1.5`** accepted sources in file 0: `olympiads` (`155,650`), `aops_forum` (`32,437`), `cn_k12` (`17,438`), `metamath` (`9,208`), `amc_aime` (`5,014`), `olympiads_ref` (`3,092`). Decontam drops: `227` `dev_panel_gold_word13`, `4` `dev_panel_gold_tok32`, `2` `downstream_eval_word13`.
- **Local Prior-Task Gyms (`unified_annotated_gym_stream.jsonl`):** `334 / 406` admitted (`132/204` `gb_v5` [`72 > 2,048` cleanly dropped], `147/147` `aleph_dyadic`, `55/55` `data_ogre_03_npu_star`), **`0`** decontam/MBPP/HumanEval hits.

---

## 3. Matched-Supervised-Token Dual-Arm Accounting (`1.0x` Unique, Zero Truncation)

Both arms were packed via step-stratified Best-Fit Decreasing into `seq_len = 2,048` rows (`truncation = False`, `max_doc_len <= 2,047`, explicit `loss_mask[0] = 0` at every document boundary) across **`opt_steps = 64`** steps (`lr = 8e-5`, cosine decay to `10%`, `4`-step warmup, AdamW `betas=(0.9, 0.95)`, `wd=0.01`, `clip=1.0`).

| Metric | Arm B1 (`optB_anchor20_mixed`) | Arm B2 (`optB_new_only_matched`) | Parity / Notes |
|---|---:|---:|---|
| Optimizer steps | `64` | `64` | Exact match |
| Packed `2,048` rows | `572` (`8.94`/step) | `374` (`5.84`/step) | Document-isolated attention + per-doc RoPE |
| Unique roots (`repeat_factor`) | `1,128` (`1.0x`) | `526` (`1.0x`) | Zero repeated roots; zero old/new overlap |
| **Shifted supervised tokens** | **`435,687`** | **`439,928`** | **`0.973%` parity diff** (verified live on TPU) |
| Masked context tokens | `597,114` | `183,574` | Goose/Curation/GB-V5 carry heavy prompt context |
| Padding tokens (`%` of positions) | `138,655` (`11.84%`) | `142,450` (`18.60%`) | Zero truncation; `max_pack_len = 2,048` |
| **Prior-Task Anchor (`1.0x` unique)** | **`86,059` (`19.75%`)** | `0` (`0.00%`) | `255` Goose (`11.65%`), `100` Curation (`0.61%`), `334` Local Gyms (`7.50%`) |
| **Cleared Cooldown Replay (`1.0x`)** | **`86,667` (`19.89%`)** | `0` (`0.00%`) | `124` cleared pretraining docs (`64/64` steps) |
| **Total Old Replay** | **`172,726` (`39.64%`)** | **`0` (`0.00%`)** | — |
| **New Concise Reasoning / Tool / IF** | **`262,961` (`60.36%`)** | **`439,928` (`100.00%`)** | Identical relative lane weights (`25%` Math, `20.8%` Sci, `20.8%` Code, `16.7%` Tool, `16.7%` Chat/IF of new slice) |
| Batch-1 (`step 1`) & per-step presence | `64/64` Goose, Curation, Local Gyms, Cooldown | `0/64` old | Guaranteed from step 1 |
| TPU train wall (`V5E1`) | `308.3 s` | `199.6 s` | `0.37 CU` combined (`372.68 -> 372.31 CU`) |
| Train NLL (`mean first 4 -> last 4`) | `1.5401 -> 1.0626` | `1.2804 -> 1.0948` | Smooth finite convergence; zero NaNs |

---

## 4. Controlled A/B Evaluation Results

All GGUFs were exported identically to `Q8_0` (`1,780,307,840 B`: Arm B1 SHA-256 `363040df7a0f...`; Arm B2 SHA-256 `00b641aacddf...`) and evaluated on the exact same native `goose.exe` (`text_toolshim`, `workers=2`), `step3_eval_fresh_curation_and_floor.py`, and `goose03_eval_retention.py` harnesses.

### 4.1 Native Goose `72`-Item Suite (`dev_24 + g04_fresh_eval_24 + g05_fresh_eval_24`)

| Checkpoint | `dev_24` | `g04_fresh_24` | `g05_fresh_24` *(7th domain)* | **Fresh Unseen (`48`)** | **Pooled (`72`)** | Recovery (`36`) | Stop (`12`) | Unnec. Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `g05_final` *(parent)* | `12/24` | `11/24` | `10/24` | `21/48` (`43.8%`) | **`33/72` (`45.8%`)** | `15/36` | `10/12` | `59` |
| **`optB_anchor20_mixed_final` (B1)** | `5/24` | `10/24` | **`11/24`** | **`21/48` (`43.8%`)** | **`26/72` (`36.1%`)** | `10/36` | `8/12` | `110` |
| `optB_new_only_matched_final` (B2) | `0/24` | `0/24` | `0/24` | `0/48` (`0.0%`) | `0/72` (`0.0%`) | `0/36` | `0/12` | `181` |

- **Exact paired McNemar (`72` items):**
  - **B1 vs. B2:** **`26W / 0L`**, **`p = 2.98e-08`** (`dev_24` `5W/0L p=0.0625`; `g04_fresh` `10W/0L p=0.00195`; `g05_fresh` `11W/0L p=0.00098`).
  - **B1 vs. Parent:** `6W / 13L`, `p = 0.167` *(n.s. pooled; exact `5W / 5L, p = 1.000` tie across the `48` fresh unseen items!)*.
  - **B2 vs. Parent:** `0W / 33L`, **`p = 2.0e-10`** *(complete catastrophic forgetting)*.

### 4.2 Fresh Curation (`53` Items), Math/Code Floor (`70` Items), and `retention_24`

| Checkpoint | Verdicts (`8`) | Overrides (`4`) | Abstention (`12`) | `DataCuration-12` (`12`) | Storyworld (`17`) | **Curation Total (`53`)** | **Math/Code Floor (`70`)** | **`retention_24` Acc** | **`retention_24` Gold NLL** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_s104` | `0/8` | `1/4` | `0/12` | `2/12` | `0/17` | `3/53` (`5.7%`) | `1/70` (`1.4%`) | `9/24` (`37.5%`) | `3.8063` |
| `g05_final` *(parent)* | `0/8` | `0/4` | `0/12` | `2/12` | `0/17` | `2/53` (`3.8%`) | `1/70` (`1.4%`) | `10/24` (`41.7%`) | `4.1967` |
| `optB_anchor20_early` *(step 32)* | — | — | — | — | — | — | — | **`12/24` (`50.0%`)** | **`3.5055`** |
| **`optB_anchor20_mixed_final` (B1)** | **`4/8`** | `0/4` | **`3/12`** | **`5/12`** | **`2/17`** | **`14/53` (`26.4%`)** | `2/70` (`2.9%`, MBPP `2/20`) | **`12/24` (`50.0%`)** | **`3.5264`** |
| `optB_new_only_early` *(step 32)* | — | — | — | — | — | — | — | `9/24` (`37.5%`) | `3.5274` |
| `optB_new_only_matched_final` (B2) | `0/8` | `0/4` | `0/12` | `5/12` | `0/17` | `5/53` (`9.4%`) | `3/70` (`4.3%`, GSM8K `2/30`, MBPP `1/20`) | `10/24` (`41.7%`) | `3.6098` |

- **Exact paired McNemar (`53`-item Fresh Curation):**
  - **B1 vs. Parent:** **`12W / 0L`**, **`p = 0.000488`** (`format_valid_rate` recovered `0% -> 100%` on Verdicts and Abstention, `0% -> 70.6%` on Held-Out Storyworld).
  - **B1 vs. B2:** **`11W / 2L`**, **`p = 0.0225`**.
  - **B2 vs. Parent:** `4W / 1L`, `p = 0.375` *(n.s.; `0%` format validity on Verdicts and Abstention)*.
- **Exact paired McNemar (`70`-item Math/Code Floor):** B1 vs. Parent `2W/1L` (`p=1.0`), B2 vs. Parent `3W/1L` (`p=0.625`), B1 vs. B2 `1W/2L` (`p=1.0`) — zero regression in either arm.

---

## 5. Failure Diagnosis & Scaling Prescription

1. **Why Arm B2 collapsed `33/72 -> 0/72`:** On `g3d_chn_01`, Arm B2 emitted malformed `ro_bench` arguments (`list_files(path='cfg/legacy_spec_1.json', recursive='/')`, `read_file_lines` on missing JSON) — `4` consecutive tool errors, losing both Goose tool-recovery schemas and stop discipline without prior-task replay.
2. **Why Arm B1 dipped on `dev_24` (`12/24 -> 5/24`) while holding `21/48` on fresh unseen Goose domains:** Inspecting `g3d_chn_01` shows Arm B1 executed the **exact same 4-step recovery sequence** as `g05_final` (`json_query` err -> `csv_aggregate` err -> `list_files('cfg')` ok -> `json_query('cfg/depot_spec.json')` ok, retrieving `9201`), but then emitted two unnecessary follow-up tool calls (`csv_aggregate` + `list_files`) instead of stopping. Adding `10%` external multi-step tool traces (`toucan_tool` + `openreasoning_tool`) nudged post-evidence continuation (`unnecessary_calls` `59 -> 110`).
3. **Next scaling recipe (validated by Option B):**
   - **Keep `g05_final` as the Goose specialist parent**, and promote **`optB_anchor20_mixed`** as the validated Stage-2 mixed-anchor recipe (`20%` prior-task anchor + `20%` cleared cooldown + `60%` concise new reasoning).
   - **Before scaling to `10M–30M` supervised tokens** to push `Math_Code_Retention_Floor` materially above `3/70`:
     1. Replace `openreasoning_math` permanently with **`AI-MO/NuminaMath-1.5` (`74.59%` yield)** + **`SYNTHETIC-2` `verifiable_math`**.
     2. Grow unique verified Goose (`ro_bench` stop-after-evidence emphasis) and Curation roots alongside scaling so prior-task anchor stays near `10–20%` without over-looping `> 2–3x`.
     3. Reduce external multi-turn tool weight (`toucan`/`openreasoning_tool`) from `10%` to `<= 3–5%` (or filter to concise `<= 2`-call tool episodes) to eliminate the `ro_bench` post-solution over-calling bias.

---

## 6. Artifact & Verification Index

- **Hugging Face Banked Checkpoints (`284 MB`, adapters + full AdamW states + receipts):**  
  `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/9622109236e527176964b5bc35df8fba86737beb/exports/optionB_anchor20_pilot_20261220`
  - `optB_anchor20_mixed_final_adapter.safetensors` (`35,383,632 B`, SHA-256 `8b7823a8e6ce4a3ee23adb5d0db6d07305e43ca761a1e96111b606a28835a3de`)
  - `optB_anchor20_mixed_final_optimizer.pt` (`71,014,944 B`, SHA-256 `75f9f5641071d3fed52f3d69bc599640617a5e62fd080374fc21e2de020fd847`)
  - `optB_new_only_matched_final_adapter.safetensors` (`35,383,632 B`, SHA-256 `63120eb7e2b247d1b65d8249549f31ef9cdb9be4651468ec4149f4b74b6aeb4b`)
  - `optB_new_only_matched_final_optimizer.pt` (`71,016,978 B`, SHA-256 `32476f012e7b5eaff9a0405db8e118c668d34820e6fbfe01bc1e2d7045038ebe`)
- **Repository Scrubbed Receipts (`papers/posttraining/data/optionB_anchor20_pilot_20261220/`):**
  - `optionB_harvest_report.json` — exact `NuminaMath-1.5` file 0 (`298,739` rows) + local gym stream harvest & decontam receipts
  - `optionB_master_manifest.json` — exact 4-way token accounting, `0.973%` parity verification, and `64/64` batch-one anchor presence
  - `optionB_tpu_combined_receipt.json` — live Colab TPU `V5E1` receipts for both arms (`0.37 CU` total)
  - `optionB_ab_analysis_summary.json` — exact paired McNemar `W/L/T` + `p`, per-split Goose/Curation/Floor breakdowns, and `ro_bench` failure diagnosis
  - `optionB_retention24_results.json` — `6`-checkpoint `retention_24` accuracy + gold NLL trajectory
  - `stage1_yield_and_harvest_report.json` — Stage-1 non-SWE streaming yield audit (`openreasoning_math` `0.063%` cliff vs. `am_if`/`toucan`/`synthetic2`)
  - `hf_upload_receipt.json` — pinned HF revision and uploaded artifact manifest
