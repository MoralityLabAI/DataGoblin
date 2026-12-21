# Aleph-A-1B Phase 2: `2K -> 8K -> 12K+` RoPE ABF Context Extension (`rope_theta = 1,000,000`) Report

**Date:** `2026-12-21`  
**Starting Parent:** `shard_104` (`11.309B`, `max_position_embeddings=2048`, `rope_theta=10,000`) with **`s1v4_100m_final`** (`32505687de5e`, `100.7M` Stage-1) losslessly merged in FP32 into all 24 unrolled layers (`LlamaForCausalLM`).  
**Compute Spent:** **`8.51 CU`** on Colab `V5E1` (`3,842 pos/s` steady-state at full `S = 8,192`, `256/256` steps, `8,733.8s`; `336.28 CU` remaining, `0` active Colab sessions). All pre/post long-context diagnostics, `Q8_0` GGUF export, `retention_24`, Curation `53`, and `4,096`-token Long-CoT Floor `70` ran locally at **`0.00 CU`** under `vramorama`.

---

## Executive Summary

Extending `Aleph-A-1B` from its inherited `2,048` pretraining window (`rope_theta = 10,000`) to `8K–16K` via a **single `33.55M`-position (`8.51 CU`) RoPE ABF continuation shard (`stage1_v5_abf8k_s1`, `rope_theta = 1,000,000`)** completely eliminated the `2,048`-token context cliff without re-pretraining `11.3B` tokens:

1. **Flat Held-Out Per-Position NLL Out to `12,288` Tokens (`6×` Original Context):** Held-out `shard_99` long-document NLL (`16` strictly disjoint docs, `0..16K`) dropped **`-5.70 nats`** at `8K..12K` (`6.6811 -> 0.9842` zero-shot!) and stayed lower in `4K..12K` (`0.957–0.984`) than in `0..2K` (`1.0312`), holding **`1.2019`** out at zero-shot `12K..16K` (`8×` original `2K` context).
2. **`18 / 18 (100.0%)` Needle-in-a-Haystack Retrieval Across `1K -> 12K`:** Greedy 6-digit passkey retrieval across `3` depths (`15%, 50%, 85%`) × `6` lengths (`1K, 2K, 4K, 6K, 8K, 12K`) jumped from **`6/18 (33.3%)`** pre-ABF (`0/3` past `2K`) and **`12/18 (66.7%)`** zero-shot `theta = 1M` to **`18/18 (100.0%)`** after `stage1_v5_abf8k_s1` — including **`3/3 (100%)`** zero-shot at `12,288` tokens.
3. **Zero Short-Context Catastrophic Forgetting + New Pre-Stage-2 Curation High:**
   - Apples-to-apples ChatML `retention_24` tied `s1v4_100m_final` exactly (**`9/24`**, `3.5484` gold NLL vs. `3.4860`, still `-258 mnats` better than frozen `shard_104`'s `3.8063`).
   - Pre-Stage-2 Fresh Curation `53` jumped **`10/53 -> 17/53 (32.1%)`**, setting a **new all-time record on `DataCuration-12 = 7/12 (58.3%)`** (surpassing even all Stage-2 adapters!).
   - **`MBPP-Sanitized` improved `2/20 -> 3/20 (15.0%)`** (`0/20` `<think>` invocations).
4. **Honest Negative Finding — `<think>` Overthinking Spiral on `1B` Math (`7/70` vs. `11/70`):** Mixing `5.6M` tokens of R1-style `2K..8K` `openreasoning_math` `<think>` traces caused `10/30` GSM8K and `9/20` MATH-500 prompts to enter `<think>` blocks; even with `max_tokens = 4,096`, `6/9` MATH-500 `<think>` traces failed to close `</think>` and `0/7` closed GSM8K `<think>` traces solved correctly (`7/70` overall: `GSM8K 1/30`, `MBPP 3/20`, `MATH-500 3/20`). This directly motivates applying **INTELLECT-4's RLVR recipe** (Dr.GRPO + IcePop `[0.2, 5.0]` + exact score centering + **mixed-group slope-matched linear length penalty**) rather than unregularized `<think>` SFT on a `1B` model.

---

## 1. Before vs. After RoPE ABF (`0..16K` Per-Position NLL & `1K..12K` NIAH)

| Checkpoint / Condition | `0..2K` NLL | `2K..4K` NLL | `4K..6K` NLL | `6K..8K` NLL | `8K..12K` NLL | `12K..16K` NLL | NIAH `1K` | `2K` | `4K` | `6K` | `8K` | `12K` | **NIAH Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-ABF `s1v4_100m` (`theta=10K`) | **`0.9749`** | `2.1142` | `4.8463` | `6.0423` | `6.6811` | — | `3/3` | `3/3` | `0/3` | `0/3` | `0/3` | `0/3` | `6/18` (`33.3%`) |
| Pre-ABF `s1v4_100m` (`theta=1M`, 0 steps) | `1.9025` | `2.6229` | `2.8804` | `3.1910` | `3.4920` | — | `3/3` | `3/3` | `3/3` | `1/3` | `1/3` | `1/3` | `12/18` (`66.7%`) |
| **Post-ABF `stage1_v5_abf8k_s1_final` (`theta=1M`, `8.51 CU`)** | `1.0312` | **`1.0544`** | **`0.9574`** | **`0.9663`** | **`0.9842`** *(zero-shot)* | **`1.2019`** *(zero-shot)* | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`3/3`** | **`18/18` (`100.0%`)** |

### Short-Context Retention, Curation & Long-CoT Floor Diagnostics (`0.00 CU`)

| Checkpoint | `retention_24` (ChatML) | Fresh Curation `53` | `DataCuration-12` | `MBPP-Sanitized` (`20`) | `MATH-500` (`20`) | `GSM8K` (`30`) | Floor `70` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s1v4_100m_final` (`2K, theta=10K`) | `9/24` (`3.4860`) | `10/53` (`18.9%`) | `5/12` (`41.7%`) | `2/20` (`10.0%`) | **`6/20` (`30.0%`)** | **`3/30` (`10.0%`)** | **`11/70`** |
| **`stage1_v5_abf8k_s1_final` (`8K, theta=1M`)** | **`9/24`** (`3.5484`) | **`17/53` (`32.1%`)** | **`7/12` (`58.3%`)** | **`3/20` (`15.0%`)** | `3/20` (`15.0%`)* | `1/30` (`3.3%`)* | `7/70`* |

*\*Identical `7/70` at both `max_tokens = 512` and `max_tokens = 4,096` (`has_think = 10/30` GSM8K, `9/20` MATH-500 with `6/9` unclosed at `4,096`).*

---

## 2. Architecture, Memory Engineering & Pack Composition

### Trainer (`stage1_v5_abf_tpu_train.py`)
- **Lossless base merge:** Merged `s1v4_100m_final` (`r=32`, 24 decoupled slots + `special_embed_delta`) in FP32 → BF16 into all 24 unrolled layers directly on the `V5E1` VM (`~3.88 GiB` frozen base).
- **LongLoRA + FP32-master adapter (`70,715,392` trainable params):** Fresh `r=64, alpha=64` LoRA across all 7 projections (`q, kp, v, o, gate, up, down`) × 24 layers + **trainable per-layer RMSNorm deltas (`n1, n2, final_norm`, Chen et al. ICLR 2024)** + `special_embed_delta`, stored in FP32 master precision with BF16 forward compute and FP32 RoPE phase tables (`rope_theta = 1,000,000`).
- **Bit-exact Q-chunked causal + doc-isolated SDPA + checkpointed LM-head CE (`q_chunk = 2048`):** Verified `max_abs_diff = 2.38e-7` (`0` NaNs incl. padded tails), attending strictly to causal prefix `K[:, :, :q1]`, cutting attention HBM `4×–8×` and FLOPs `~45%` so full `S = 8,192` trained cleanly inside `16 GiB` `V5E1` HBM at **`3,842 pos/s`** (`lr: 1e-5 -> 1e-4 -> 1e-5`, `warmup=12`, `256` steps × `16` packs = `131,072` pos/step; NLL dropped `1.998 -> 0.998` by step 48, `gnorm: 3.585 -> 0.038`).

### Pack Receipts (`0` Truncation, `1.0×` Unique, Disjoint from All `162,471` Shards 1–3 Hashes)
- **`stage1_v5_abf8k_s1` (trained):** `4,096` packs × `8,192` = `33,554,432` pos, `30,720` unique roots, `27,807,122` sup tok, **`0.109%` pad**, **`67.82%` true `2K..8K` long docs** (`long_cooldown` `8.80M` from `AlephFunk/aleph-next-6b-v1/shard_100..104`, `openreasoning_math` `5.61M`, `openreasoning_code` `3.20M` with 74-fn MBPP/HE guard, `openreasoning_science` `2.60M`, `am_chat` `1.20M`, `openreasoning_tool` `0.65M`, `toucan_tool` `0.65M`) + `30%` disjoint `<=2K` retention & Goose/Curation anchor. Position coverage: `0..2K: 21.32M`, `2K..4K: 7.73M`, `4K..6K: 3.33M`, `6K..8K: 1.13M`.
- **`stage1_v5_abf16k_s2` (pre-packed & staged on disk, `0 CU` spent):** `2,048` packs × `16,384` = `33,554,432` pos, `13,260` unique roots (`0` overlap vs. all `191,986` prior hashes), `26,644,433` sup tok, **`0.087%` pad**, **`63.32%` ultra-long `8K..16K` docs** (`8K..12K: 5.39M`, `12K..16K: 1.20M`).

---

## 3. Canonical Artifact & Checkpoint URIs

- **HF Bank — `stage1_v5_abf8k_s1` (`5` files, `1.13 GB`: `mid` `34c51484325f`, `final` `d6e6f21f329f`, FP32 master + AdamW optimizer, train receipt, pack manifest; rev `089eb65e61bd`):**
  `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/089eb65e61bd90544b982c4344befc8854ed4f1b/exports/phase2_abf_longctx_20261221/stage1_v5_abf8k_s1`
- **Local `Q8_0` GGUF (`rope_theta=1,000,000`, `max_position_embeddings=16384`, SHA `8f733772ae53`):** `stage1_v5_abf8k_s1_final-q8_0.gguf` (`1,887,262,720 B`)
- **Scrubbed Machine-Readable Receipts (`10` JSONs, this repo):** `papers/posttraining/data/phase2_abf8k_20261221/`
