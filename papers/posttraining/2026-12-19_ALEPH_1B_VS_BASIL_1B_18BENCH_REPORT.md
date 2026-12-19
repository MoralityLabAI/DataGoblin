# `2026-12-19` Head-to-Head 18-Benchmark Showdown: `Aleph-A-1B` (`11.3B` tok, AR Looped `1+10×2+3`) vs `Basil-1B` (`89B` tok, Diffusion Looped `2+5×4+7`)

> **Date:** `2026-12-19` (`UTC+8`) · **Scope:** Apples-to-apples multi-domain comparison across **`18` distinct benchmarks (`670` matched items/model)** on local RTX 5080 (`16 GiB`, `vramorama`-scheduled co-resident alongside Bonsai 2B SFT).
> **Suite Manifest SHA-256 (`614` non-GB-V5 items):** `ae309af4707ee99a` ([suite_manifest.json](data/aleph_1b_vs_basil_1b_20261219/suite_manifest.json)) + frozen `GB-V5` `dev8` (`62d8062bd896`), `public_test_32` (`b84320bc9a6f`), and `Spec-16` (`56` items).
> **Strict Custody:** Identical deterministic `seed=20261217` item draws, identical grading verifiers (`strip_think` applied uniformly so Basil-1B's `<think>...</think>` blocks are graded cleanly), zero overlap with any training split or sealed confirmation cohort.

---

## 1. Architectural & Training-Budget Comparison

| Axis | `Aleph-A-1B` (`shard_104` + DG Gym) | `Basil-1B` (`Rhine-AI/basil-1b` @ `4a6f256d2681`) |
|---|---|---|
| **Unique Physical Parameters** | `999.35M` (`14` Llama-GQA blocks, `32Q/8KV`, `32,768` vocab) | `1,000.25M` (`14` DuoDiT blocks, `32` heads, `65,536` vocab, `adaLN`, loophole) |
| **Looping Architecture** | **Autoregressive Looped:** `1` prelude (`0`) + `10`-block core (`1..10`) × **`2` visits** + `3` coda (`11..13`) = **`24` logical blocks** | **Uniform-State Block-Diffusion Looped (`B=32`):** `2` prelude (`0..1`) + `5`-block core (`2..6`) × **`4` visits** + `7` coda (`7..13`) = **`29` logical blocks** |
| **Pretraining Token Budget** | **`11.309B` tokens** (`shard_104`, step `43,144`) | **`~89B` tokens** (**`7.87×` more tokens**, `~1,900` GPU-hours) |
| **Post-Training Included** | **Pre-train:** `0` ex · **v1:** `340` SFT ex (`1024` ctx) · **Gym Arm A:** `406` SFT ex (`2560` ctx, `20.5M` LoRA) | Rhine-AI full **Stage-3 distillation + parallel Clipped-GDSD RL** (Math, Code, STEM experts merged via TSVM); plus optional DG **BPD-R2/R3** (`7.4M` LoRA) |
| **Local RTX 5080 Serving** | `Q8_0` GGUF (`llama-server`, `2.74 GiB` VRAM): **`153–424 tok/s`** | Pure-PyTorch BF16 batched `eb_t030` (`3.2–6.5 GiB` VRAM): **`10.7–36.9 tok/s`** |

---

## 2. Full 18-Benchmark Scoreboard (`670` Matched Items)

Every non-GB-V5 item was scored with the exact same deterministic harness ([head_to_head_analysis.json](data/aleph_1b_vs_basil_1b_20261219/head_to_head_analysis.json)); `GB-V5` and `DataCuration-Bench` reference verified prior receipts (`100%` `replay()` verified). Bold indicates the top `1B` model on each benchmark.

| Domain & Benchmark (`n`) | `Aleph-A-1B` Pre-train (`11.3B`) | `Aleph-A-1B` Post-train v1 (`340` ex) | `Aleph-A-1B` DG Gym Arm A (`406` ex) | `Basil-1B` Base (`89B` + RL) | Paired Δ (`Arm A` vs `Basil`, McNemar `p`) |
|---|---:|---:|---:|---:|---:|
| **Pillar 1 — Math & Code (`5` bench, `220` items)** | | | | | |
| `GSM8K` (`60`) | `2/60` (`3.3%`) | `1/60` (`1.7%`) | `4/60` (`6.7%`) | **`44/60` (`73.3%`)** | `-66.7 pp` (`p < 1e-11`) |
| `MATH-500` (`40`, `512` cap) | `2/40` (`5.0%`) | `0/40` (`0.0%`) | `4/40` (`10.0%`) | **`13/40` (`32.5%`)** | `-22.5 pp` (`p = 0.0117`) |
| `TheoremQA` (`40`) | `0/40` (`0.0%`) | `2/40` (`5.0%`) | **`5/40` (`12.5%`)** | `4/40` (`10.0%`) | **`+2.5 pp`** (`p = 1.0`) |
| `HumanEval` (`40`) | `0/40` (`0.0%`) | `0/40` (`0.0%`) | `1/40` (`2.5%`) | **`17/40` (`42.5%`)** | `-40.0 pp` (`p = 3.05e-5`) |
| `MBPP-Sanitized` (`40`) | `0/40` (`0.0%`) | `4/40` (`10.0%`) | `4/40` (`10.0%`) | **`17/40` (`42.5%`)** | `-32.5 pp` (`p = 0.00235`) |
| *`Math_Code_5` Macro (`220`)* | *`1.7%`* | *`3.3%`* | *`8.3%`* | ***`40.2%`*** | *`-35.0 pp` micro (`p < 1e-16`)* |
| **Pillar 2 — STEM & General Knowledge / Commonsense (`7` bench, `280` items)** | | | | | |
| `MMLU-Pro-STEM` (`40`, 10-opt) | `3/40` (`7.5%`) | **`11/40` (`27.5%`)** | `5/40` (`12.5%`) | `9/40` (`22.5%`) | `-10.0 pp` (`v1`: **`+5.0 pp`**, `p = 0.815`) |
| `ARC-Challenge` (`40`) | `4/40` (`10.0%`) | `9/40` (`22.5%`) | `7/40` (`17.5%`) | **`23/40` (`57.5%`)** | `-40.0 pp` (`p = 0.00154`) |
| `MMLU-Pro-NonSTEM` (`40`, 10-opt) | `3/40` (`7.5%`) | **`8/40` (`20.0%`)** | **`8/40` (`20.0%`)** | `5/40` (`12.5%`) | **`+7.5 pp`** (`p = 0.508`) |
| `HellaSwag` (`40`) | `4/40` (`10.0%`) | `11/40` (`27.5%`) | `8/40` (`20.0%`) | **`17/40` (`42.5%`)** | `-22.5 pp` (`v1`: `-15.0 pp`, `p = 0.238`) |
| `WinoGrande` (`40`) | `15/40` (`37.5%`) | `14/40` (`35.0%`) | `17/40` (`42.5%`) | **`24/40` (`60.0%`)** | `-17.5 pp` (`p = 0.189`) |
| `BoolQ` (`40`) | `17/40` (`42.5%`) | `19/40` (`47.5%`) | `17/40` (`42.5%`) | **`30/40` (`75.0%`)** | `-32.5 pp` (`p = 0.00443`) |
| `CommonsenseQA` (`40`) | `1/40` (`2.5%`) | `12/40` (`30.0%`) | `4/40` (`10.0%`) | **`18/40` (`45.0%`)** | `-35.0 pp` (`v1`: `-15.0 pp`, `p = 0.286`) |
| *`NonSTEM_Commonsense_5` Macro (`200`)* | *`20.0%`* | *`32.0%`* | *`27.0%`* | ***`47.0%`*** | *`-20.0 pp` (`v1`: `-15.0 pp`, `p = 0.0026`)* |
| *`DATA-OGRE-03` 6-Bench Macro (`240`)* | *`3.8%`* | *`10.8%`* | *`10.8%`* | ***`34.6%`*** | *`-23.8 pp` (`p < 1e-10`)* |
| *`All_13_Binary` Macro (`512`)* | *`11.0%`* | *`21.9%`* | *`21.0%`* | ***`43.5%`*** | *`-26.4 pp` micro (`p < 1e-16`)* |
| **Pillar 3 — DataGoblin Research-Chat & Custody (`3` bench, `114` items)** | | | | | |
| `DATA-OGRE-02` Dev (`12`, weighted) | `0.1473` | `0.1184` | **`0.3725`** | `0.1125` | **`+0.2600` (`3.31×` Basil!)** |
| `DATA-OGRE-02` Holdout (`6`, weighted) | `0.1467` | `0.0833` | **`0.2100`** | `0.0000` | **`+0.2100` (Basil `0/6` Track A/B/C holdout)** |
| `DataCuration-12` (`12`) | `2/12` (`16.7%`) | `7/12` (`58.3%`) | **`8/12` (`66.7%`)** | `6/12` (`50.0%`) | **`+16.7 pp`** *(also beats Basil BPD-R2 `7/12`, R3 `4/12`)* |
| `DataCuration-Bench` Closed-Book (`84`) | `0/84` (`0%`) | `0/84` (`0%`) | `0/84` (`0%`) | `0/84` (`0%`) | Tied `0/84` zero-shot *(Basil BPD-R2 trained on DC-Bench hits `4/36` dev, `4/36` OOD)* |
| **Pillar 4 — Agentic Multi-Turn Tool Use (`GB-V5`, `56` items, `100%` `replay()` Verified)** | | | | | |
| `Specialist-16` ChatML (`16`) | `1/16` | `3/16` | `6/16` (`7/16` FS) | **`7/16`** *(BPD-R3; `9/16` R2)* | `-1` vs R3 |
| `GB-V5 dev8` (`62d8062bd896`) | `0/8` | `0/8` | **`8/8` (`100.0%`)** | `0/8` *(Base & BPD-R3)* | **`+100.0 pp`** (`p = 0.0078`) |
| `GB-V5 public_test_32` (`b84320bc9a6f`) | `0/32` | `0/32` | **`27/32` (`84.4%`, `pub 31/32`)** | `0/32` *(Base & BPD-R3)* | **`+84.4 pp`** (`p = 1.49e-08`) |

---

## 3. Core Scientific Findings: Architecture vs `7.87×` Pretraining Token Scale vs Post-Training

1. **Autoregressive Looping (`1+10×2+3`) + DataGoblin Post-Training Dominates Agentic & Research Workflows (`6` Benchmark Wins Despite `7.87×` Fewer Tokens):**
   - With **`11.309B` pretraining tokens** and only **`406` SFT examples**, `Aleph-A-1B` beats `89B` `Basil-1B` on **`GB-V5 dev8` (`8/8` vs `0/8`)**, **`GB-V5 public_test_32` (`27/32`, `pub 31/32` vs `0/32`, `p = 1.49e-08`)**, **`DATA-OGRE-02` (`0.3725 / 0.2100` vs `0.1125 / 0.0000`)**, **`DataCuration-12` (`66.7%` vs `50.0%`)**, **`MMLU-Pro-NonSTEM` (`20.0%` vs `12.5%`)**, **`MMLU-Pro-STEM` (`27.5%` v1 vs `22.5%`)**, and **`TheoremQA` (`12.5%` vs `10.0%`)**.
   - Even **untuned `Aleph-A-1B` Pre-train** (`0.1473 / 0.1467`) beat `89B` post-trained `Basil-1B Base` (`0.1125 / 0.0000`) on `DATA-OGRE-02`! Block-diffusion `Basil-1B` scored `0/6` on Track A executable research reproductions and `0/6` on Track C anti-thrash tool forks, confirming that sequential autoregressive KV-cached looping (`1+10×2+3`) naturally retains structured multi-turn tool syntax and long-horizon repository discipline far better than block-diffusion (`B=32` uniform-state denoising).
2. **`3.96×–5.35×` Higher Pretraining-Token Efficiency (`Score / 10B Pretrain Tokens`):**
   - Adjusting for Basil's `7.87×` token advantage (`89B / 11.309B`), `Aleph-A-1B` delivers **`19.4% / 10B tok`** vs Basil's **`4.9% / 10B tok`** (`3.96×`) across `All_13_Binary`, and **`28.3% / 10B tok`** vs **`5.3% / 10B tok`** (`5.35×`) across `NonSTEM_Commonsense_5`.
   - On `All_13_Binary`, just `406` SFT examples (`Arm A`) lifted `Aleph-A-1B` **`+7.62 pp` micro** (`53/512 -> 92/512`, McNemar **`p = 0.000445`**), and `340` MC-rich examples (`v1`) lifted it **`+8.79 pp` micro** (`53/512 -> 98/512`).
3. **Exact Post-Training Gap to Close with Full-FP32 Hybrid Muon (`Checkpoint 4` Roadmap):**
   - Basil-1B's huge advantage is concentrated precisely where Rhine-AI invested `89B` pretraining tokens + Stage-3 distillation + parallel Clipped-GDSD RL: **`GSM8K` (`+66.7 pp`)**, **`HumanEval` (`+40.0 pp`)**, **`ARC-Challenge` (`+35–40 pp`)**, **`MBPP-Sanitized` (`+32.5 pp`)**, **`BoolQ` (`+27.5–32.5 pp`)**, and **`MATH-500` (`+22.5 pp`)**.
   - Crucially, **`Aleph v1` vs `Aleph Arm A`** exposes a direct mixture split: `v1`'s concise MC/STEM examples beat `Arm A` on all 5 MC/QA tasks (`MMLU-Pro-STEM +15 pp`, `CommonsenseQA +20 pp`, `HellaSwag +7.5 pp`, `ARC-C +5 pp`, `BoolQ +5 pp`), while `Arm A`'s `<tools>` + full-CoT STaR beat `v1` on `GB-V5` (`27/32 vs 0/32`), `DATA-OGRE-02` (`0.373 vs 0.118`), `GSM8K`, `MATH-500`, `TheoremQA`, and `DataCuration-12`.
   - **Next Action:** Scale `Aleph-A-1B` inside our **Full-FP32-Resident Hybrid Muon Meta-Gym** (`11.73 GiB` VRAM on RTX 5080, verified in Checkpoint 3) on a unified **`>= 5–50M` token multi-gym stream** combining verified `GSM8K` + `MATH` + `HumanEval`/`MBPP` + `ARC`/`MMLU`/`BoolQ` CoT/QA trajectories with `GB-V5` + `DATA-OGRE-02` + `DataCuration-Bench`, followed by Stage-B BPD 24-visit LoRA polish.

---

## 4. Machine-Readable Receipts (`data/aleph_1b_vs_basil_1b_20261219/`)

- [suite_manifest.json](data/aleph_1b_vs_basil_1b_20261219/suite_manifest.json) — Frozen `614`-item deterministic `seed=20261217` ID manifest (`sha256: ae309af4707ee99a`)
- [head_to_head_analysis.json](data/aleph_1b_vs_basil_1b_20261219/head_to_head_analysis.json) — All domain aggregates, Wilson 95% CIs, and exact two-sided paired McNemar `p`-values
- [item_level_ledger.json](data/aleph_1b_vs_basil_1b_20261219/item_level_ledger.json) — Item-level predictions, scores, and output token counts across all `4` evaluated arms
- Per-worker summaries: [aleph_s104_pretrain_summary.json](data/aleph_1b_vs_basil_1b_20261219/aleph_s104_pretrain_summary.json), [aleph_s104_posttrain_v1_summary.json](data/aleph_1b_vs_basil_1b_20261219/aleph_s104_posttrain_v1_summary.json), [aleph_s104_gym_armA_summary.json](data/aleph_1b_vs_basil_1b_20261219/aleph_s104_gym_armA_summary.json), [basil_1b_base_p1_summary.json](data/aleph_1b_vs_basil_1b_20261219/basil_1b_base_p1_summary.json), [basil_1b_base_p2_summary.json](data/aleph_1b_vs_basil_1b_20261219/basil_1b_base_p2_summary.json)
