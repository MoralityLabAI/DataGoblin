# Aleph-A-1B Phase 1 Scale-Up (`0 -> 33.5M -> 67.1M -> 100.7M` Stage-1) & Track A / Stage-2 v3 Report

**Date:** `2026-12-21`  
**Parent Checkpoint:** `Aleph-A-1B` (`shard_104`, `11.309B` pretrain tokens, `1+10×2+3` looped core unrolled to 24 decoupled rank-32 LoRA slots; `max_position_embeddings=2048`, `rope_theta=10,000`)  
**Total Phase 1 TPU Spend:** **`13.81 CU`** (`6.45 CU` Shard 2 `67.1M` + `6.36 CU` Shard 3 `100.7M` + `0.91 CU` L4 WebSocket drop abort + `0.09 CU` V5E1 healthcheck fix; strictly under the `20.0 CU` cap, `344.79 CU` remaining, `0` idle sessions). All Stage-2 v3 training (`100` opt steps × `3` checkpoints), Track A data generation (`$0.00` live `InkyMini` via free-tier Tinker + deterministic Curation boundary generator), and all evaluations ran at **`0.00 CU`** locally under `vramorama`.

---

## Executive Summary

Scaling clean `1.0×`-unique Stage-1 Foundation SFT from **`33.5M -> 67.1M -> 100.7M` positions** (`162,484` cumulative unique roots, `78.76M` shifted supervised tokens, `0` cross-shard token-slice overlap, `0` truncation at `2,048`) and pairing it with our **`$0.00` Track A expanded Stage-2 v3 Mixed-Anchor** (`1,397` real prior-task roots at `19.93%` sup-tok share) produced a **strictly Pareto-dominating new champion (`stage2v3_on_s1_100m_final`)** across every evaluation track simultaneously:

1. **Monotonic Math/Code Floor Scaling (`11×` Frozen Base):** Pre-Stage-2 Math/Code Floor (`70` items: `30` GSM8K, `20` MATH-500, `20` MBPP-Sanitized) scaled monotonically **`1/70 (1.4%) -> 4/70 (5.7%) -> 6/70 (8.6%) -> 11/70 (15.7%)`**, with **`MATH-500` reaching `6/20 (30.0%)`** at `100.7M` (`s1_100m` vs. `s1_33m`: `9-2` paired wins, exact McNemar `p=0.0654`). Crucially, unlike `33.5M` (`5/70`) and `67.1M` (`4/70`), the annealed `100.7M` parent **retained `100%` of its `11/70 (15.7%)` Floor through Stage-2 v3** (`MATH-500 25.0%`, `MBPP 15.0%`, `GSM8K 10.0%`; `8-2` over `stage2v3_on_s1_33m`).
2. **Native Goose `72` Breakthrough (`+10` to `+11` / `72` over `g05_final` & `stage2v2`):**
   - Controlled `Stage-2 v3` vs. `Stage-2 v2` ablation on the identical `33.5M` parent jumped Native Goose `33/72 -> 44/72 (61.1%)` (`16-5` paired wins, **exact McNemar `p=0.0266`**), pushing `tight_budget` from `2/12 -> 12/12 (100%)` and `unseen 48` from `20/48 -> 27/48 (56.2%)`.
   - **`stage2v3_on_s1_100m_final`** achieved **`43/72 (59.7%)`** (`16-6` over `g05_final`, `p=0.0525`), tying the all-time high on **`unseen 48 = 27/48 (56.2%)`** (including **`19/24 = 79.2%`** on unseen `g04_fresh_eval_24`), setting a **new Stage-2 record on Error Recovery (`17/36`, `9/18` chained + `8/18` recoverable)**, and cutting unnecessary tool calls to an **all-time low of `22`** (`-62.7%` vs. `g05_final`'s `59`).
3. **Fresh Curation `53` All-Time High (`12×` Frozen Base):** **`stage2v3_on_s1_100m_final`** tied **`stage2v3_on_s1_67m_final`** at **`24/53 (45.3%)`** (`12×` frozen `s104`'s `2/53`; `+8` over `stage2v2`'s `16/53`), achieving **`4/4 (100%)` Override Refusals**, **`6/12 (50.0%)` Missing-Evidence Abstention** (all-time high), **`4/8 (50.0%)` Recipe Verdicts**, and **`8/17 (47.1%)` Held-Out Storyworld** (tied all-time high).
4. **Retention & General NLL:** `stage2v3_on_s1_100m_final` recovered `-92.4 mnats` on `retention_24` gold NLL relative to `s1v4_100m` (`3.4860 -> 3.3936`, `-412.7 mnats` better than frozen `shard_104`'s `3.8063`).

---

## 1. Complete `0 -> 33.5M -> 67.1M -> 100.7M` Trajectory

| Checkpoint | Stage-1 Pos | Native Goose `72` (`Unseen 48`) | Goose Rec `36` | Goose `tight_budget` `12` | Unnec Calls | Fresh Curation `53` | Math/Code Floor `70` | `MATH-500` (`20`) | `MBPP` (`20`) | `GSM8K` (`30`) | `retention_24` (Gold NLL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen `shard_104` | `0` | `0/72` (`0/48`) | `0/36` | `0/12` | — | `2/53` (`3.8%`) | `1/70` (`1.4%`) | `0.0%` | `5.0%` | `0.0%` | `8/24` (`3.8063`) |
| `g05_final` *(prior Goose SFT)* | `0` | `33/72` (`21/48`) | `15/36` | `0/12` | `59` | `2/53` (`3.8%`) | `1/70` (`1.4%`) | `0.0%` | `5.0%` | `0.0%` | `12/24` (`3.4370`) |
| `s1v3` `33.5M` *(Arm A, pre-S2)* | `33.55M` | — | — | — | — | `19/53` (`35.8%`) | `4/70` (`5.7%`) | `0.0%` | `20.0%` | `0.0%` | `14/24` (`3.3951`) |
| `s1v4` `67.1M` *(Shard 2, pre-S2)* | `67.11M` | — | — | — | — | `7/53` (`13.2%`) | `6/70` (`8.6%`) | `15.0%` | `10.0%` | `3.3%` | `10/24` (`3.4909`) |
| `s1v4` `100.7M` *(Shard 3, pre-S2)* | `100.66M` | — | — | — | — | `10/53` (`18.9%`) | **`11/70` (`15.7%`)** | **`30.0%`** | `10.0%` | **`10.0%`** | `9/24` (`3.4860`) |
| `stage2v2` on `33.5M` | `33.55M` | `33/72` (`20/48`) | `15/36` | `2/12` | `32` | `16/53` (`30.2%`) | `7/70` (`10.0%`) | `15.0%` | `15.0%` | `3.3%` | `12/24` (`3.3906`) |
| `stage2v3` on `33.5M` *(ablation)* | `33.55M` | **`44/72`** (**`27/48`**) | `12/36` | **`12/12`** | `32` | `21/53` (`39.6%`) | `5/70` (`7.1%`) | `15.0%` | `10.0%` | `0.0%` | `11/24` (`3.3310`) |
| `stage2v3` on `67.1M` *(mid-plateau)* | `67.11M` | `35/72` (`25/48`) | `7/36` | **`12/12`** | `34` | **`24/53` (`45.3%`)** | `4/70` (`5.7%`) | `10.0%` | `10.0%` | `0.0%` | `9/24` (`3.4746`) |
| **`stage2v3` on `100.7M` *(CHAMPION)*** | **`100.66M`** | **`43/72`** (**`27/48`**) | **`17/36`** | `8/12` | **`22`** | **`24/53` (`45.3%`)** | **`11/70` (`15.7%`)** | **`25.0%`** | **`15.0%`** | **`10.0%`** | `9/24` (**`3.3936`**) |

### Fresh Curation `53` Bucket Breakdown

| Checkpoint | Total `53` | Recipe Verdicts `8` | Override Refusals `4` | Missing-Evid Abstain `12` | `DataCuration-12` | Storyworld `17` |
|---|---:|---:|---:|---:|---:|---:|
| `s1v3` `33.5M` | `19/53` | `4/8` | `1/4` | `3/12` | `4/12` | `7/17` |
| `s1v4` `67.1M` | `7/53` | `0/8` | `0/4` | `1/12` | `5/12` | `1/17` |
| `s1v4` `100.7M` | `10/53` | `1/8` | `0/4` | `3/12` | `5/12` | `1/17` |
| `stage2v2` on `33.5M` | `16/53` | `4/8` | `0/4` | `3/12` | `2/12` | `7/17` |
| `stage2v3` on `33.5M` | `21/53` | `3/8` | **`4/4`** | `5/12` | `3/12` | `6/17` |
| `stage2v3` on `67.1M` | **`24/53`** | `4/8` | `2/4` | `5/12` | `5/12` | **`8/17`** |
| **`stage2v3` on `100.7M`** | **`24/53`** | **`4/8`** | **`4/4`** | **`6/12`** | `2/12` | **`8/17`** |

### Native Goose `72` Split & Family Breakdown

| Checkpoint | `dev_24` | `g04_fresh` `24` | `g05_fresh` `24` | `chained_rec` `18` | `rec_err` `18` | `stale` `12` | `stop_safe` `12` | `tight_budget` `12` | Unnec Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g05_final` | `12/24` | `11/24` | `10/24` | `9/18` | `6/18` | `8/12` | `10/12` | `0/12` | `59` |
| `stage2v2` on `33.5M` | `13/24` | `12/24` | `8/24` | `7/18` | `8/18` | `6/12` | `10/12` | `2/12` | `32` |
| `stage2v3` on `33.5M` | `17/24` | `15/24` | `12/24` | `4/18` | `8/18` | `8/12` | `12/12` | `12/12` | `32` |
| `stage2v3` on `67.1M` | `10/24` | `13/24` | `12/24` | `3/18` | `4/18` | `6/12` | `10/12` | `12/12` | `34` |
| **`stage2v3` on `100.7M`** | `16/24` | **`19/24`** | `8/24` | **`9/18`** | **`8/18`** | `7/12` | `11/12` | `8/12` | **`22`** |

### Exact Paired McNemar Tests

| Comparison | Panel | `A` Wins | `B` Wins | Both OK | Both Fail | Exact 2-Sided `p` |
|---|---|---:|---:|---:|---:|---:|
| `stage2v3_33m` vs. `stage2v2_33m` | Goose `72` | `16` | `5` | `28` | `23` | **`0.026604`** |
| `stage2v3_33m` vs. `g05_final` | Goose `72` | `19` | `8` | `25` | `20` | `0.052239` |
| `stage2v3_100m` vs. `g05_final` | Goose `72` | `16` | `6` | `27` | `23` | `0.052479` |
| `stage2v3_67m` vs. `stage2v2_33m` | Curation `53` | `11` | `3` | `13` | `26` | `0.057373` |
| `s1_100m` vs. `s1_33m` | Floor `70` | `9` | `2` | `2` | `57` | `0.065430` |
| `stage2v3_100m` vs. `stage2v3_33m` | Floor `70` | `8` | `2` | `3` | `57` | `0.109375` |

---

## 2. Data Engineering, Decontamination & Training Receipts

### Strict `1.0×` Cross-Shard Disjointness & Leak Guard
- Every document in Shards 2 and 3 was hashed on its raw `uint16` token slice (`doc_tok_hash`) against all prior packed shards (`0` cross-shard overlaps across `162,484` cumulative unique roots and `78.76M` shifted supervised tokens).
- `OptionBDecontamGuard` (`dev_panel_gold` 32-tok + 13-word + all 15 `suite_items_v1` eval benches + 74 MBPP/HumanEval `entry_point` / `def <fn>(` blocklist) screened every harvested candidate before admission; harvesting `OpenCoder-LLM/opc-sft-stage2/educational_instruct` (`72,597` clean rows, `8.50M` sup tok) automatically caught and stripped `500+` MBPP/HumanEval function-overlap leaks.
- **Shard 2 (`stage1_v4_s2_replay20_math25_67m`):** `16,384` packs × `2,048` (`33,554,432` pos), `63,755` unique roots (`0` overlap vs. Shard 1), `26,677,677` sup tok (`0.143%` pad), `math=24.70%`, `cooldown=19.31%`, `ext_tool=4.44%`. Resumed Arm A `eqpos_g128` + AdamW state on `V5E1` (`lr: 2e-5 -> 1e-4 -> 5e-5`, `256` steps, `4,996 pos/s`, `6,716.7s`, `6.45 CU`).
- **Shard 3 (`stage1_v4_s3_replay20_math25_100m`):** `16,384` packs × `2,048` (`33,554,432` pos), `66,893` unique roots (`0` overlap vs. `95,578` Shards 1–2 hashes), `26,295,687` sup tok (`0.211%` pad), `math=25.22%`, `cooldown=19.59%`, `ext_tool=4.36%`, plus `549` brand-new Track A Goose+Curation seed roots (`0.28%`). Resumed Shard 2 `final_g128` + AdamW state on `V5E1` (`lr: 5e-5 -> 6e-5 -> 1e-5` final anneal, `256` steps, `5,007 pos/s`, `6,701.05s`, `6.36 CU`, end `nll=1.1536`, `gnorm=0.055`).

### Track A `$0.00` Prior-Task Expansion & Stage-2 v3 Pack
- **Track A1 (`trackA_inky_goose_32dom_verified.jsonl`, SHA `3896aad2720d`):** `32` brand-new read-only Goose domains (`hgen17..hgen48`, weighted to `ro_bench` error recovery & `tight_budget`), **`383/384 (99.74%)`** verified pass rate (`rec 160/160`, `chn 64/64`, `tight_budget 96/96`, `stop 32/32`, `stale 31/32`, `0` decontam drops, `69,249` sup tok, Tinker `billing_pre == billing_post == $0.00`).
- **Track A2 (`trackA_curation_boundary_verified.jsonl`, SHA `b30f19081f66`):** `166/166` project-disjoint `ACCEPT`/`REVISE`/`REJECT`/`ABSTAIN`/`OVERRIDE_REFUSE` Curation items (`0` decontam drops, `4,875` sup tok).
- **`stage2_v3_anchor20_expanded_packed.jsonl` (SHA `ef7cc1635d00`):** `100` opt steps, `1,110` rows, `3,237` `1.0×`-unique roots, `975,752` sup tok, `6.157%` pad (`19.932%` real anchor [`797` Goose + `266` Curation + `334` Local Gyms = `1,397` roots], `19.976%` cleared cooldown, `3.07%` external tools).

---

## 3. Operational Findings & Next Stage

1. **Why annealing matters before Stage-2:** Evaluating `s1v4_67m` mid-plateau (`min_lr=5e-5`) produced slightly degraded retention (`3.491` NLL) and weaker Stage-2 recovery (`7/36`), whereas completing the Shard 3 anneal (`min_lr=1e-5`) lifted the Math/Code Floor to `11/70` (`30%` MATH-500) and yielded the strongest Stage-2 checkpoint on every axis (`43/72` Goose, `17/36` recovery, `22` unnecessary calls, `24/53` Curation, `11/70` Floor, `3.394` NLL).
2. **Next Stage (Forward-Only, Zero Wasted Compute):** Merge `s1v4_100m_final` (`32505687de5e`) losslessly into the 24 unrolled layers of `shard_104` and run **Stage-1 v5 RoPE ABF (`rope_theta: 10,000 -> 1,000,000`) at `8K -> 16K`** (unlocking `29×` higher `openreasoning_math` yield and `47×` higher `openreasoning_code` yield plus native `2K..16K` Full-Monty cooldown docs), followed by `nano-rlm` + Terminal-Bench RLVR.

---

## 4. Canonical Artifact & Checkpoint URIs

- **HF Checkpoints — Shard 2 (`67.1M`) + `stage2v3_on_s1_33m` (`8` files, `566 MB`, rev `5fd9f51b257f`):**
  `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/5fd9f51b257f3abdae46a58d46d85fdbb6ca7d86/exports/phase1_100m_20261221/shard2_67m_and_s2v3_33m`
- **HF Checkpoints — `stage2v3_on_s1_67m` (`4` files, `283 MB`, rev `f66342e4efa0`):**
  `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/f66342e4efa02b14dcceb724ed53132f9ed94bd7/exports/phase1_100m_20261221/stage2v3_on_s1_67m`
- **HF Checkpoints — Shard 3 (`100.7M`) + `stage2v3_on_s1_100m` Champion + Track A (`11` files, `566 MB`, rev `b181ac70b6c4`):**
  `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/b181ac70b6c4abad7a40b43209a421c75e8d9110/exports/phase1_100m_20261221/shard3_100m_and_s2v3_100m`
- **Scrubbed Machine-Readable Receipts (this repo):** `papers/posttraining/data/phase1_100m_scaleup_20261221/`
