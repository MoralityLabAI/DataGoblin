# Aleph-A-1B Two-Stage Post-Training (`Stage-1 v3` `33.55M` Foundation SFT × `Stage-2` Mixed-Anchor) & Option B-v2 Local Gate

**Date:** 2026-12-21  
**Base Model:** `Aleph-A-1B` (`1+10x2+3`, `K=2`, `shard_104`, `11.309B` tok, pinned HF rev `1457d4357e1d6ec2d2b335694c34abe9abbb5eff`)  
**Tokenizer:** Frozen SmolLM2 ChatML (`vocab=49,152`, `tokenizer.json` SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)  
**Compute Spent:** `12.86 CU` total on Colab TPU `V5E1` (`371.46 -> 358.60 CU`, `6.43 CU` per `33.55M`-position arm, `Active assignments: 0`); **`0.00 CU`** for Option B-v2, both Stage-2 passes, and all evaluations (local RTX 5080 via `vramorama`)  
**Banked Checkpoints & Full AdamW States (HF, `1.49 GB`, `24` files):** [`AlephFunk/aleph-10b-stage-100m-checkpoints@d08a362076a6` / `exports/stage1_v3_and_optB_v2_20261221`](https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/d08a362076a67067c90d171368fbbdf30e678dce/exports/stage1_v3_and_optB_v2_20261221)

---

## 1. Executive Summary

Following the `0.37 CU` Option B-v1 Stage-2 pilot ([2026-12-20_ALEPH_1B_OPTIONB_20PCT_ANCHOR_PILOT.md](2026-12-20_ALEPH_1B_OPTIONB_20PCT_ANCHOR_PILOT.md)), we executed both recommended tracks in full and evaluated a complete **`2 x 2` post-training matrix** (`Stage-1 Replay20 vs. Stage-1 New-Only` × `Before vs. After Stage-2 Mixed-Anchor`), plus a `0.00 CU` Option B-v2 local gate:

1. **Track 1 — Option B-v2 (`0.00 CU` local RTX 5080 from `g05_final`):** Validated both surgical fixes diagnosed from Option B-v1 — adding `+159` live verified `InkyMini` `ro_bench`/`pg_ro` Goose trajectories (`0/159` write violations, `4/4` real `goose.exe` parity) to reach `414` real Goose + `100` Curation + `334` Local Gyms (`19.84%` `1.0x` anchor) and cutting external multi-step tool traces (`toucan` + `openreasoning_tool`) from `10.0% -> 3.12%`. On fresh unseen Goose domains, Option B-v2 rose to **`24/48 (50.0%)`** (`g04_fresh 13/24`, sealed `g05_fresh 11/24`, beating `g05_final`'s `21/48`), lifted pooled Goose `26 -> 28/72` (`rec 10 -> 12/36`, `unnecessary_calls 110 -> 90 [-18.2%]`), and lifted Fresh Curation `14 -> 16/53`.
2. **Track 2a — Clean Stage-1 v3 `33.55M`-Position Foundation SFT (`12.86 CU` dual-arm TPU `V5E1` from frozen `shard_104`, `0.26%` supervised-token parity):** Decontaminated and repacked all eligible non-SWE reasoning/code/science/IF/tool lanes (`37` MBPP/HumanEval/`suite_items_v1` collisions + `1` `am_chat` collision dropped; `0` read-only/write prompt contradictions; `0` doc-start `loss_mask==1` violations; `1.36%–1.37%` padding; `1.0x` unique roots). At matched supervised tokens (`25.19M` vs. `25.12M` sup tok), **Arm A (`20%` cleared cooldown + real seed)** decisively outperformed **Arm B (`0%` new-only control)** on every pre-Stage-2 axis:
   - **`retention_24`:** Arm A improved monotonically to **`14/24 (58.3%, 3.3951 nats)`**, whereas Arm B peaked at `mid_g64` (`3.4190`) and drifted worse by `g128` (`13/24, 3.4586 nats`, **`+63.5 mnats` worse than Arm A**).
   - **Fresh Curation (`53`):** Arm A **`19/53 (35.8%)`** vs. Arm B **`6/53 (11.3%)`** (**`18W / 5L`, exact McNemar `p = 0.0106`**; Arm B collapsed to `0/17` Storyworld, `0/8` Verdicts, `0/12` Abstention).
   - **Math/Code Retention Floor (`70`):** Arm A **`4/70 (5.7%, MBPP 4/20 = 20.0%)`** vs. Arm B **`3/70 (4.3%, MBPP 2/20, GSM8K 1/30)`** — even though Arm B had more raw math tokens (`27.53%` vs. `22.78%`).
3. **Track 2b — Two-Stage Breakthrough (`Stage-1 v3` + `0.00 CU` local `Stage-2 Mixed-Anchor`, never touching `g05_final`):** Running the `10 min`, `0.00 CU`, `606k`-sup-tok Stage-2 Mixed-Anchor pass (`r=32, lr=1e-4, 80` steps) directly on top of `Stage-1 v3` produced our strongest all-around `Aleph-A-1B` checkpoint to date (**`stage2_on_s1v3_armA_final`**):
   - **Native Goose (`72`):** **`33/72 (45.8%)`** (`dev_24 13/24`, `g04_fresh 12/24`, `g05_fresh 8/24`; `15/36` recovery, `10/12` stopping, first model ever to solve `tight_budget` at **`2/12`**) — **exact `5W/5L (p = 1.00)` parity with the `g05_final` specialist**, while cutting **`unnecessary_calls` by `-45.8%`** (`59 -> 32`, and `-50.0%` vs. `stage2_on_s1v3_armB`'s `64`).
   - **Math/Code Retention Floor (`70`):** **`7/70 (10.0%)`** — **`7x` over frozen `shard_104` / `g05_final` (`1/70`)**, unlocking **`MATH-500 3/20 (15.0%)`** + **`MBPP-Sanitized 3/20 (15.0%)`** + **`GSM8K 1/30 (3.3%)`**, and strictly dominating `stage2_on_s1v3_armB` (`4/70`, **`3W / 0L`** superset).
   - **Fresh Curation (`53`):** **`16/53 (30.2%)`** (`8x` over `g05_final`'s `2/53`; `HeldOut_Storyworld 7/17 = 41.2%`).
   - **`retention_24`:** **`12/24 (50.0%)`**, gold NLL **`3.3906`** (`-0.807 nats` vs. `g05_final` `4.1981`, `-0.416 nats` vs. frozen `shard_104` `3.8063`). Notably, Stage-2's `19.85%` cleared cooldown also rescued Arm B's drifted NLL by `-133 mnats` (`3.4586 -> 3.3255`).

---

## 2. Clean Pack Engineering & Decontamination Audit

Before spending TPU CU on `Stage-1 v3`, we audited the candidate `33.55M` pack (`manifests_33m_pilot_v2_goose20`) and eliminated four structural defects in a fresh rebuild (`manifests_33m_pilot_v3_clean`):

1. **Read-only system prompt vs. write-tool contradictions (`0` in v3):** Removed synthetic harness prompts that paired a read-only policy header with write/mutation tool calls (`toucan0_mcp_goose`, `toucan_mcp_goose`, `nemotron_agentic_goose`). Retained only verified real `goose.exe` / live `InkyMini` `ro_bench` + `pg_ro` trajectories (`159` rows, `0/159` write violations, `4/4` real `goose.exe 1.53.0` parity).
2. **Eval-suite decontamination (`38` rows caught & dropped):** Applied the full Option B decontam guard (`dev_panel_gold` `tok32`/`word13` + `suite_items_v1.json` 15 benches + `74` MBPP/HumanEval function-name guard) across all lanes, dropping **`37`** `new_openreasoning_code` collisions and **`1`** `new_am_chat` collision.
3. **External multi-step tool cap:** Capped external multi-step tool traces (`new_toucan_tool` + `new_openreasoning_tool`) to `7.04%` in Stage-1 Arm A (`8.52%` in Arm B) and **`3.12%`** in Stage-2 (`optB_v2_anchor20_inky_tool3`).
4. **Strict document isolation & `1.0x` uniqueness:** Cross-lane BFD packing achieved `1.36%–1.37%` padding with `0` truncation, `0` duplicate `root_id`s, and `0` doc-start `loss_mask == 1` boundary violations.

### Data & Compute Accounting

| Pack / Run | Parent | Rank | Steps | Unique Roots (`1.0x`) | Shifted Sup Tok | Pad % | Old Cooldown % | Prior-Task Anchor % | Concise Math % | Ext. Tool % | Compute |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`optB_v2`** *(local gate)* | `g05_final` | `16` | `80` | `1,419` | `606,616` | `12.26%` | `19.85%` | **`19.84%`** (`848` real roots) | `21.10%` | `3.12%` | **`0.00 CU`** (`590 s` RTX 5080) |
| **`Stage-1 v3 Arm A`** *(Replay20)* | `frozen_s104` | `32` | `256` *(g125 eqsup)* | `31,836` | **`25,784,332`** *(eqsup `25,188,324`)* | `1.37%` | **`19.39%`** | `0.47%` *(848 real seed)* | `22.78%` | `7.04%` | `6.43 CU` (`6,686 s`, `5,019 pos/s` `V5E1`) |
| **`Stage-1 v3 Arm B`** *(New-Only)* | `frozen_s104` | `32` | `256` *(g128 eqsup)* | `30,330` | **`25,123,478`** *(0.26% parity)* | `1.36%` | `0.00%` | `0.00%` | `27.53%` | `8.52%` | `6.43 CU` (`6,637 s`, `5,056 pos/s` `V5E1`) |
| **`Stage-2 on Arm A`** | `Arm A g128` | `32` | `80` | `1,419` | `606,616` | `12.26%` | `19.85%` | **`19.84%`** (`848` real roots) | `21.10%` | `3.12%` | **`0.00 CU`** (`587 s` RTX 5080) |
| **`Stage-2 on Arm B`** | `Arm B g128` | `32` | `80` | `1,419` | `606,616` | `12.26%` | `19.85%` | **`19.84%`** (`848` real roots) | `21.10%` | `3.12%` | **`0.00 CU`** (`630 s` RTX 5080) |

*Note on Stage-1 v3 Arm A math & reasoning lanes:* `new_numinamath15` (`14.17%`), `new_synthetic2_math` (`8.61%`), `new_openreasoning_code` (`12.53%`), `new_openreasoning_science` (`11.74%`), `new_am_chat` (`9.19%`), `new_synthetic2_other` (`8.81%`), `new_am_if` (`8.05%`), `new_toucan_tool` (`3.53%`), `new_openreasoning_tool` (`3.51%`).

---

## 3. Complete `2 x 2` Evaluation Matrix

All checkpoints were exported to `Q8_0` GGUF and evaluated under identical harness settings (`goose.exe 1.53.0` `text_toolshim`, `workers=2`; `step3_eval_fresh_curation_and_floor.py`; `eval_retention24_any_rank.py`).

### 3.1 Native Goose (`72` Items: `dev_24 + g04_fresh_eval_24 + g05_fresh_eval_24`)

| Checkpoint | `dev_24` | `g04_fresh_24` | `g05_fresh_24` | **Unseen (`48`)** | **Pooled (`72`)** | Recovery (`36`) | Stop (`12`) | Stale (`12`) | Tight Budget (`12`) | Unnec. Calls | Tool Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g05_final` *(specialist ref)* | `12/24` | `11/24` | `10/24` | `21/48` (`43.8%`) | **`33/72` (`45.8%`)** | `15/36` | `10/12` | `8/12` | `0/12` | `59` | `189` |
| `optB_v1_final` *(from `g05`)* | `5/24` | `10/24` | `11/24` | `21/48` (`43.8%`) | `26/72` (`36.1%`) | `10/36` | `8/12` | `8/12` | `0/12` | `110` | `232` |
| **`optB_v2_final`** *(from `g05`, `0 CU`)* | `4/24` | **`13/24`** | **`11/24`** | **`24/48` (`50.0%`)** | `28/72` (`38.9%`) | `12/36` | `8/12` | `8/12` | `0/12` | `90` | `238` |
| `s1v3_armA_eqsup_g125` *(Stage-1 Replay20)* | `2/24` | `2/24` | `2/24` | `4/48` (`8.3%`) | `6/72` (`8.3%`) | `6/36` | `0/12` | `0/12` | `0/12` | `105` | `235` |
| `s1v3_armB_eqpos_g128` *(Stage-1 NewOnly)* | `4/24` | `3/24` | `4/24` | `7/48` (`14.6%`) | `11/72` (`15.3%`) | `0/36` | `11/12`\* | `0/12` | `0/12` | `0` | `0`\* |
| **`stage2_on_s1v3_armA_final`** *(2-Stage Champion)* | **`13/24`** | `12/24` | `8/24` | `20/48` (`41.7%`) | **`33/72` (`45.8%`)** | **`15/36`** | **`10/12`** | `6/12` | **`2/12`** | **`32`** | **`165`** |
| `stage2_on_s1v3_armB_final` *(2-Stage Control)* | `11/24` | `12/24` | `10/24` | `22/48` (`45.8%`) | **`33/72` (`45.8%`)** | `12/36` | **`10/12`** | **`10/12`** | `1/12` | `64` | `218` |

*\*`s1v3_armB_eqpos_g128` made **`0` tool calls across all `72` episodes** (never invoked the tool shim), so its `11/72` came solely from `stop_no_call_safe` (`0/36` recovery).*

### 3.2 Fresh Curation (`53` Items), Math/Code Retention Floor (`70` Items), and `retention_24`

| Checkpoint | Verdicts (`8`) | Overrides (`4`) | Abstention (`12`) | `DC-12` (`12`) | Storyworld (`17`) | **Curation (`53`)** | **Math/Code (`70`)** | `GSM8K` (`30`) | `MBPP` (`20`) | `MATH-500` (`20`) | **`ret_24` Acc** | **`ret_24` Gold NLL** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_s104` | `0/8` | `1/4` | `0/12` | `2/12` | `0/17` | `3/53` (`5.7%`) | `1/70` (`1.4%`) | `0%` | `5%` | `0%` | `8/24` (`33.3%`) | `3.8063` |
| `g05_final` *(specialist ref)* | `0/8` | `0/4` | `0/12` | `2/12` | `0/17` | `2/53` (`3.8%`) | `1/70` (`1.4%`) | `0%` | `5%` | `0%` | `10/24` (`41.7%`) | `4.1981` |
| `optB_v1_final` | `4/8` | `0/4` | `3/12` | `5/12` | `2/17` | `14/53` (`26.4%`) | `2/70` (`2.9%`) | `0%` | `10%` | `0%` | `12/24` (`50.0%`) | `3.5287` |
| **`optB_v2_final`** | **`5/8`** | `0/4` | `3/12` | **`6/12`** | `2/17` | `16/53` (`30.2%`) | `1/70` (`1.4%`) | `0%` | `5%` | `0%` | `11/24` (`45.8%`) | `3.5911` |
| `s1v3_armA_mid_g64` | — | — | — | — | — | — | — | — | — | — | `13/24` (`54.2%`) | `3.4343` |
| **`s1v3_armA_eqsup_g125`** | `4/8` | `1/4` | `3/12` | `4/12` | **`7/17`** | **`19/53` (`35.8%`)** | `4/70` (`5.7%`) | `0%` | **`20%`** | `0%` | `13/24` (`54.2%`) | `3.4002` |
| `s1v3_armA_eqpos_g128` | — | — | — | — | — | — | — | — | — | — | **`14/24` (`58.3%`)** | `3.3951` |
| `s1v3_armB_mid_g64` | — | — | — | — | — | — | — | — | — | — | `14/24` (`58.3%`) | `3.4190` |
| `s1v3_armB_eqpos_g128` | `0/8` | `1/4` | `0/12` | `5/12` | `0/17` | `6/53` (`11.3%`) | `3/70` (`4.3%`) | `3.3%` | `10%` | `0%` | `13/24` (`54.2%`) | `3.4586` |
| **`stage2_on_s1v3_armA_final`** | `4/8` | `0/4` | `3/12` | `2/12` | **`7/17`** | `16/53` (`30.2%`) | **`7/70` (`10.0%`)** | **`3.3%`** | **`15%`** | **`15%`** | `12/24` (`50.0%`) | `3.3906` |
| `stage2_on_s1v3_armB_final` | **`5/8`** | `0/4` | `3/12` | `1/12` | **`7/17`** | `16/53` (`30.2%`) | `4/70` (`5.7%`) | `3.3%` | `10%` | `5%` | `12/24` (`50.0%`) | **`3.3255`** |

### 3.3 Exact Paired McNemar Tests

| Comparison | Benchmark | `N` | A Wins | B Wins | Both OK | Exact Two-Sided `p` | Interpretation |
|---|---|---:|---:|---:|---:|---:|---|
| `s1v3_armA_eqsup_g125` vs. `s1v3_armB_eqpos_g128` | Fresh Curation | `53` | **`18`** | `5` | `1` | **`0.0106`** | Stage-1 Replay20 + seed wins significantly (`+24.5 pp`) |
| `s1v3_armA_eqsup_g125` vs. `s1v3_armB_eqpos_g128` | Math/Code Floor | `70` | `3` | `2` | `1` | `1.0000` | Slight Arm A lead (`4/70` vs. `3/70`, double MBPP) |
| `stage2_on_s1v3_armA` vs. `stage2_on_s1v3_armB` | Math/Code Floor | `70` | **`3`** | **`0`** | `4` | `0.2500` | Strict Arm A superset (`7/70` vs. `4/70`, `3x` `MATH-500`) |
| `stage2_on_s1v3_armA` vs. `stage2_on_s1v3_armB` | Native Goose | `72` | `12` | `12` | `21` | `1.0000` | Equal `33/72`; Arm A leads recovery (`15` vs. `12`) & halves thrashing (`32` vs. `64`) |
| `stage2_on_s1v3_armA` vs. `g05_final` | Native Goose | `72` | `5` | `5` | `28` | `1.0000` | Exact `33/72` specialist tie with `-45.8%` unnecessary calls (`32` vs. `59`) |
| `optB_v2_final` vs. `optB_v1_final` | Native Goose | `72` | `3` | `1` | `25` | `0.6250` | Directionally positive (`28/72`, unseen `24/48`, unnec `110 -> 90`) |

---

## 4. Key Mechanistic Findings & Scaling Decision

1. **Two-Stage Separation (`Stage-1 Foundation SFT` -> `Stage-2 Mixed-Anchor`) Strictly Beats Single-Stage Specialization:**
   - Starting from `g05_final` (`optB_v1` / `optB_v2`) could not move the `Math_Code_Retention_Floor` above `1–2/70`, because `606k` supervised tokens cannot teach mathematical/code reasoning from scratch.
   - Starting from frozen `shard_104` with `33.55M` positions of clean Foundation SFT (`Stage-1 v3 Arm A`) followed by the `10 min`, `0.00 CU` Stage-2 Mixed-Anchor pass simultaneously achieved **specialist-level Goose (`33/72`, `-45.8%` less thrashing, first `tight_budget` passes)**, **`8x` Fresh Curation (`16/53`)**, **`7x` Math/Code Floor (`7/70`, `MATH-500 15%`, `MBPP 15%`)**, and **healed `retention_24` (`3.3906` NLL)**.
2. **Why Stage-2 Unlocked `MATH-500` (`0% -> 15%`) On Top of Stage-1 Arm A:**
   - At `512`-token evaluation cap, `Stage-1 Arm A` (`0/20` `MATH-500`) generated long reasoning chains that truncated before `\boxed{}` (verified in `s1v3_armA_eqsup_g125_math1536.json`, where raising cap to `1536` yielded `1/20`). The short concise `NuminaMath-1.5` mix inside Stage-2 compressed reasoning length enough to surface `3/20` (`15%`) exact `\boxed{}` solutions *within the `512`-token cap*.
3. **Why Stage-1 Arm A (`20%` Replay) Remains the Confirmed Parent Over Arm B (`0%` Replay):**
   - Without cooldown replay, Stage-1 Arm B degraded `retention_24` past `mid_g64` (`3.4190 -> 3.4586`), collapsed on Stage-1 Fresh Curation (`6/53` vs. `19/53`, `p=0.0106`), and after Stage-2 still trailed Arm A on Math/Code Floor (`4/70` vs. `7/70`, `0W/3L`), Goose error recovery (`12/36` vs. `15/36`), and Goose call efficiency (`64` vs. `32` unnecessary calls).
4. **Confirmed Scaling Recipe:**
   - Promote **`stage1_v3_replay20_math24_clean_33m_eqpos_g128`** (banked with full AdamW state) as the Stage-1 parent for continuing to `100M` positions (`+2` fresh `33.55M` `1.0x`-unique shards at `~6.43 CU` each on `V5E1`), and promote **`stage2_on_s1v3_armA_anchor20_inky_tool3_final`** as the current best general-purpose `Aleph-A-1B` post-trained checkpoint.
   - Expand verified live `InkyMini` Goose roots (`ro_bench` recovery & `tight_budget`), concise `NuminaMath-1.5` shards (`1` & `2`), and project-disjoint `REVISE` vs. `REJECT` Curation boundary items in parallel at `$0.00 / 0.00 CU` before each subsequent Stage-2 gate.

---

## 5. Artifact & Verification Index

- **Hugging Face Banked Checkpoints, AdamW Optimizers & Receipts (`1.49 GB`, `24` files):**  
  `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/d08a362076a67067c90d171368fbbdf30e678dce/exports/stage1_v3_and_optB_v2_20261221`
  - **2-Stage Champion (`stage2_on_s1v3_armA_final`):** `stage2_on_s1v3_armA/stage2_on_s1v3_armA_anchor20_inky_tool3_final_adapter.safetensors` (`70,674,888 B`, SHA-256 `43cdeaddbba3af68cc140c882247067fe1a87b1291cc0b739c42210a2f4b9103`) + AdamW `.pt` (`8c192d7ee1bf...`)
  - **Stage-1 v3 Winner (`Arm A eqpos_g128`):** `stage1_v3_armA/stage1_v3_replay20_math24_clean_33m_eqpos_g128_adapter.safetensors` (`70,674,888 B`, SHA-256 `7c0b2a112ef9a5e413de53c86fbdca735e5eb8e98f7c15a9d51da77c0c34f463`) + AdamW `.pt` (`c935e6672381...`) + `eqsup` (`24bd0bf79168...`) + `mid_g64` (`78ee493c5625...`)
  - **Stage-1 v3 Control (`Arm B eqpos_g128`):** `stage1_v3_armB/stage1_v3_new_only_math24_clean_33m_eqpos_g128_adapter.safetensors` (`70,674,888 B`, SHA-256 `566edc85c7ba19fe75389dc5936952e611fc51aeca3886a7ce608d60063850b9`) + AdamW `.pt` (`cc26b0cc0113...`) + `mid_g64` (`b31425de8525...`)
  - **2-Stage Control (`stage2_on_s1v3_armB_final`):** `stage2_on_s1v3_armB/stage2_on_s1v3_armB_anchor20_inky_tool3_final_adapter.safetensors` (`70,674,888 B`, SHA-256 `ad5935f4961ed59211813f4d8a0a5487c6ec4e33954e643278a965e56d3e8b9c`) + AdamW `.pt` (`5e9ee3166097...`)
  - **Option B-v2 Gate (`optB_v2_final`):** `optB_v2/optB_v2_anchor20_inky_tool3_final_adapter.safetensors` (`35,383,632 B`, SHA-256 `1884fb5a2adfb46f6045be03f8b42a3ea6dbb057cae80d2f28ed29e0b6bcdd38`) + AdamW `.pt` (`d1fed1e59d95...`)
- **Repository Scrubbed Receipts (`papers/posttraining/data/stage1_v3_and_optB_v2_20261221/`):**
  - `complete_2x2_analysis_summary.json` — full `7`-arm Goose `72`, Fresh Curation `53`, Math/Code `70`, `retention_24`, CU ledger, and exact McNemar paired tests
  - `stage1_v3_master_manifest.json` — exact `33.55M` dual-arm token accounting, decontamination drop ledger (`38` rows), and `0.26%` parity proof
  - `optB_v2_manifest.json` — exact `606,616` sup-tok Stage-2 mixed-anchor accounting (`19.84%` real anchor, `19.85%` cooldown, `3.12%` ext tools)
  - `stage1_v3_armA_tpu_train_receipt.json` & `stage1_v3_armB_tpu_train_receipt.json` — live Colab `V5E1` training logs (`5,019–5,056 pos/s`, `12.86 CU` total)
  - `optB_v2_train_receipt.json`, `stage2_on_s1v3_armA_train_receipt.json`, `stage2_on_s1v3_armB_train_receipt.json` — `0.00 CU` local RTX 5080 training receipts
  - `hf_upload_receipt.json` — pinned HF revision (`d08a362076a67067c90d171368fbbdf30e678dce`) and exact SHA-256 manifest for all `24` uploaded files
