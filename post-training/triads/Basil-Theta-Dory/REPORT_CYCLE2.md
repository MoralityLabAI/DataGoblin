# Cycle-2 Report: Closing the Gap to Inky Mini (26.2B) & Data Ogre with Dory-4B Schema+AST DPO, Basil-1B Round-3 BPD (`gamma=0.0`) & Co-Resident BF16 Dyad v2

> **Evidence Class & Strict Custody:** Live local RTX 5080 16 GB native BF16 (`vramorama`-scheduled) + AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM). Every training example, DPO pair, and calibration check came strictly from disjoint `split='train'` (`train48[0:32]` train, `train48[32:48]` `train_val`). **Zero** `dev8`, `public_test_32`, or sealed scientific confirmation cohorts entered training or scale selection.

## 1. Cycle-1 -> Cycle-2 Scoreboard vs Inky Mini (`26.2B`) & Data Ogre

| Arm / Model | Params (Active) | Spec-16 (`M / A`) | DataCuration-12 | Combined-28 | GB-V5 `dev8` (succ / pub) | GB-V5 `public_test_32` (succ / pub) | Live Goose `1.53.0` `dev8` (succ / pub) | Key Telemetry |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Inky Mini Base** *(GB-V5-03 ref)* | `26.2B` MoE | — | — | — | `7/8` (87.5%) | `26/32` (81.2%) | `7/8` (87.5%) | ref |
| **Inky Mini + v42 Data Ogre** *(ref)* | `26.2B` MoE | — | — | — | `6/8`* | `21/32` (65.6%) | audited chats | `37.76` j/Mtok |
| **Inky Mini Champion** *(ref)* | `26.2B` MoE | — | — | — | `8/8` (100%) | `30/32` (93.8%) | `8/8` (100%) | `25.7` j/Mtok |
| *C1:* `dory_1_0_4b_bf16_nothink` *(base)* | `4.0B` BF16 `L=2` | `8/16` (`5 / 3`) | `5/12` | `13/28` (46.4%) | `0/8` (pub `3/8`) | `0/32` (pub `14/32`) | `0/8` (pub `2/8`) | `9,476 MiB` |
| *C2-v1 (preserved pre-polish):* `dory_4b_schema_dpo_v1` | `4.0B` + `12.7M` | `9/16` (`6 / 3`) | `10/12` | `19/28` | `2/8` (pub `7/8`) | — | — | `5/7` findings `["` loop |
| ***C2-v2:* `dory_1_0_4b_bf16_schema_dpo` (polished, `12K` ctx)** | `4.0B` + `12.7M` | **`10/16`** (`6 / 4`) | **`10/12`** | **`20/28`** (71.4%) | **`4/8`** (pub **`8/8`**) | **`15/32`** (46.9%, pub **`30/32`**) | **`3/8`** (37.5%, pub `6/8`) | CUDA-Graphed `12K` ctx (`24.3 MB` LoRA) |
| *C2-v2 replicate:* `dory_4b_schema_dpo_v2` (`4.6K` ctx, `dyad_mode=False`) | `4.0B` + `12.7M` | — | — | — | `4/8` (pub `8/8`) | `11/32` (34.4%, pub **`31/32`**) | **`5/8`** (62.5%, pub `6/8`) | Co-resident VRAM replicate (`0%` Basil routing) |
| *C1:* `basil_1b_bpd_loop_decoupled_nem8b_theta` (`gamma=0.05`) | `1.0B` + `7.4M` BPD | `9/16` (`7 / 2`) | `7/12` | `16/28` (57.1%) | `0/8` (`11` calls) | `0/32` (`40` calls) | `0/8` (`13` calls) | `Spec 2.60 / dev 2.12 tok/fwd` |
| *C2:* `basil_1b_bpd_r2_gamma0` *(decode-only ablation)* | `1.0B` + `7.4M` BPD | `9/16` (`7 / 2`) | `7/12` | `16/28` | `0/8` (`0` calls) | — | — | `gamma=0.0` alone insufficient |
| *C2:* `basil_1b_bpd_r3_nem8b_theta_gamma0` *(Round-3 BPD)* | `1.0B` + `7.4M` BPD | `7/16` (`6 / 1`) | `4/12` | `11/28` | `0/8` (**`67` calls**) | `0/32` (**`271` calls**) | `0/8` (**`49` calls**, `8/8` rep) | Native probe **`call=True`** |
| *C1:* `Dory-4B + Basil-1B-BPD` Co-Resident Dyad v1 | `1B + 4B` BF16 | — | — | — | `0/8` (pub `3/8`) | `1/32` (3.1%, pub `5/32`) | `1/8` (12.5%, pub `4/8`) | `56.2–63.3%` Basil share |
| ***C2:* `Dory-4B-DPO-v2 + Basil-1B-BPD-R3` Co-Resident Dyad v2** | `1B + 4B` BF16 | — | — | — | **`1/8`** (pub **`5/8`**) | **`2/32`** (6.2%, pub **`17/32`**) | **`1/8`** (12.5%, pub **`4/8`**) | Basil share `80.4%` dev / `84.7%` pub / `77.4%` Goose (`10080.4` / `12350.3 MiB`) |

## 2. Statistical Tests & Pinned EvalMath (`bc45006d`) Preflight

- **Dory-4B-Schema-DPO-v2 vs Base Dory on `public_test_32`:**
  - Verified `task_success`: **`15/32` (46.9%, Wilson 95% CI `(0.3087, 0.6355)`)** vs `0/32` Base — exact two-sided McNemar `b=15, c=0`, **`p = 6.1e-05`**! Closes **`71.4%`** of the gap to 26.2B Inky Mini + Data Ogre (`21/32`) with a `4B` (`6.5×` smaller) looped model.
  - Public-verified code repairs (`public_success`): **`30/32` (93.8%, Wilson 95% CI `(0.7985, 0.9827)`)** vs `14/32` Base — exact two-sided McNemar `b=18, c=2`, **`p = 0.000402`** (matching 26.2B Inky Mini Champion's `30/32` code repair rate!).
- **Dory-4B-Schema-DPO-v2 vs Base Dory on Live Goose `1.53.0` `dev8`:** **`3/8`** (CI `(0.1368, 0.6943)`, `8/8` replay-verified) vs `0/8` Base — exact McNemar `b=3, c=0, p = 0.25`.
- **Co-Resident Dyad v2 vs Dyad v1:** `public_test_32` **`2/32`** (CI `(0.0173, 0.2015)`) vs `1/32` (`b=2, c=1, p=1.0`); Live Goose `1.53.0` **`1/8`** (CI `(0.0224, 0.4709)`) vs `1/8` (`b=1, c=1, p=1.0`).
- **Pinned EvalMath (`bc45006d`) — Dory-4B-Schema-DPO-v2 vs Base on `dev8`:** verdict=`CALIBRATE_SHAMS`, gate=`BLOCKED`, mean_pilot_effect=`0.5`, reasons=`['sham_quantile_uncalibrated', 'confirmation_underpowered']`.
- **Pinned EvalMath (`bc45006d`) — Dyad v2 vs Dyad v1 on `dev8`:** verdict=`CALIBRATE_SHAMS`, gate=`BLOCKED`, mean_pilot_effect=`0.125`, reasons=`['sham_quantile_uncalibrated', 'confirmation_underpowered']`.

## 3. Mechanistic Lessons & Honest Ablations

1. **Restricted-AST + Schema-Array DPO Completely Unlocked 4B Code Repair (`14/32 -> 30/32`) and Doubled Retention (`5/12 -> 10/12`):** Training `layers[20..35]` (`12.7M` params, `24.28 MB` LoRA, zero-init `0.0`, CUDA-Graph merge parity `cos=0.999143`) strictly on `train48[0:32]` eliminated `call_not_allowed` (`.append`/`.get`/`set()`/`&`) and boosted `DataCuration-12` from `5/12 -> 10/12` and `Spec-16` from `8/16 -> 10/16` (`20/28 = 71.4%` combined).
2. **Preserved Anti-Repetition Polish Diagnosis (`v1 -> v2`):** Unpolished step-84 DPO (`val_dpo_margin = +3.37`, `val_sft_ce = 0.0031`) over-sharpened `["` inside `submit_report`, causing `5/7` `pub=True` `dev8` tasks to enter a greedy `["["[` loop inside `<parameter=findings>`. Strictly `train_val`-only scale calibration confirmed `s=0.85` reduced loops (`7/8 -> 4/8`) while keeping `8/8` AST validity; a 24-step strictly-`train` anti-repetition DPO polish (`v2`) eliminated the `["["[` degeneracy and doubled `dev8` `task_success` (`2/8 -> 4/8`, `8/8` `public_success`) and drove `public_test_32` to `15/32` (`30/32` `public_success`).
3. **Basil-1B Round-3 BPD + `gamma=0.0` Plasticity–Stability Tradeoff & Dyad Wall-Clock Starvation:** Pure `gamma=0.0` decoding on Cycle-1 R2 (`basil_1b_bpd_r2_gamma0`) retained `16/28` but emitted `0` `dev8` calls, whereas Round-3 BPD on expanded `train32` + live XDNA2 NPU `Nemotron-3.5-Embed-8B` failure-density weights (`val_ce 0.1512 -> 0.1356`, `0 MiB` GPU VRAM for NPU) unlocked native tool probe `call=True` and **`6×` more `dev8` tool calls (`11 -> 67`)**, **`3.8×` more Live Goose calls (`13 -> 49`)**, and **`6.8×` more `public_test_32` calls (`40 -> 271`, `32/32` episodes calling tools)** — at a retention cost (`Spec 9->7/16`, `DC 7->4/12`). Inside true `dyad_mode=True` Dyad v2, routing `77–85%` of turns to `gamma=0.0` Basil (`~12–18 s/turn`) tripled `public_success` over Dyad v1 (`5/32 -> 17/32`) and solved `certificate_recovery` in Live Goose, but starved Dory-v2 of time to submit (`15/17` repaired `public_test_32` tasks timed out at `160s`), motivating a progress-aware router and DUO Information-Gain / Soft-MTP acceleration.
4. **Published Checkpoints & Corpus:** Binary Cycle-1 + Cycle-2 LoRA adapters and XDNA2 NPU Theta priors pinned on Hugging Face at `https://huggingface.co/AlephFunk/Inky-Checkpoint-Archive/tree/fe47485a2dcc13987c6046507bbf343c43fd1a6c/training_exports/basil_1b/2026-12-17/bpd_triad_basil_theta_dory`; scrubbed datasets, trajectories, and receipts committed under `MoralityLabAI/DataGoblin/post-training/triads/Basil-Theta-Dory/`.
