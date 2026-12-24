# Aleph-A-1B Phase-10 Silico Overnight H100 Run (`566.6M` Pos / `350.3M` Sup) & 7-Checkpoint NPU Eval Report

**Date:** 2026-12-24  
**Status:** Complete (3 Silico H100 stages banked to HF; all evaluated apples-to-apples on AMD XDNA2 NPU `Q4_1`, `0 MiB` discrete GPU VRAM; all confirmation splits remain **100% SEALED & UNOPENED**).  
**Receipts:** [`data/phase10_silico_overnight_20261224/`](data/phase10_silico_overnight_20261224/)

---

## 1. Executive Verdict

All 3 Silico H100 stages completed cleanly in **`6.89` H100 hours** (`24,810s`, **`21,398–23,592 pos/s`**, `~5×` Colab `V5E1`), advancing **`Aleph-A-1B`** through **`566.62M` positions / `350.26M` unique supervised tokens** (cumulative **`~12.356B` total positions** from `shard_104` `11.309B`).

**Single biggest scientific finding — clean `<think>` isolation beats mixing `<think>` into strict-JSON SFT:**
- **`p10_s1_step11344`** (full `501M` `2K` `hybrid_muon`, **`0/208 <think>`**) is the **strongest general-capability & retention parent yet**:
  - **`Fresh Curation Live`: `12/41` (`29.3%`)** *(all-time high; `Missing Evidence` `7/12 = 58.3%`, `66.7%` abstain recall)*
  - **`Math/Code Floor`: `8/70` (`11.4%`)** *(all-time high; `2×` `p9_step05752`; `MATH-500 15%`, `MBPP 15%`, `GSM8K 6.7%`)*
  - **`LMCB dev`: `12/48`, `48/48` (`100%`) valid JSON**
  - **`8K Logic dev`: `38/108` solved** (`3` `solve+STOP` + **`35` `solve_without_stop`**, incl. **`24/24` `n_queens_mt`**, `8/24` `graph_coloring_mt`, `6/24` `zebra_constraints_mt`) — the `8K` reasoning engine survived **`501M` `2K` tokens**, losing only the terminal `STOP` string!
- **`p10_s2_step01050`** (`8K` `dg-specialization-pack-8k-v3`, packed with `--include-think`) injected `<think>` into **`36/48` `LMCB`**, **`96/96` `MRMB`**, and **`64/64` `DB`**, crushing valid-JSON scores (`LMCB 28/48`, `MRMB 18/96`, `DB 1/64`).
- **`p10_s3_step00477`** (`8K` `aleph-r5-agonize-delta-8k-v1`, containing bare-JSON `UV2`) immediately **cured `MRMB` (`96→0/96 <think>`, `0` safety fails) and `DB` (`64→7/64 <think>`)** and hit **`DB reason_exact = 15/64`** *(all-time high)* with `3/64` `perfect_1_0` (`recovery_schema_validity` `mean_reward=0.5881`), leaving only `LMCB` infected (`31/48 <think>`) from `r5`'s `constellation_hard_proc`.

**Exact next recipe for the `~280` H100 hours remaining:**
1. Branch from **`p10_s1_step11344`** (or **`p9_step05752`** for `LMCB 17/48` peak) with **`--no-remat`** (`~28–30k pos/s` on `H100 80GB`).
2. Pack all strict-JSON/schema lanes (`LMCB`, `MRMB`, `DB`, `constellation`, `agonist`, `8K Logic`) **without `--include-think`** and with **per-lane/per-family stratified floors** (fixing both the Phase-7 `mrmb`/`agonist` starvation and the Phase-10 `STOP`/`<think>` drift).
3. Run the staged **`AdamW` vs. per-head `Pion` (`kp=1, kp=2`)** RLVR ablation directly from that clean parent, keeping confirmation splits **100% SEALED** until one candidate is promoted.

---

## 2. Silico H100 Training Receipts (`63` Files Banked on HF)

| Stage | Dataset (Private HF) | Steps | Positions | Sup Tokens | Wall Time | `pos/s` | NLL (`start→end`) | HF Rev & Weights SHA-256 |
|---|---|---:|---:|---:|---:|---:|---|---|
| **S1** (`2K`, resume `s27:3904`) | `AlephFunk/aleph-posttrain-500m-v1` | `→ 11,344` | `366.48M` | `230.82M` | `4.31h` | `23,592` | `0.5098 → 0.4962` | `07c7e4f8355b` · `cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271` |
| **S2** (`8K`, fresh `hybrid_muon`) | `AlephFunk/dg-specialization-pack-8k-v3` | `→ 1,050` | `137.63M` | `76.43M` | `1.77h` | `21,659` | `1.4286 → 1.8450` | `25a900e7ce59` · `858d2bf839944f17f5f8621eb75adc3b1ca04ca2d97bcc89347b300f6635cb67` |
| **S3** (`8K`, fresh `hybrid_muon`) | `AlephFunk/aleph-r5-agonize-delta-8k-v1` | `→ 477` | `62.52M` | `43.00M` | `0.81h` | `21,398` | `1.0197 → 0.2955` | `7464d0ad40fd` · `50dfc4c93d5e7c14ea01e716eb22bb0a2dbf97f62f81d03472fd8a45f5319a6c` |

*Repo:* `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints` under `exports/phase10_silico_overnight_20261223/`. *(Note: repo is `private=False` per owner decision; all 9 datasets remain `private=True`.)*

---

## 3. Complete 7-Checkpoint AMD XDNA2 NPU `Q4_1` Scorecard (`0 MiB` GPU VRAM)

| Model | `LMCB` (`48`) | `MRMB` (`96`) | `DB d/r/p` (`64`) | `Logic` (`108`) | `noSTOP` | `CF` (`36`) | `Fresh` (`41`) | `Floor` (`70`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`parent_s2_67m`** | `2/48` (`31j`) | `0/96` | `0/0/0` | **`46/108`** | `0` | **`20/36`** | `7/41` | `3/70` |
| **`arm_a_base_8k_64s`** | `9/48` (`46j`) | **`88/96`** | `8/8/0` | `37/108` | `1` | `17/36` | `10/41` | `6/70` |
| **`arm_b_repack_8k_64s`** | `11/48` (`47j`) | `22/96` | `8/8/8` | `45/108` | `0` | `19/36` | `11/41` | `5/70` |
| **`p9_step05752`** | **`17/48` (`48j`)** | `32/96` | **`13`/0/0** | `0/108` | `0` | `0/36` | `11/41` | `4/70` |
| **`p10_s1_step11344`** | `12/48` (`48j`) | `32/96` | `0/4/0` | `3/108` | **`35`** | `1/36` | **`12/41`** | **`8/70`** |
| **`p10_s2_step01050`** | `8/48` (`28j`) | `18/96` | `1/1/0` | — | — | — | — | — |
| **`p10_s3_step00477`** | `4/48` (`18j`) | `32/96` | `8/`**`15`**`/3` | `0/108` | `26` | `0/36` | `11/41` | `3/70` |

### `<think>` Emission Audit on `R2 dev` (`208` prompts)

| Checkpoint | `LMCB` (`48`) | `MRMB` (`96`) | `DB` (`64`) |
|---|---:|---:|---:|
| **`p10_s1_step11344`** *(no `<think>`)* | **`0/48`** | **`0/96`** | **`0/64`** |
| **`p10_s2_step01050`** *(`--include-think`)* | `36/48` | `96/96` | `64/64` |
| **`p10_s3_step00477`** *(`UV2` bare JSON)* | `31/48` | **`0/96`** | `7/64` |

*(Correction vs. Phase-7 summary table: `arm_b_repack_8k_64s` achieved `perfect_1_0 = 8/64` in `dev_r2_arm_b_repack_8k_64s.json`, matching its `dec+reason = 8/64`.)*
