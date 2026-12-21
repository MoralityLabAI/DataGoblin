# Multi-Iteration AgonistBench Report: DataOrc (Nanbeige 4.3-3B LoRA) + Agonist (Basil-1B XDNA2 NPU) + Novel Synth Analysis

> **Roles:** **DataOrc** = `Nanbeige 4.3-3B` (3B worker, Loop-Decoupled LoRA on RTX 5080 via `vramorama`) | **Agonist** = `Basil-1B` (1B controller, DUO block-diffusion LoRA exported to AMD Ryzen AI XDNA2 NPU `Q4_1+Q8_0`, `0 MiB` GPU VRAM) | **`confirm` split:** **strictly sealed (`0` reads)**

![DataOrc & Agonist Progression](dataorc_agonist_progression.svg)

## Executive Summary

1. **DataOrc (`Nanbeige 4.3-3B` Loop-Decoupled LoRA v2) — `+31.26 pp` Dev Portfolio Lift:**
   - Trained strictly on `66` PR-#378-aligned `procedural_train` verified SFT + repair correction rows (`ZERO` dev, `ZERO` confirm; `4,691.7 MiB` GPU VRAM via pure-PyTorch per-row INT8 base + BF16/FP32 `LoopDecoupledLinear` LoRA `r=16, alpha=32`, drop-in compatible with full BF16).
   - **`Fixed-Ticket -> DataOrc v2`** surged from **`46.94%`** (`AUC 0.4148`) to **`78.20%`** (**`+31.26 pp`**, **`AUC 0.6873`**, **`+0.2725`**, `0` invalid actions), winning on **6/6** dev portfolios (`port-dev-p5-e2` reached **`94.3%`**, `port-dev-p4-e0` jumped `28.6% -> 82.7%`).
   - **DataOrc v2 Self-Directed** improved from `6.67%` to **`10.91%`** (`port-dev-p4-e0`: `20.0% -> 65.5%`).
   - **Diagnostic lesson from Iteration 1:** Iteration 1 trained on procedural tasks with mismatched schema keys (`"J1"` string job IDs instead of PR #378 integer indices), which regressed `Fixed-Ticket -> DataOrc v1` to `25.13%` (while `Agonist Basil v1 -> DataOrc v1` still beat it at `33.77%`). Aligning procedural synthesis to exact `verify_pr378_artifact` schemas in Iteration 2 immediately unlocked the `+31.26 pp` jump. (Per user direction, GPU DataOrc v3 was belayed to free RTX 5080 headroom for concurrent jobs.)

2. **Agonist (`Basil-1B` DUO LoRA v1/v2/v3 -> Live AMD XDNA2 NPU `Q4_1+Q8_0`, `0 MiB` GPU VRAM):**
   - Trained across 3 iterations (`v1 -> v2 -> v3`, `r=24, alpha=48`, `~4.6 GiB` peak GPU VRAM) on split-disjoint procedural portfolio plans + NPU-harvested failure corrections (`val_duo_ce`: `1.41827 -> 0.02994 -> 0.03160 -> 0.02600`).
   - **Fixed observer-conditioned JSON break on the 6 dev portfolios:** `Agonist Basil+Obs v2 -> DataOrc v2` jumped from **`22.85%`** (`4/6` invalid plans) to **`41.15%`** (**`+18.30 pp`**, **`6/6` valid JSON**, `0` invalid actions) at `1,831.7` mean combined tokens.
   - **Paired Live AMD XDNA2 NPU Agon Benchmark (`16` fresh held-out portfolios, `0 MiB` GPU VRAM):** Merged BF16 `v2` and `v3` were converted to XDNA2 NPU `Q4_1+Q8_0` (`0.72 GB`, `mean Q4_1 rel_l2 = 0.07891`). **`basil_agonist_v2_npu`** won decisively: **`2.80x` mean planning score (`0.1062 -> 0.2969`)**, **`4.0x` exact trap abandonment (`12.5% -> 50.0%`)**, **`+37.5 pp` observer-conditioned JSON validity (`50.0% -> 87.5%`)**, and **`4.76x` faster live NPU latency (`28.30s -> 5.95s`)**.

3. **Read-Only Floodgates BPD Observer (`writes OFF`) Sharpened Post-DataOrc Training:**
   - Re-evaluating Experiment 1 (`48` fresh unsaturated scope reversals, `writes=False`) on DataOrc LoRA v2: `logit_margin_only = 0.5790`, **`bpd_trace_only = 0.9792`**, **`logit_margin_plus_bpd = 0.9549`** (**`+0.3759` beyond logit margin**, 2,000-draw paired bootstrap 95% CI **`[+0.2060, +0.5487]`**, up from `+0.2596` on Base NB4.3).

4. **Concurrent GPU + NPU Novel Synth Corpus Extracted (`366` Verified Hardware Records):**
   - **AMD XDNA2 NPU stream (`0 MiB` GPU VRAM):** `294` records (`256` portfolio plans + `38` causal counterfactuals; `98,793` NPU tokens over `5019.1s`), yielding `248` verified Agonist planning corrections (`zlib` novelty ratio `0.0305`).
   - **RTX 5080 GPU stream:** `72` DataOrc procedural tasks (`21,256` GPU tokens, family entropy `1.991` bits, `zlib` novelty ratio `0.1348`), with read-only BPD late-layer cross-visit cosine receipts logged separately (`mean_on_pass = 0.43412`, `mean_on_fail = 0.42633`, `training_target_allowed = false`).

---

## 6 Dev Portfolio Progression (`Iter 0 Base` vs `Iter 2 DataOrc v2 + Agonist v2`)

| Arm | Iter 0 Banked | Iter 2 Banked | Delta | Iter 0 AUC | Iter 2 AUC | Iter 2 Tokens | Iter 2 Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Ticket -> DataOrc** | `46.94%` | **`78.20%`** | **`+31.26 pp`** | `0.4148` | **`0.6873`** | `2,114.0` | `0` |
| **Agonist Basil -> DataOrc** | `39.14%` | **`41.15%`** | **`+2.01 pp`** | `0.3451` | **`0.3744`** | `1,799.7` | `0` |
| **Agonist Basil+Obs -> DataOrc** | `22.85%` | **`41.15%`** | **`+18.30 pp`** | `0.1981` | **`0.3733`** | `1,831.7` | `0` |
| **DataOrc Self-Directed** | `6.67%` | **`10.91%`** | **`+4.24 pp`** | `0.0196` | **`0.0244`** | `12,240.7` | `0` |

### Per-Portfolio Breakdown (`Fixed -> Base NB4.3` vs `Fixed -> DataOrc v2`)

| Portfolio | Shock | Base NB4.3 | DataOrc v2 | Gain |
|---|---|---:|---:|---:|
| `port-dev-p4-e0` | `gpu_lease_shrink` | `28.6%` | **`82.7%`** | `+54.1 pp` |
| `port-dev-p4-e1` | `evidence_superseded` | `45.5%` | **`80.0%`** | `+34.5 pp` |
| `port-dev-p4-e2` | `verifier_rejection` | `76.6%` | **`86.6%`** | `+10.0 pp` |
| `port-dev-p5-e0` | `gpu_lease_shrink` | `11.4%` | **`42.7%`** | `+31.3 pp` |
| `port-dev-p5-e1` | `evidence_superseded` | `74.1%` | **`82.7%`** | `+8.6 pp` |
| `port-dev-p5-e2` | `verifier_rejection` | `45.5%` | **`94.3%`** | `+48.8 pp` |

---

## Live AMD XDNA2 NPU Agon Head-to-Head (`16` Paired Held-Out Portfolios, `0 MiB` GPU VRAM)

| Live XDNA2 NPU Checkpoint | Valid JSON | Valid Obs-Prior | Trap Exact | Resolve Exact | Order Exact | Mean Score | High-Score (`>=0.65`) | Mean NPU Wall | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`basil_base_npu`** | `62.5%` | `50.0%` | `12.5%` | `12.5%` | `6.25%` | `0.1062` | `6.25%` | `28.30s` | `1.00x` |
| **`basil_agonist_v2_npu` (Winner)** | **`87.5%`** | **`87.5%`** | **`50.0%`** | `18.75%` | **`18.75%`** | **`0.2969`** | **`25.0%`** | **`5.95s`** | **`4.76x`** |
| **`basil_agonist_v3_npu` (12x digit)** | **`87.5%`** | **`87.5%`** | `37.5%` | **`25.0%`** | `0.00%` | `0.2188` | `12.5%` | `9.42s` | `3.00x` |

---

## Artifacts & Receipts

- Iteration 2 DataOrc v2 + Agonist v2 receipt: `AgonistBench/reports/dataorc_agonist_iter2_receipt.json`
- Paired live XDNA2 NPU Agon receipt: `AgonistBench/reports/npu_agon_head_to_head_receipt.json`
- Novel synth corpus analysis receipt: `AgonistBench/reports/dataorc_agonist_synth_analysis.json`
- Scrubbed novel synth corpus JSONL (`366` records): `AgonistBench/reports/dataorc_agonist_novel_synth_corpus.jsonl`
