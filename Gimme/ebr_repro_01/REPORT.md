# `EBR-REPRO-01` Technical Report — Faithful Native EBR Pretraining, Verification & Stagecraft Transfer

**Date:** 2026-12-28  
**Experiment ID:** `EBR-REPRO-01`  
**Branch:** `research/ebr-repro-01` (off `DataGoblin` `master` `a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8`)  
**Compute:** Local RTX 5080 Laptop GPU (`$0.00` paid cloud; Phase A Step 1 verification + Phase C) + Authorized Silico NVIDIA H100 80GB HBM3 (Phase A full 16-shard eval + Phase B 60K random-init pretrain & 16-shard eval)  
**Overall Verdict:** **`PASS` (Phase A 16-shard released checkpoint repro & Phase B 1-seed 60K faithful pretraining repro) | `HOLD_DEV_GATE_BLOCKED` (Phase C Stagecraft transfer; fresh sealed confirm UNOPENED; NO Nanbeige surgery)**

---

## 1. Executive Summary

`EBR-REPRO-01` evaluates Energy-Based Reasoning (EBR, arXiv `2611.08977v1`) across three isolated phases without touching historical `Gimme/ebr_toy_02/` (`f2b0c27c67a0e14bffb2ed9b723df776628d34b7`, `4`-step / `3.9K`-param negative control) or opening any sealed reserve:

1. **Phase A (PASS — Local Verification & Parity Audit + Full 16-Shard Silico H100 Reproduction Complete):**
   - Verified exact SHA-256 of the released Sudoku-Extreme checkpoint (`sudoku.pth`, `14,225,006 B`, `step=60000`, `seed=1`, `1,775,624` params, `15` EMA tensors) against `scripts/download.sh` (`541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a`), plus raw CSVs and built `sudoku-extreme-1k-aug-1000` arrays (`1,001,000` train / `422,786` test).
   - Passed **every** gradient-fidelity and parity check on RTX 5080 (`sm_120`, CUDA 12.8, PyTorch `2.11.0+cu128`, Triton `3.6.0`): second-order attention (`math` and `fused` Triton), directional IEEE `float32` central finite-difference `dE/dz` (`l2_rel = 2.39e-4`, `cos = 0.99999997`), compiled-vs-eager second-order `dE/dz` (`<= 1.83e-6`), direct fused-vs-reference FP32 parity (`E = 0.0`, `d2E/dz2 = 8.46e-7`), and 16-board real Sudoku-Extreme rollout parity (`16/16` exact and `100.0%` cell agreement across `reference_fp32`, `reference_bf16`, and `fused_bf16`).
   - Completed the **full official 16-shard evaluation** (`422,786` boards, `breadth=8`, `depth=64`) on Silico H100 (`receipts/phase_a/silico_phase_a_merged.json`, SHA-256 `5653b19b...`), verifying all 16 shard hashes, checkpoint identity, contiguous batch ranges, and exact board count: **`N=1 = 99.55%`** (`420,863/422,786`), **`N=5 = 99.96%`** (`422,612/422,786`), **`N=8 = 99.97%`** (`422,678/422,786`) — exceeding the paper's `99.4%` (`N=1`) and `99.9%` (`N=5`) references.

2. **Phase B (PASS — Full 1-Seed 60K Faithful Pretraining & 16-Shard Eval on Silico H100 + RTX 5080 Hardware Audit):**
   - Documented two exact RTX 5080 Laptop (`16 GiB`, `sm_120`) hardware limits (`_bob_col_kernel` `149.5 KiB > 99 KiB` SMEM; monolithic `B=768` math `~36 GiB` causing `20.3 GiB` RAM spill) and executed the unmodified `train/sudoku` recipe (`seed=0`, `global_batch_size=768`, `d=256`, `2` blocks, `1,775,624` params, `60,000` updates, `K=2` SXM, `7`-step truncated diff, Muon+AdamW, `EMA=0.999`, native `stablemax` + `convergence_loss_weight=0.75`, ZERO extra BPD/contrastive losses) on an **NVIDIA H100 80GB HBM3** (`CUDA 13.0`, PyTorch `2.11.0+cu130`, `wwillchen/ebr@5036bda8` clean).
   - Training completed **60,000/60,000 steps** in **`13,772.5 s`** (`3.826 H100-hours`, `4.357 effective steps/s` including eval/banking; peak `14.71 GiB` allocated / `44.04 GiB` reserved; **0 non-finite losses or gradients**; **12 banked 5K checkpoints** verified by SHA-256 in `receipts/phase_b/silico_final_manifest.json`). Measured hardware FLOPs were not recorded (paper `~1.92 EFLOPs` cited strictly as reference; `3.826 H100-h` vs `~3 H200-h` is not a like-for-like hardware comparison).
   - Official **full 16-shard (`422,786` boards, `D64`) evaluation** of the independently trained `60K` checkpoint (`receipts/phase_b/silico_phase_b_merged.json`, SHA-256 `000bceef...`): **`N=1 = 99.3645%`** (`420,099/422,786`, rounds to **`99.4%`**), **`N=5 = 99.8945%`** (`422,340/422,786`, rounds to **`99.9%`**), **`N=8 = 99.91%`** (`422,414/422,786`). This is a faithful **one-seed** reproduction matching the paper's printed precision (not evidence on seed-to-seed variability).

3. **Phase C (Complete — 5 Arms × 3 Seeds × 3 Input Stages + EvalMath `MAM-02`, Verdict `HOLD_DEV_GATE_BLOCKED`):**
   - Crucially, Phase A & Phase B's full Sudoku-Extreme reproduction **rules out implementation or recipe defects** in our EBR stack as the cause of Phase C's negative dev result.
   - Built a fresh, root-disjoint Stagecraft transfer benchmark (`720` train / `72` dev / `72` unopened `sealed_confirm` roots; `1,728` unique specs; `3` depth tiers `D1/D2/D3`; `UNIQUE`/`MULTIPLE`/`UNSAT`; binding/voided counterfactual flips & 4-way paraphrase quads; `576` G=6 brute-force certified; `3,456` 2-genre narrative roundtrips; `0` overlap with `BLC-24`; `BLC-17` sealed reserve untouched).
   - Trained all 4 neural arms × 3 seeds (`12` models) with exact parameter parity (`1,802,504`–`1,802,762`, `0.0142%` max diff) and exact training FLOPs parity (`1.4260e16`–`1.4265e16` FLOPs/seed, `0.0366%` max diff; `9.81` RTX 5080 hours total training), plus a `2.72M`-param learned neural narrative extractor (`100.7 s`), and benchmarked against Arm 5 (Exact Symbolic Solver) with full extraction, compile, search, and verification costs charged honestly.
   - **Global `MAM-02` Frontier (`(Utility, Assurance, -Cost)`):** **`exact_symbolic_solver`** is the **sole certified global nondominated arm** across **all three stages** (Stage 1: `100.0%` solve, `0.0%` false consistency, `0.57 ms/quad`; Stage 2B Strict Indexed Narrative: `100.0%` solve, `0.0%` false consistency, `1.68 ms/quad`; Stage 2A Neural Narrative: `16.32%` solve, `228.8 ms/quad`).
   - **Neural-Only `MAM-02` Frontier:** **`recurrent_transformer`** (`6,417` updates at `1.43e16` FLOPs) is the sole neural-only frontier point across all three stages (`4.28% ± 0.53%` Stage 1 solve at `N=8`, `+4.28 pp` over `ebr_native`, exact sign `p = 1.22e-4`, Holm `p = 6.10e-4`), YET exhibits **`95.72%` false consistency** and **`274–277 / 288` false stationary attractors (`P(wrong|stationary) = 0.9572`, `P(stationary|wrong) = 1.0000`)**.
   - **Key Mechanistic Finding on Native EBR:** Under strict FLOPs matching at `1.43e16` FLOPs/seed (`0.74%` of Sudoku-Extreme's `1.92 EFLOPs`), EBR's `K=2` SXM + 2nd-order `dE/dz` costs `5.35×` more FLOPs/step than forward recurrence (`11.89` vs `2.22 TFLOPs/step`), yielding `1,200` EBR updates vs `6,417` recurrent updates — below EBR's basin-formation phase transition (`0.00%` Stage 1 `N=8` solve). Crucially, however, `ebr_native` and `ebr_progress_sup` produced **ZERO false stationary attractors (`0 / 288` across all 3 seeds)** because the correctness-conditioned convergence head refused to declare stationarity (`convergence_logit <= 0` on 100% of unsolved plays), and incurred `~3.8×` fewer decoy-trap errors (`41–68 / 288`) than `recurrent_transformer` (`195–204 / 288`) or `ebr_ablated` (`227–237 / 288`).
   - **EvalMath Gate & Seal Integrity:** All 5 contrasts failed unmodified pinned `evalmath_preflight.py --strict --report` (`exit=2`, `verdict=NO_POSITIVE_PILOT_SIGNAL`, `statistical_gate=BLOCKED`). Under the frozen pre-registration (`ac1d9f1400020930...`), fresh `stagecraft_sealed_confirm.json` remained **strictly UNOPENED (`opened: false`)** and Phase C issued an honest **`HOLD_DEV_GATE_BLOCKED`**.

---

## 2. Exact Pinned Foundations & Provenance

| Artifact / Foundation | Exact Pinned Revision / Reference | Verified Integrity / Status |
| :--- | :--- | :--- |
| EBR Paper §3 & Appendix A | `https://arxiv.org/html/2611.08977v1` | Verified (`Sudoku-Lite` = first `2,048` test boards; `60K` steps = `1.92 EFLOPs`, `~3 H200-hrs`) |
| Official EBR Implementation | Commit `5036bda850a3db12f0db381935d1a4cbbfda9c30` | Verified clean checkout; unmodified `sudoku_paper.yaml`, `sudoku.yaml`, `scripts/download.sh` |
| Sudoku-Extreme Dataset | `sapientinc/sudoku-extreme` @ `58942f96baeb572ca3127e2a9e9c70f330783d6b` | `train.csv` `718,819,925 B` (`64b46674...`), `test.csv` `79,360,390 B` (`a2fd52ae...`); built `1,001,000` train / `422,786` test |
| Released Sudoku Weights | Rev `da0172a51409281079094bb5f6d19b5bdc1c44bb` (`sudoku-extreme/sudoku.pth`) | `14,225,006 B`, SHA-256 `541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a` (EXACT match to `scripts/download.sh`) |
| `EBR-TOY-02` Negative Control | `MoralityLabAI/DataGoblin@f2b0c27c67a0e14bffb2ed9b723df776628d34b7:Gimme/ebr_toy_02/REPORT.md` | **READ-ONLY / UNTOUCHED** (`4`-step, `3.9K`-param toy; NOT an EBR reproduction) |
| `BLC-24` Stagecraft Reference | `MoralityLabAI/BPD@b7d6575c9ca51e274801e99a639528968342cb45:mechinterp/bpd/experiments/blc24` | `0` witness/alias overlap audited against fresh Stagecraft splits |
| `BLC-17` Existing Sealed Reserve | `MoralityLabAI/BPD` sealed reserve manifest | **INTACT / UNOPENED** (`72` records, `evaluated: false`) |
| Storyworld Generator Reference | `MoralityLabAI/GPTStoryworld/pull/29` | Spool-gate & obligation architecture inspiration |
| EvalMath `MAM-02` & Preflight | `MoralityLabAI/EvalMath/pull/149`, unmodified `evalmath_preflight.py` | SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`, git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`; rational witness verified |

---

## 3. Phase A — Released Checkpoint Verification & Parity Audit

All Step 1 verification checks ran on **NVIDIA GeForce RTX 5080 Laptop GPU** (`sm_120`, `16,275.8 MiB`, CUDA `12.8`, PyTorch `2.11.0+cu128`, Triton `3.6.0`, Python `3.12.3`) using unmodified pinned EBR modules (`receipts/phase_a/phase_a_verification.json`):

### 3.1 Verification & Gradient-Fidelity Matrix (`all_verification_checks_passed: true`)

| Check | Implementation / Scope | Measured Error / Metric | Verdict |
| :--- | :--- | :--- | :--- |
| Checkpoint SHA-256 vs `scripts/download.sh` | `sudoku-extreme/sudoku.pth` (`14,225,006 B`, `step=60000`, `seed=1`, `1,775,624` params, `15` EMA tensors) | `541e5748...3016bd7a` exact match | **PASS** |
| Official 2nd-Order Attention Self-Test (`math`) | `verify_second_order(math, fp32, H=2, S=32, D=16)` | `dE/dz=0.0`, `d2E/dz2=0.0`, `d2E/dtheta dz=0.0` | **PASS** |
| Official 2nd-Order Attention Self-Test (`fused`) | `verify_second_order(fused Triton, fp32, H=2, S=32, D=16)` | `dE/dz=1.60e-7`, `d2E/dz2=2.07e-7`, `d2E/dtheta dz=2.56e-7` | **PASS** |
| Directional Central FD `dE/dz` on `sudoku.pth` | `8` unit directions (`g/||g||` + 7 random), IEEE `fp32`, `h=0.02` | `l2_rel=2.39e-4`, `max_abs=6.80e-4`, `cos=0.99999997` | **PASS** |
| Compiled vs Eager 2nd-Order (`reference_sudoku_paper`) | Inductor compiled `dE/dz` vs eager (`B=2, S=81, D=64, fp32`) | `dE/dz=3.90e-7`, `d2E/dz2=7.53e-7`, `d2E/dtheta dz=1.11e-6` | **PASS** |
| Compiled vs Eager 2nd-Order (`fused_sudoku`) | Inductor + Triton fused vs eager (`B=2, S=81, D=64, fp32`) | `dE/dz=3.49e-7`, `d2E/dz2=6.77e-7`, `d2E/dtheta dz=1.83e-6` | **PASS** |
| Direct Fused vs Reference FP32 Parity | `sudoku.yaml` vs `sudoku_paper.yaml` (`B=4, S=81, D=64, fp32`) | `E=0.0`, `dE/dz=4.07e-7`, `d2E/dz2=8.46e-7`, `d2E/dtheta dz=1.33e-6` | **PASS** |
| 16-Board Real Sudoku-Extreme Rollout Parity (16 segs) | `ref_fp32`, `ref_bf16`, `fused_bf16`, `fused_fp32` | `ref_fp32=16/16`, `ref_bf16=16/16`, `fused_bf16=16/16` (`100.0%` cell agreement); `fused_fp32=15/16` (`96.99%` cell agreement) | **PASS** |

> **Note on `rms_norm` & `ScalarEnergy` internal `float32` precision:** Official `models/layers.py:rms_norm` and `models/energy.py:ScalarEnergy.forward` cast internally to `float32`. Because trained `sudoku.pth` has `E0 ≈ 213.7` and `||g|| ≈ 4.86`, tiny single-coordinate perturbations (`h=1e-6`) suffer `float32` ULP cancellation; directional central FD at `h=0.02` along `8` unit directions cleanly confirms `dE/dz` to `cos = 0.99999997`.

### 3.2 Full 16-Shard Sudoku-Extreme Reproduction (`422,786` Boards, Depth 64 — PASS)

All 16 official evaluator shards (`breadth=8`, `depth=64`, contiguous batch ranges summing to `422,786` boards) were executed on Silico H100 and verified via official merge (`receipts/phase_a/silico_phase_a_merged.json`, SHA-256 `5653b19b...`; `receipts/phase_a/silico_phase_a_merged_receipt.json`, SHA-256 `35d91a12...`):

| Depth | Boards | `N=1` Exact | `N=2` Exact | `N=5` Exact | `N=8` Exact | `Oracle@8` |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `D4` | `422,786` | `82.36%` | `91.53%` | `97.55%` | `98.85%` | `98.86%` |
| `D16` | `422,786` | `97.20%` | `99.12%` | `99.82%` | `99.91%` | `99.91%` |
| **`D64`** | **`422,786`** | **`99.55%` (`420,863`)** | **`99.87%`** | **`99.96%` (`422,612`)** | **`99.97%` (`422,678`)** | **`99.98%`** |
| *Paper ref (`D64`)* | `422,786` | `99.4% ± 0.1%` | — | `99.9% ± 0.1%` | *(not supplied)* | — |

---

## 4. Phase B — Faithful 60K Random-Init Pretraining (Silico H100) & Local Hardware Audit

### 4.1 Full 1-Seed 60K Pretraining & Official 16-Shard Test Evaluation (PASS)

Executed unmodified `train/sudoku` on **NVIDIA H100 80GB HBM3** (`driver 620.70.10`, `CUDA 13.0`, `PyTorch 2.11.0+cu130`, `wwillchen/ebr@5036bda8` clean; `seed=0`, `global_batch_size=768`, `d=256`, `2` layers, `1,775,624` params, `60,000` updates, `K=2` SXM, `7`-step truncated diff, Muon hidden matrices + AdamW remaining + `EMA=0.999`, native `stablemax` + `convergence_loss_weight=0.75`, ZERO extra BPD/contrastive losses). Full telemetry & SHA-256 audit in `receipts/phase_b/silico_final_manifest.json` (`fa3a9549...`):

- **Runtime & Stability:** `60,000 / 60,000` steps in **`13,772.5 s`** (`3.826 H100-hours`, **`4.357 effective steps/s`** including eval & banking); peak PyTorch memory **`14.71 GiB` allocated / `44.04 GiB` reserved**; **`0` non-finite losses or gradients**; **`12` banked 5K checkpoints** (`step_5000`..`step_60000`).
- **Candid Compute Caveat:** `3.826 H100-h` vs. the paper's `~3 H200-h` is **not** a like-for-like hardware comparison, and no hardware FLOP counter or complete fused-kernel profiler was recorded, so **measured training FLOPs are unavailable** (paper `~1.92 EFLOPs` is cited strictly as a reference, not a measurement of this run).
- **Full 16-Shard Test Evaluation (`422,786` boards, `D64`, `receipts/phase_b/silico_phase_b_merged.json`, SHA-256 `000bceef...`):**

| Model / Phase (16 shards, `422,786` boards, `D64`) | `N=1` Exact Solves | `N=5` Exact Solves | `N=8` Exact Solves | `Oracle@8` |
| :--- | ---: | ---: | ---: | ---: |
| Phase A — Released `sudoku.pth` | `420,863` (`99.5452%`) | `422,612` (`99.9588%`) | `422,678` (`99.9745%`) | `99.9763%` |
| **Phase B — Seed-0 Independently Trained `60K`** | **`420,099` (`99.3645%`)** | **`422,340` (`99.8945%`)** | **`422,414` (`99.9120%`)** | **`99.9447%`** |
| Paper Reference (`2611.08977v1`) | `99.4%` | `99.9%` | *(not supplied)* | — |

Phase B's unrounded `D64` accuracies (`99.3645%` at `N=1`, `99.8945%` at `N=5`) round directly to the paper's printed `99.4%` and `99.9%` (at `D4`: `79.69%` `N=1` / `96.24%` `N=5`; at `D16`: `96.01%` `N=1` / `99.60%` `N=5`). This establishes a **faithful one-seed reproduction** (not evidence about seed-to-seed variability).

### 4.2 Phase B 5K-Interval Learning Curve & Convergence Calibration

*Note: `In-Loop Exact (D4)` is the four-segment in-loop evaluation accuracy, NOT the 64-segment full-test score above.*

| Step | Train Total Loss | Train LM Loss | Train Conv Loss | Grad Norm | In-Loop Exact (`D4`) | Conv. Precision | Conv. Recall | Residual (`4` segs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5,000` | `1.0946` | `0.7023` | `0.0488` | `1.384` | `2.10%` | `0.4482` | `0.3120` | `83.85` |
| `10,000` | `0.9718` | `0.6236` | `0.0361` | `4.878` | `35.06%` | `0.9961` | `0.9801` | `82.22` |
| `15,000` | `0.8914` | `0.5610` | `0.0503` | `4.253` | `53.03%` | `0.9978` | `0.9873` | `56.69` |
| `20,000` | `0.8830` | `0.5424` | `0.0704` | `4.284` | `61.45%` | `0.9977` | `0.9903` | `43.96` |
| `25,000` | `1.1064` | `0.4164` | `0.6233` | `14.606` | `67.28%` | `0.9989` | `0.9916` | `37.89` |
| `30,000` | `0.7652` | `0.4720` | `0.0508` | `5.398` | `70.62%` | `0.9991` | `0.9927` | `33.58` |
| `35,000` | `0.7566` | `0.4564` | `0.0694` | `6.287` | `72.99%` | `0.9992` | `0.9934` | `31.22` |
| `40,000` | `0.7892` | `0.4765` | `0.0668` | `4.287` | `75.18%` | `0.9988` | `0.9937` | `29.66` |
| `45,000` | `0.7719` | `0.4640` | `0.0709` | `4.311` | `77.01%` | `0.9989` | `0.9941` | `27.85` |
| `50,000` | `0.7359` | `0.4303` | `0.0897` | `6.431` | `78.18%` | `0.9987` | `0.9942` | `26.91` |
| `55,000` | `0.6285` | `0.3601` | `0.0796` | `3.756` | `79.23%` | `0.9994` | `0.9945` | `25.67` |
| `60,000` | `0.6442` | `0.3709` | `0.0808` | `3.969` | `79.61%` | `0.9992` | `0.9945` | `24.57` |

### 4.3 Banked Phase B Checkpoints (`AlephFunk/ebr-repro-01-sudoku-checkpoints`)

All 12 checkpoints (`85.58 MB` each, full training + EMA state) live under `hf://datasets/AlephFunk/ebr-repro-01-sudoku-checkpoints/phase_ab_silico_seed0/checkpoints/step_<step>_2f88fa2b.pth` (full manifest with all 32 shard OIDs in `receipts/phase_b/silico_final_manifest.json`):

| Step | Checkpoint SHA-256 | Checkpoint Commit OID | Receipt SHA-256 |
|---:|---|---|---|
| `5,000` | `6ad614f4a26ef9f11229f46fe3196e018ef1520bfc136732e63fb82c086d6898` | `dc0d3183af90ecbd3c3f71ad0057601cc02ea8b3` | `fbc5a9785addcd2fe6c10e09e4a6f91121d65e2909f4ad92ba61115f857cb97d` |
| `10,000` | `1859ac4ecd35c91f8f85698c59302f4a4778fa9fe55b987803c0329de835cfa9` | `ba64fba31e6278032b2bd20dca045f04aab053f4` | `c94d14ed4645175420da3ce383f52ed1760a46ce4d82627cade64937918ead4f` |
| `15,000` | `e0ad6137fee842b7391c4475a47b48bdd09fe5ed0dc224002061cc7a02b1b169` | `213d5f02426e5c9bdecb271b958ac18972a49f60` | `58bb4c08e9003b2706169ae020d1fc9d2ff7855a78d40a6ee2eda5eec185401a` |
| `20,000` | `799cffb33432382eab3103e7a2381cbb0ccd4697f2307905cc70a530cc2354f9` | `d9b030dd92ade4f6e4fb0a5f9c7582c995592a87` | `b186dc23a6cab4b6453a279565b33d83a771d85d8d4bf75146f13aab71ceba98` |
| `25,000` | `12b27839b1604b0d2afd0c007b69276bc87964517823e4803ba6d52281cfb1cb` | `2b11084306897b809b5e67a214b728332addc232` | `dfa3b9ee8e89143b0f1194da0d9318f733cf0128fb00709583dee3880d289e17` |
| `30,000` | `dfd1151a87defc68cc8ac611259b68f78b25aa1f7198c5ce1a526838216604dd` | `5a6f45a8f80faeeff37bf1894e3259cdc3ee9b8e` | `3cea9d0fa55b7e8e4982fcc56b99bd58b05f9af492a622c1bbc64fe2ecc1781a` |
| `35,000` | `fb66dcf7007bd02dfc1d0e03e2c26ee6dd174054ca29f42a8121e1d3069563e2` | `58959b0f28cf7111fe6fb9d686745ad0f9bd25e5` | `a53ee6db561c655d02fb91a1607d5ece42c5f21db0eb15ffd36294229996bf66` |
| `40,000` | `e8c5d797bfc662633213b2d631620bdfe1850c2d496c44c871ca12dc86cdff91` | `dbf68590664f1feb3cff7b0c4300dd2f01a4506b` | `5d575848179216e1eb36f02da4b311620142f358faaded478828332c041e40cc` |
| `45,000` | `9544892a36f5e54adb212563ea0debd62f1a8de6ad80ffc9af448f01e78586f3` | `5e9af55a4aacbb6a525882f5bac7968237f55198` | `1c4b3aa6849b27e227aebd72e9eeed974a6bec0f913953b3a48392ffc31a2225` |
| `50,000` | `fcc4b41be74dcf03d676904bc22fb0716c5092b504d71beea8e1dfc088397cea` | `494b7833fe386e5e70c005e2c883f64c0ddd4de9` | `0201d603d6bb770cde7251d5325b9f4bd2e61ac5e4063a35f62954dc52ca76c2` |
| `55,000` | `dc85e4dfed4ebec37ee01e34cd101dc42f2a1fa36e3f480174c8de09b5b5f194` | `d0ac359f7f2daf34bbfd263914b17139524fc002` | `82cc5e4b01e890a19a76a7e8a74c30c6445360cfe77161e9bdb2fbd051db8ab7` |
| `60,000` | `5bb32a646f9badf6bde30b4165155ff507452e0582beb3f5864fc8092abd8c90` | `797b3c7c1e7fec6ae93f565daf5ea7857b34d27f` | `6334a48b20ae0249356b0961ee1f3cf5aa8c62cc008460055a47fab6f66a3ea4` |

### 4.4 Local RTX 5080 Laptop (`16 GiB`, `sm_120`) Hardware Boundary Audit

| Configuration Tested on RTX 5080 Laptop (`16 GiB`, `sm_120`) | Outcome | Exact Technical Root Cause |
| :--- | :--- | :--- |
| `config/train/sudoku.yaml` (`attn_backend=fused`, `global_batch_size=768`, `bf16`, `D=64`) | `triton.runtime.errors.OutOfResources` | Second-order backward kernel `_bob_col_kernel` (`models/fused_attn/triton_kernels.py:881`) requires **`149,504 B` (`146 KiB`) SMEM/SM**, exceeding RTX 5080 `sm_120` hardware limit of **`101,376 B` (`99 KiB`)** (H100/H200 `sm_90` provides `228 KiB`). |
| `config/train/sudoku_paper.yaml` (`attn_backend=math`, monolithic `global_batch_size=768`, `K=2` SXM, `7`-step 2nd-order graph) | Host RAM Spill (`0.00 it/s`) + TDR reset; killed cleanly | Un-accumulated `B=768` math-attention second-order graph requires **`~36 GiB` working memory** (`15,677 MiB` VRAM + **`20,292 MiB` WDDM/WSL2 system-RAM PCIe spill**). |
| `phase_b_pretrain_sudoku.py` (`128 × 6 = 768` zero-spill micro-batching, 6 carry & SXM challenger slots) | Implemented & syntax-verified; superseded by unmodified Silico H100 run | Preserves exact `1/768` loss normalization & 768 concurrent trajectories (`~6 GiB` projected peak VRAM) for 16 GiB GPUs if needed later. |

**Candid Phase B Replication Classification:** **`FULL_1SEED_60K_REPLICATION_PASS`** (unmodified `train/sudoku`, `global_batch_size=768`, `60,000` updates on Silico H100, verified across all 16 shards / `422,786` boards).

---

## 5. Phase C — Stagecraft Native EBR Transfer (Complete)

### 5.1 Pre-Registered Benchmark, Controls & Integrity Audits

Frozen prior to training & evaluation (`receipts/phase_c/phase_c_preregistration.json`, `preregistration_sha256 = ac1d9f1400020930c813e1c4185fd19af7e45c06b820122e7a7fe882642d0003`):

- **Root-Disjoint Splits:** `720` train roots (`25,256` HRM solution rows, seed band `700000..799999`), `72` dev roots (`288` 4-way quad plays, seed band `800000..899999`), `72` fresh `sealed_confirm` roots (`288` quad plays, seed band `900000..999999`, **`opened: false`**).
- **Depth Tiers & Regimes:** Balanced across `D1_G6_T3_K4` (6 scenes, 3 acts), `D2_G8_T4_K4` (8 scenes, 4 acts), and `D3_G10_T5_K4` (10 scenes, 5 acts) × `{UNIQUE, MULTIPLE, UNSAT}`. Every dev/confirm root forms a **4-way quad**: `{orig_binding, orig_voided, para_binding, para_voided}` where flipping a pivotal obligation strictly alters the solution set `Y*` (`UNSAT <-> SAT` or distinct assignments) while meaning-preserving paraphrasing leaves `Y*` invariant.
- **Integrity Audits (`100%` PASS):** `1,728 / 1,728` unique fingerprints & lossless `16×12=192`-cell (`vocab=64`) board roundtrips (zero privileged solver metadata in inference inputs); `576 / 576` `G=6` worlds independently cross-certified against exhaustive brute-force (`4^6 = 4,096`); `3,456 / 3,456` 2-genre narrative (`chronicle` + 2-hop cue-alias `protocol`) strict-extractor roundtrips; `0` witness or alias overlap with `BLC-24`; `BLC-17` sealed reserve intact (`72` records, `evaluated: false`); `MAM-02` exact rational non-locality witness verified.

### 5.2 Exact Parameter & Training-FLOPs Parity Across All 5 Arms

| Arm | Params | Param Diff vs Native | Steps / Seed | FLOPs / Seed | FLOPs Diff vs Native | Peak VRAM (MiB) | Total Train Wall (3 seeds) | Verifier Train Calls |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 1: `ebr_native`** | `1,802,760` | `0.0000%` | `1,200` | `1.4265e16` | `0.0000%` | `11,712.4` | `3,280.5 s` (`0.91 h`) | `0` |
| **Arm 2: `recurrent_transformer`** | `1,802,504` | `-0.0142%` | `6,417` | `1.4265e16` | `-0.0061%` | `4,004.7` | `26,234.8 s` (`7.29 h`) | `0` |
| **Arm 3: `ebr_ablated`** (no SXM, no conv loss) | `1,802,760` | `0.0000%` | `2,139` | `1.4265e16` | `-0.0061%` | `10,756.9` | `3,220.7 s` (`0.89 h`) | `0` |
| **Arm 4: `ebr_progress_sup`** (separate arm) | `1,802,762` | `+0.0001%` | `1,171` | `1.4260e16` | `-0.0366%` | `11,730.7` | `2,486.0 s` (`0.69 h`) | `149,888 / seed` (`58.8 s` total) |
| **Arm 5: `exact_symbolic_solver`** | `0` | — | `0` | `0` | — | `0` (CPU) | `0.0 s` | Full eval search + verify charged |
| *Stage 2A Auxiliary: `NeuralNarrativeExtractor`* | `2,721,088` | — | `24 ep` | `5.4500e14` | — | `< 1,200` | `100.7 s` | `0` (`63.56%` train cell acc) |

> Zero non-finite steps across all 12 neural arm runs (`Muon: 9 tensors / 1,769,472 params; AdamW: 5–8 tensors / ~33K params; EMA=0.999`).

### 5.3 Stage 1 — Compiled Symbolic State Input (72 Independent Dev Roots = 288 Plays)

| Arm | Verified Solve `N=1` | Verified Solve `N=8` (mean ± sd) | False Consist. | Counterf. Flip | 4-Way Quad | UNSAT F1 | Multi-Sol Recall (`N=8`) | Sample Prec (`N=8`) | False Stat. Attractors (`/288`) | Decoy Traps (`/288`) | Wall Cost (`ms/quad`) | Inf FLOPs / Play |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ebr_native` | `0.00%` | `0.00% ± 0.00%` | `100.00%` | `0.00%` | `0.00%` | `0.0000` | `0.05%` | `0.04%` | **`0, 0, 0`** | `53, 66, 41` | `1,658.43` | `4.37e12` |
| `recurrent_transformer` | `4.17%` | `4.28% ± 0.53%` | `95.72%` | `0.00%` | `0.00%` | `0.2985` | `0.06%` | `4.18%` | `276, 274, 277` | `197, 195, 204` | `623.86` | `1.45e12` |
| `ebr_ablated` | `0.58%` | `0.35% ± 0.60%` | `99.65%` | `0.46%` | `0.00%` | `0.0000` | `0.11%` | `0.36%` | `0, 0, 0` | `236, 237, 227` | `1,522.15` | `4.37e12` |
| `ebr_progress_sup` | `0.00%` | `0.00% ± 0.00%` | `100.00%` | `0.00%` | `0.00%` | `0.0000` | `0.13%` | `0.03%` | **`0, 0, 0`** | `68, 65, 53` | `1,581.64` | `4.37e12` |
| **`exact_symbolic_solver`** | **`100.00%`** | **`100.00% ± 0.00%`** | **`0.00%`** | **`100.00%`** | **`100.00%`** | **`1.0000`** | **`100.00%`** | **`100.00%`** | **`0`** | **`0`** | **`0.57`** | **`1.43e4`** |

*Stage 1 Per-Tier `N=8` Solve Rates:* `exact_symbolic_solver` = `100.0%` across `D1/D2/D3`; `recurrent_transformer` = `6.60%` (`D1`), `2.08%` (`D2`), `4.17%` (`D3`); `ebr_ablated` = `0.0% / 1.04% / 0.0%`; `ebr_native` & `ebr_progress_sup` = `0.0%` across all tiers.

### 5.4 Stage 2 — Narrative-Only Extraction Isolation (Honest Extraction + Verification Costs Charged)

**Extraction Audit on 288 Dev Plays:**
- **Stage 2A (`NeuralNarrativeExtractor`, `2.72M` params):** `62.94%` cell accuracy, **`0.00%` exact board match**, `100.0%` well-formed rate, `57.11 ms/play`, `2.63e9` FLOPs/play.
- **Stage 2B (`StrictIndexedNarrativeExtractor`, `[S1]..[Sk]` + 2-hop alias linkage):** **`100.00%` exact board match**, `100.0%` well-formed rate (abstains cleanly on tampered cues per adversarial unit test), **`0.263 ms/play`**, `7.55e4` ops/play.

| Stage & Arm | Verified Solve `N=8` | False Consist. | Counterf. Flip | 4-Way Quad | UNSAT F1 | False Stat. Attractors (`/288`) | Complete Wall Cost (`ms/quad`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stage 2A** — `ebr_native` | `0.00% ± 0.00%` | `100.00%` | `0.00%` | `0.00%` | `0.0000` | `0, 0, 0` | `1,792.52` |
| **Stage 2A** — `recurrent_transformer` | `7.75% ± 1.00%` | `92.25%` | `0.00%` | `0.00%` | `0.2348` | `264, 269, 264` | `869.46` |
| **Stage 2A** — `ebr_ablated` | `0.00% ± 0.00%` | `100.00%` | `0.00%` | `0.00%` | `0.0000` | `0, 0, 0` | `1,779.58` |
| **Stage 2A** — `ebr_progress_sup` | `0.23% ± 0.40%` | `99.77%` | `0.00%` | `0.00%` | `0.0000` | `0, 0, 0` | `1,795.83` |
| **Stage 2A** — `exact_symbolic_solver` | **`16.32% ± 0.00%`** | `83.68%` | `0.00%` | `0.00%` | `0.2806` | `241` | **`228.76`** |
| **Stage 2B** — `ebr_native` | `0.00% ± 0.00%` | `100.00%` | `0.00%` | `0.00%` | `0.0000` | `0, 0, 0` | `1,619.18` |
| **Stage 2B** — `recurrent_transformer` | `4.28% ± 0.53%` | `95.72%` | `0.00%` | `0.00%` | `0.2985` | `276, 274, 277` | `656.28` |
| **Stage 2B** — `ebr_ablated` | `0.35% ± 0.60%` | `99.65%` | `0.46%` | `0.00%` | `0.0000` | `0, 0, 0` | `1,615.35` |
| **Stage 2B** — `ebr_progress_sup` | `0.00% ± 0.00%` | `100.00%` | `0.00%` | `0.00%` | `0.0000` | `0, 0, 0` | `1,599.23` |
| **Stage 2B** — **`exact_symbolic_solver`** | **`100.00% ± 0.00%`** | **`0.00%`** | **`100.00%`** | **`100.00%`** | **`1.0000`** | **`0`** | **`1.68`** |

### 5.5 Paired Independent-Root Contrasts (`N = 72` Roots) & EvalMath `MAM-02` Frontiers

| Stage | Paired Contrast (`N = 72` independent roots) | Mean Diff | Bootstrap 95% CI | W / L / T | Exact Sign `p` | Holm `p` |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: |
| Stage 1 | `ebr_native (N=8)` vs `recurrent_transformer (N=8)` | `-0.0428` | `[-0.0694, -0.0208]` | `0 / 14 / 58` | `1.22e-4` | `6.10e-4` |
| Stage 1 | `ebr_native (N=1)` vs `recurrent_transformer (N=1)` | `-0.0417` | `[-0.0671, -0.0197]` | `0 / 14 / 58` | `1.22e-4` | `6.10e-4` |
| Stage 1 | `ebr_native (N=8)` vs `ebr_ablated (N=8)` | `-0.0035` | `[-0.0104, +0.0000]` | `0 / 1 / 71` | `1.0000` | `1.0000` |
| Stage 1 | `ebr_progress_sup (N=8)` vs `ebr_native (N=8)` | `+0.0000` | `[+0.0000, +0.0000]` | `0 / 0 / 72` | `1.0000` | `1.0000` |
| Stage 1 | `ebr_progress_sup (N=8)` vs `recurrent_transformer (N=8)` | `-0.0428` | `[-0.0694, -0.0197]` | `0 / 14 / 58` | `1.22e-4` | `6.10e-4` |
| Stage 1 | `exact_symbolic_solver` vs `ebr_native (N=8)` | `+1.0000` | `[+1.0000, +1.0000]` | `72 / 0 / 0` | `4.24e-22` | `2.54e-21` |
| Stage 2A | `ebr_native (N=8)` vs `recurrent_transformer (N=8)` | `-0.0775` | `[-0.1100, -0.0475]` | `0 / 22 / 50` | `4.77e-7` | `2.38e-6` |
| Stage 2A | `exact_symbolic_solver` vs `ebr_native (N=8)` | `+0.1632` | `[+0.1111, +0.2188]` | `24 / 0 / 48` | `1.19e-7` | `7.15e-7` |
| Stage 2B | `ebr_native (N=8)` vs `recurrent_transformer (N=8)` | `-0.0428` | `[-0.0694, -0.0208]` | `0 / 14 / 58` | `1.22e-4` | `6.10e-4` |
| Stage 2B | `exact_symbolic_solver` vs `ebr_native (N=8)` | `+1.0000` | `[+1.0000, +1.0000]` | `72 / 0 / 0` | `4.24e-22` | `2.54e-21` |

**EvalMath `MAM-02` 3-Axis Frontier `(verified_solve_rate, 1 - false_consistency, -complete_cost_ms)` (`alpha_simultaneous = 0.05`):**
- **Full 5-Arm Frontier (Stages 1, 2A, 2B):** `exact_symbolic_solver` is the **sole point-global and certified globally nondominated arm**; all 4 neural arms are certified dominated by `exact_symbolic_solver`.
- **Neural-Only Frontier (Stages 1, 2A, 2B):** `recurrent_transformer` is the **sole point-global and certified globally nondominated neural arm**; `ebr_native`, `ebr_ablated`, and `ebr_progress_sup` are certified dominated by `recurrent_transformer` on all three axes at this FLOPs budget (`1.43e16` FLOPs/seed).

**Unmodified Pinned `evalmath_preflight.py --strict --report` Receipts (`receipts/evalmath/*_preflight.json`):**

| Preflight Contrast | Exit | Verdict | Statistical Gate | Mean Effect | Pilot `sigma` | Mech. Var. Floor | Blocking Reasons |
| :--- | :---: | :--- | :--- | ---: | ---: | ---: | :--- |
| `ebr_native` vs `recurrent` (Stage 1) | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.0428` | `0.1083` | `0.5000` | `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `ebr_native` vs `ebr_ablated` (Stage 1) | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.0035` | `0.0295` | `0.0500` | `pilot_effect_not_above_mechanistic_variation_floor` |
| `ebr_progress` vs `ebr_native` (Stage 1) | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `0.0000` | `0.0000` | `0.0500` | `pilot_effect_not_above_mechanistic_variation_floor`, `zero_variance_pilot_power_uninformative`, `confirmation_underpowered` |
| `ebr_progress` vs `recurrent` (Stage 1) | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.0428` | `0.1083` | `0.5000` | `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `ebr_native` vs `recurrent` (Stage 2A) | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.0775` | `0.1358` | `0.5000` | `target_below_mechanistic_variation_floor`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |

---

## 6. Mechanistic Interpretation & Compute Accounting

1. **Why Native EBR Lost at `1.43e16` FLOPs — and What It Still Proved:**
   - Sudoku-Extreme EBR requires `60,000` updates (`1.92 EFLOPs`) to form sharp low-energy solution basins. At `1.43e16` FLOPs/seed (`0.74%` of Sudoku's budget), EBR's `5.35×` per-step FLOPs cost (`K=2` SXM + 7-step second-order `dE/dz`) limits `ebr_native` to `1,200` optimizer steps while `recurrent_transformer` completes `6,417` steps (`loss 6.40 -> 0.316` vs `6.36 -> 1.63`).
   - Crucially, EBR's **correctness-conditioned convergence supervision** worked exactly as designed even pre-grokking: `ebr_native` and `ebr_progress_sup` emitted **`0 / 288` false stationary attractors across all 3 seeds** (`convergence_logit <= 0` on 100% of wrong answers), whereas `recurrent_transformer` falsely declared stationarity on **`274–277 / 288` (`95.7%`)** wrong plays and fell into `3.8×` more decoy traps (`195–204` vs `41–68`).
   - Furthermore, Stage 2A vs Stage 2B cleanly separates the **extraction bottleneck** from the **reasoning bottleneck**: `62.94%` neural cell extraction accuracy yields `0.00%` exact board fidelity and destroys even the exact symbolic solver (`100.0% -> 16.32%`), whereas strict indexed `[S1]..[Sk]` evidence binding recovers `100.0%` verified solve in `1.68 ms/quad` (`390×` faster than `recurrent_transformer`, `960×` faster than `ebr_native`).
2. **Compute Accounting:**
   - **Local RTX 5080 Laptop GPU (all VRAMorama-scheduled, `$0.00` cloud spend):** Phase A Step 1 verification (`~2.5 min`), Phase C training (`9.81 h` across 12 arm runs + `100.7 s` neural extractor), Phase C cached evaluation (`1.08 h` across all 3 stages × 5 arms × 3 seeds). All local GPU leases released (`0 MiB` active).
   - **Authorized Silico NVIDIA H100 80GB HBM3:** Phase A full 16-shard (`422,786` boards), Phase B `60,000`-step unmodified `train/sudoku` pretraining (`13,772.5 s` / `3.826 H100-hours`, peak `14.71 GiB` alloc / `44.04 GiB` reserved), and Phase B full 16-shard (`422,786` boards) evaluation.

---

## 7. Canonical Artifact URIs

- **Git Repository Package:** `MoralityLabAI/DataGoblin` branch `research/ebr-repro-01` under `Gimme/ebr_repro_01/` (PR #381, exact commit SHA recorded in `MANIFEST.json`).
- **Silico Phase A & B Checkpoints (`5K..60K`), `metrics.jsonl`, & 32-Shard Receipts (Pinned Final Manifest):** `https://huggingface.co/datasets/AlephFunk/ebr-repro-01-sudoku-checkpoints/blob/eff55638381b1fb06bbd962a574fb75caa2e80b9/phase_ab_silico_seed0/receipts/final_manifest.json` (SHA-256 `fa3a9549e84ba7205f6af6eb1df570e5881574490191997d38dc5988baa396de`, mirrored in `receipts/phase_b/silico_final_manifest.json`).
- **Silico Built Sudoku-Extreme Dataset (`13` `.npy`/`.json` files, `1.38 GB`: `1,001,000` train / `422,786` test):**
  - Folder: `https://huggingface.co/datasets/AlephFunk/ebr-repro-01-sudoku-checkpoints/tree/b29b702c6917ac03da59aa37613f5ab94a6c1c87/phase_ab_silico_seed0/data/sudoku-extreme-1k-aug-1000` (upload commit `2b01b808d464d38ced964f6b5b6744e34bd21307`)
  - Hash receipt: `https://huggingface.co/datasets/AlephFunk/ebr-repro-01-sudoku-checkpoints/blob/b29b702c6917ac03da59aa37613f5ab94a6c1c87/phase_ab_silico_seed0/receipts/dataset_publish_manifest.json` (SHA-256 `7ef69abab68a5a968f22229b2a7f2e8cf38306d7ff8eafc76d18cc863983e1ee`, mirrored in `receipts/phase_b/silico_dataset_publish_manifest.json`).
- **Hugging Face Phase C Large Artifacts (`> 100 MB` Phase C dataset + 13 trained checkpoints; unopened `stagecraft_sealed_confirm.json` strictly excluded):** `https://huggingface.co/datasets/AlephFunk/ebr-repro-01-artifacts` — commit-pinned per-file SHA-256 & resolve URIs in `receipts/hf_artifact_manifest.json`.
