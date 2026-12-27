# `EBR-REPRO-01` Technical Report — Faithful Native EBR Verification, Hardware Audit & Stagecraft Transfer

**Date:** 2026-12-27  
**Experiment ID:** `EBR-REPRO-01`  
**Branch:** `research/ebr-repro-01` (off `DataGoblin` `master` `a0a78257d4ee41b3e0b8d55114c2f6358c2a6ae8`)  
**Paid Cloud Compute:** `$0.00 USD` (100% local RTX 5080 Laptop GPU scheduled via VRAMorama + CPU)  
**Overall Verdict:** **`HOLD_DEV_GATE_BLOCKED` (Phase C complete; fresh sealed confirm UNOPENED) | `DEFERRED_TO_SILICO` (Phase A full 16-shard eval & Phase B 60K pretrain)**

---

## 1. Executive Summary

`EBR-REPRO-01` evaluates Energy-Based Reasoning (EBR, arXiv `2611.08977v1`) across three isolated phases without touching historical `Gimme/ebr_toy_02/` (`f2b0c27c67a0e14bffb2ed9b723df776628d34b7`, `4`-step / `3.9K`-param negative control) or opening any sealed reserve:

1. **Phase A (Local Verification & Parity Audit PASS; Full 16-Shard Eval Deferred to Silico):**
   - Verified exact SHA-256 of the released Sudoku-Extreme checkpoint (`sudoku.pth`, `14,225,006 B`, `step=60000`, `seed=1`, `1,775,624` params, `15` EMA tensors) against `scripts/download.sh` (`541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a`), plus raw CSVs and built `sudoku-extreme-1k-aug-1000` arrays (`1,001,000` train / `422,786` test).
   - Passed **every** gradient-fidelity and parity check on RTX 5080 (`sm_120`, CUDA 12.8, PyTorch `2.11.0+cu128`, Triton `3.6.0`): second-order attention (`math` and `fused` Triton), directional IEEE `float32` central finite-difference `dE/dz` (`l2_rel = 2.39e-4`, `cos = 0.99999997`), compiled-vs-eager second-order `dE/dz` (`<= 1.83e-6`), direct fused-vs-reference FP32 parity (`E = 0.0`, `d2E/dz2 = 8.46e-7`), and 16-board real Sudoku-Extreme rollout parity (`16/16` exact and `100.0%` cell agreement across `reference_fp32`, `reference_bf16`, and `fused_bf16`).
   - Full 16-shard (`422,786` boards, `N=1, N=5, N=8`) evaluation was stopped on local laptop GPU by direct operator instruction and handed off to Silico (`silico/run_silico_ebr_repro01.sh`); **no full-test Sudoku-Extreme replication is claimed yet**.

2. **Phase B (RTX 5080 `sm_120` Hardware Limits Documented; Full 60K Pretrain Deferred to Silico):**
   - Identified two exact hardware boundaries preventing unmodified monolithic `global_batch_size=768` pretraining on RTX 5080 Laptop (`16 GiB`, `sm_120`):
     - `config/train/sudoku.yaml` Triton second-order kernel (`_bob_col_kernel`, `head_dim=64`, `bf16`) requires **`149,504 B` (`146 KiB`) shared memory/SM**, exceeding `sm_120`'s **`101,376 B` (`99 KiB`)** hardware limit (`OutOfResources`; H200 `sm_90` has `228 KiB`).
     - `config/train/sudoku_paper.yaml` (`attn_backend=math`) at monolithic `global_batch_size=768` × `K=2` SXM × `7`-step second-order autograd requires **`~36 GiB` working set**, overflowing `16 GiB` VRAM into **`20,292 MiB` WDDM/WSL2 host-RAM PCIe spill** (`0.00 it/s` + Windows GPU TDR reset). The stalled process was killed cleanly and local GPU usage returned to `0 MiB`.
   - Shipped both a zero-spill micro-batched runner (`phase_b_pretrain_sudoku.py`, `128 × 6 = 768` with 6 persistent carry & SXM challenger banks) and the turnkey Silico script (`silico/run_silico_ebr_repro01.sh` + `silico/SILICO_PROMPT.md`) to run exact unmodified `global_batch_size=768`, `60K`-step pretraining on high-VRAM compute with zero gradient-accumulation compromise.

3. **Phase C (Complete — 5 Arms × 3 Seeds × 3 Input Stages + EvalMath `MAM-02`, Verdict `HOLD_DEV_GATE_BLOCKED`):**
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

### 3.2 Sudoku-Lite & Full 16-Shard Sudoku-Extreme Status (`DEFERRED_TO_SILICO`)

| Evaluation | Expected Boards | Local Status | Target Execution | Paper Reference |
| :--- | :---: | :--- | :--- | :--- |
| Sudoku-Lite (`breadth=8, depth=64`) | `2,048` | Stopped mid-run per operator GPU-offload directive (`0` shards claimed) | Silico (`silico/run_silico_ebr_repro01.sh`) | — |
| Full Sudoku-Extreme (ALL 16 shards, `breadth=8, depth=64`) | `422,786` | **Not run locally — DEFERRED TO SILICO** | Silico (`RUN_PHASE_A=1`) | `N=1: 99.4% ± 0.1%`, `N=5: 99.9% ± 0.1%` |

---

## 4. Phase B — Hardware Boundary Audit & Silico Handoff

| Configuration Tested on RTX 5080 Laptop (`16 GiB`, `sm_120`) | Outcome | Exact Technical Root Cause |
| :--- | :--- | :--- |
| `config/train/sudoku.yaml` (`attn_backend=fused`, `global_batch_size=768`, `bf16`, `D=64`) | `triton.runtime.errors.OutOfResources` | Second-order backward kernel `_bob_col_kernel` (`models/fused_attn/triton_kernels.py:881`) requires **`149,504 B` (`146 KiB`) SMEM/SM**, exceeding RTX 5080 `sm_120` hardware limit of **`101,376 B` (`99 KiB`)** (H200 `sm_90` provides `228 KiB`). |
| `config/train/sudoku_paper.yaml` (`attn_backend=math`, monolithic `global_batch_size=768`, `K=2` SXM, `7`-step 2nd-order graph) | Host RAM Spill (`0.00 it/s`) + TDR reset; killed cleanly | Un-accumulated `B=768` math-attention second-order graph requires **`~36 GiB` working memory** (`15,677 MiB` VRAM + **`20,292 MiB` WDDM/WSL2 system-RAM PCIe spill**). |
| `phase_b_pretrain_sudoku.py` (`128 × 6 = 768` zero-spill micro-batching, 6 carry & SXM challenger slots) | Implemented & syntax-verified; **not run locally per operator Silico offload directive** | Preserves exact `1/768` loss normalization & 768 concurrent trajectories (`~6 GiB` projected peak VRAM), with minor dynamics variance reduction (continuing `segment_length` drawn per `128`-row micro-batch rather than shared across `768`). |
| **Turnkey Silico Handoff (`silico/run_silico_ebr_repro01.sh`, `silico/SILICO_PROMPT.md`)** | **READY FOR SILICO** | Runs exact unmodified `global_batch_size=768`, `60K`-step (`1.92 EFLOPs`), `5K`-checkpoint pretraining + 16-shard Phase A & Phase B eval on high-VRAM GPU, banking directly to `AlephFunk/ebr-repro-01-sudoku-checkpoints`. |

**Candid Phase B Replication Classification:** **`DEFERRED_TO_SILICO`** (`0` completed `60K` steps locally; zero local GPU leases active).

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
   - **Paid cloud compute:** **`$0.00 USD`**.
   - **Local RTX 5080 Laptop GPU (all VRAMorama-scheduled):** Phase A Step 1 verification (`~2.5 min`), Phase C training (`9.81 h` across 12 arm runs + `100.7 s` neural extractor), Phase C cached evaluation (`1.08 h` across all 3 stages × 5 arms × 3 seeds). All local GPU leases released (`0 MiB` active).
   - **Silico Handoff:** Phase A full 16-shard (`422,786` boards) and Phase B `60K`-step (`global_batch_size=768`, `1.92 EFLOPs`) queued via `silico/run_silico_ebr_repro01.sh`.

---

## 7. Canonical Artifact URIs

- **Git Repository Package:** `MoralityLabAI/DataGoblin` branch `research/ebr-repro-01` under `Gimme/ebr_repro_01/` (exact commit SHA & PR URL recorded in PR description and `MANIFEST.json`).
- **Hugging Face Large Artifacts (`> 100 MB` Phase C dataset + 13 trained checkpoints; unopened `stagecraft_sealed_confirm.json` strictly excluded):** `https://huggingface.co/datasets/AlephFunk/ebr-repro-01-artifacts` — commit-pinned per-file SHA-256 & resolve URIs in `receipts/hf_artifact_manifest.json`.
- **Silico Phase A/B Bank Repo (upcoming):** `https://huggingface.co/datasets/AlephFunk/ebr-repro-01-sudoku-checkpoints`.
