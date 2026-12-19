# BASIL-GAUNTLET-01 Protocol: Nested Recurrence, Compactification, and Causal State Transport

**Date:** 2026-12-10  
**Hardware Target:** NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM, Ampere SM86), Windows 11, 23.77 GiB RAM, Python 3.12.5, PyTorch 2.7.1+cu126.  
**Wall-Clock Budget:** 8-hour ceiling, batch size 1, atomic JSONL resumption, zero paid API calls, frozen weights only.

## 1. Pinned Upstream & Internal Provenance

| Repository / Checkpoint | Exact Commit / Revision | Role |
| --- | --- | --- |
| `Rhine-AI-Lab/basil` | `e3a743a21e294576e3daacb8799cbf51a4f2185c` | Upstream inference source & native update equations |
| `Rhine-AI/basil-1b` | `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` | Primary target (`1,000,251,648` params, safetensors SHA-256 `6de4d8a5...`) |
| `Rhine-AI/basil-1b-tsd` | `d7b35d413d3fcb9c174b7e52e7dcd61f161af283` | Temporal Self-Distillation target (SHA-256 `5a071aa9...`) |
| `MoralityLabAI/LoopedTransformers` | base `68eb6f1c2cca99809e83142f6802c429decb6d3a`, branch `research/basil-gauntlet-01` | Native runtime adapter, LoopScope instrumentation, LSA catalog registration |
| `MoralityLabAI/BPD` | base `85010e6fa516d3313508ce380a2ffe994c8a75f2`, branch `research/basil-gauntlet-01` | FDN-06 causal state transport & fixed-point / stopping analysis |
| `MoralityLabAI/DataGoblin` | base `f76c5ada1a2f85c92c60a29e611965652faa1c94`, branch `research/basil-gauntlet-01` | 8-domain exact-verifier capability gauntlet & architecture comparison |

## 2. Scientific Objective & Hypotheses

Determine how **Basil-1B** distributes computational state across three nested dynamical pathways:
1. **Recurrent Transformer Depth** (`P2 C5^r D7`, default `r = 4`, noise-initialized scratchpad + `DiagonalWrite` prelude injection, no loop-iteration clock).
2. **Discrete Block Denoising** ($B = 32$ token blocks, log-linear uniform-state noise schedule $\alpha_t = \varepsilon + (1-\varepsilon)(1-t)$ with commitment mask $M_t$).
3. **Cross-Denoising Loophole Self-Conditioning** (`LoopholeNorm` feeding pre-`FinalNorm` coda output $L_{t-1}$ back into pass $t$ token embeddings).

Compare Basil's architecture and empirical compactification against **Inkling-2-Mini** (`P6 C12^3 D6`, historical comparator only — exceeds 4 GiB VRAM) and **DG Aleph-1B** (`P1 (A5 B5)^r Y2^s D1`, architecture spec + blocked untrained 10M pilot).

## 3. Experimental Stages & Admission Rules

### Stage A — Native Ampere Runtime & Profiling
- Pure-PyTorch eager BF16 engine (`PyTorchBlockEngine`) without Hopper SM90 FP8 kernels, Linux Triton, or CUDA graphs.
- Context allocation sweep: `256, 512, 1024, 2048` tokens (both preallocated static and dynamic KV cache).
- Decoding modes: `stepwise`, `lossless` (Mix-Order SSD), `prefix_eb`, `gated_of`, `ancestral`.
- Separate experimental `int8_weight_only` arm strictly quarantined from reference BF16 results.
- Repeat verification on `Rhine-AI/basil-1b-tsd`.
- **Parity Gate:** Exact numerical parity (`0.0` max abs diff on logits and latents across pass 0 & pass 1 under matched RNG) against upstream `BasilInference`.

### Stage B — LoopScope Integration
- Canonical address tuple: `(block_index, denoising_pass, recurrent_visit, physical_layer, token_position, register)`.
- Captured sites: `prelude_out`, `core_in`, `core_write_in`, `core_out`, `coda_in`, `coda_out`, `loophole_in`, `loophole_out`, `token_logits`, `prefix_cache_boundary`.
- Verify physical parameter sharing by `module id` and weight `data_ptr()` across all visits `r = 0..3`.
- Compact metrics by default (`loop_metrics.jsonl`); full tensors retained only for 2 replay fixtures (`fixtures/`).

### Stage C — 8-Domain Exact-Verifier Capability Gauntlet
- **16 active `gauntlet_dev` roots per domain (128 total)** + **16 reserved `confirmatory_reserved` roots per domain (128 sealed untouched)** with SHA-256 roster locks.
- Domains (exact verifiers only, zero proxy scores):
  1. `arithmetic_gsm8k` (`openai/gsm8k` test split, exact rational/integer equality)
  2. `math500` (`HuggingFaceH4/MATH-500` test split, exact normalized math/fraction equality)
  3. `pointer_chasing` (depths `2, 4, 6, 8` permutation graphs, exact target node match)
  4. `boolean_world_repair` (4-variable XOR/OR/anchor minimal-Hamming repair, exact SAT + minimality check)
  5. `algorithmic_fsm` (DataGoblin `rlt_gym` compatible multi-step register machine, exact integer match)
  6. `storyworld_hidden_state` (DataGoblin `Agonist` compatible 4-event state tracker with distractors, exact `deploy`/`hold` check)
  7. `lean_proof_step` (real local Lean 4.34.1 compilation + `#print axioms` audit rejecting `sorry` and non-standard axioms)
  8. `code_mbpp_humaneval` (real MBPP sanitized + HumanEval tasks executed in isolated `python -I` subprocess with 5s timeout)
- Both `think=True` (reasoning) and `think=False` (short-answer) modes evaluated.
- Failure taxonomy: `verified_pass`, `truncation`, `malformed_output`, `timeout`, `repeated_text`, `verifier_failure`.
- Local comparison arms: `Qwen3.5-0.8B-Instruct` (BF16) and `Qwen3-1.7B` (BF16 / labeled CPU fallback). Blocked arms (`Baby-Goblin`, `DG Aleph-1B`, `Inkling-2-Mini`) preserved explicitly without proxy substitution.

### Stage D — Nested Recurrence Tournament
- Evaluate `R in {4, 3, 2, 1}` (native default `R = 4` first) across `gated_of`, `prefix_eb`, and `stepwise` on 32 matched roots (and 3 seeds `42, 137, 2026` on 16 shortlisted roots).
- Approximate compute-matched schedules: `R1/T16`, `R2/T12`, `R3/T10`, `R4/T8`. Under strict `commit_k=1`, incomplete blocks **remain explicitly incomplete** (never forced to complete); intermediate distributions are compared at fixed FLOP budgets via KL divergence and top-1 agreement against `R4/T32`. Multi-commit `commit_k = ceil(32/T)` schedules are evaluated separately for complete-block Pareto comparison.
- High-priority self-conditioning ablation: `loophole_enabled=True` vs `False` across `R = 1..4` with 3 seeds and paired root-level bootstrap 95% CIs.

### Stage E — BPD Causal State Transport (FDN-06 Methodology)
- Frozen `basil-1b` weights, 16 matched donor/recipient root pairs across 4 domains with identical block alignment and prefix cache length.
- **Admission Gate:** Require full-state positive controls (`full_state_donor_cache` and `full_block_state_rec_cache`) to demonstrate measurable donor transfer before interpreting single-register cuts (`core_only`, `token_only`, `loophole_only`) or low-rank SVD cuts (`k = 8, 32`).
- Physical dose matching: FP64 spherical tangent rotation preserving exact per-token radius and matched per-token chord against both norm-matched random tangent shams and same-target donor shams.
- Cross-pass / cross-visit transportability matrix `(t_d, r_d) -> (t_r, r_r)` and SVD vs norm-matched random subspace controls on 6 fixtures.
- **Stage E2 Amendment (Qualified Pre-Commitment & Core-Exit Panel, preserving E1 ITT verbatim):** Because only 4/16 natural E1 prompts emitted final answers within block 0, Stage E2 adds 16 concise single-block paired roots (`boolean_xor`, `direct_arithmetic`, `pointer_2hop`, `storyworld_rule`) with pre-commitment (`t = 1`) and mid-denoising (`t = 4`) cuts, an explicit `E2_prefix_kv_only_t1` control isolating prefix-KV authority, both mid-core (`r = 1`) and core-exit (`r = 3`) FDN-06 steering, sustained multi-pass (`t = 1..4`) core-exit and loophole clamps, cross-visit/cross-pass matrices, and SVD low-rank (`k = 8, 32, 128`) vs norm-matched random subspace controls.
- Report both donor recovery / donor logit margin AND collateral damage (format intact rate, token preservation, KL from clean).

### Stage F — Fixed Points, TSD & Stopping Signals
- 24 matched roots comparing `basil-1b` vs `basil-1b-tsd` under identical decoders (`prefix_eb` and 16-step traced block denoising with/without loophole).
- Measure recurrent hidden convergence, token-state Hamming convergence, loophole trajectory shift, confidence-before-correctness lead/lag, depth rescue vs regression (`R1 -> R4`), cross-validated AUROC of early features for verifier success, and frozen BPD displacement+agreement stopping policies.
- Teacher traces quarantined locally (`local_only_teacher_traces.jsonl`, excluded from public git) due to undeclared upstream SPDX license on `Rhine-AI/basil-1b`.

### Stage G — Compactification & Efficiency Analysis
- Register Basil-1B, Inkling-2-Mini, and DG Aleph-1B in `LoopedTransformers/lsa/instances.py`.
- Compute empirical solves per million stored params, per GPU-second, per estimated TFLOP, marginal accuracy per core visit, marginal accuracy per denoising pass, and donor recovery per intervention dimension — explicitly separated from mathematical lower bounds.
