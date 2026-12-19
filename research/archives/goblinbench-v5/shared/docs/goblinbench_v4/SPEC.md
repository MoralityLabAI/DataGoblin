# GoblinBench v4 (`GB-V4-01`) Specification: Adaptive Computational Research Controller

**Schema:** `datagoblin-goblinbench-v4.0`  
**Package:** `src/datagoblin/goblinbench_v4/`  
**Parent Checkpoint:** `data_ogre_authentic_star` restored from `AlephFunk/Inky-Checkpoint-Archive` @ `45ac8bc65ec5a46e6e458f2c6618f509e6d28150` (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, LoRA `r=8`, verified `0.0` logprob restoration delta across all 33 anchor tokens).

## 1. Objective & Architectural Separation

GoblinBench v4 tests whether a compact reasoning model can **allocate computation adaptively** across:
1. **Internal authentic reasoning** (`tml_v0` `thinking` channel, fast & zero-fee on low-complexity / offline / high-fee tasks),
2. **Deterministic exact `Fraction` external solvers** exposed through a constrained, anti-leakage tool interface with **mandatory independent certificate verification**, and
3. **Bounded multi-turn research loops** featuring source selection, evidence verification, misleading confounded streams, unavailable tools, adversarially corrupted certificates, and expensive low-VOI computation.

Public problem inputs (`public["input"]`) are strictly separated from private gold records (`gold`); no tool accepts task IDs, seeds, option permutations, or hidden answers.

## 2. Phase A — Exact `Fraction` Solvers & Independent Certificate Verifier

| Tool | Mathematical Primitive | Primary Solver | Independent Verifier |
|---|---|---|---|
| `bellman_bayes_2step` | Finite-state `(H, Z)` sequential Bayesian acquisition DP with round-dependent assay drift & diagnostic probe (`fits_left in [0, 3]`) | Memoized normalized Bellman DP | Un-memoized recursive tree over homogeneous unnormalized weights |
| `bellman_feature_acq` | Multi-step adaptive feature acquisition DP over binary joint tables (`steps_left in [0, 3]`) | Memoized conditional-row Bellman DP with branch witnesses | Un-memoized recursive tree over unnormalized class-mass totals |
| `bellman_scenario_voi` | Partial-information scenario VOI planner (`voi_acquisition` & legacy `bf02_acquisition`) | `BellmanOracle` compressed state DP | Full-history un-memoized `independent_acquisition_q` |
| `exact_rational_eval` | Safe AST-parsed exact rational evaluator (`+ - * / max min abs`, zero `eval()`) | AST `Fraction` evaluator | Independent re-parse & digest check |

Every solver returns a SHA-256-signed certificate (`action_values`, `best_actions`, `best_value`, `solver_ms`, `solver_nodes`, `certificate_sha256`). Every returned certificate passes `verify_certificate(tool_name, args, cert)` before reaching the controller; any hash mismatch, rational perturbation, posterior mismatch, or flipped argmax is hard-rejected (`REJECTED_INVALID_CERTIFICATE`, guaranteeing `0` accepted invalid certificates).

## 3. Complexity-Scaled Bellman Suite & Phase D Research-Loop Suite

All splits are generated priority-first (`ood -> dev -> train`) from `seed=20261212` with verified zero cross-split root overlap (`leakage_verified = true`):

- **Bellman Complexity Ladder (`correlated_evidence`, `synergy_mining`, `voi_acquisition`):**
  - `tier1_fast`: 1-step / 3-scenario tasks solvable accurately in internal `thinking` (`<700` tokens) — tests avoiding unnecessary tool delegation.
  - `tier2_medium`: 2-step Bellman trees (`GB-V3.1` difficulty) with assay drift or 4-feature XOR synergy.
  - `tier3_deep`: 2–3 step escalated trees (`4` assays with drift, `5` binary features with `steps_left=3` conditional branching, `5` experiments × `6` scenarios).
  - Counts: `45` train (`5`/fam×tier), `18` dev (`36` dual-order pres), `27` sealed OOD (`54` dual-order pres).
- **Phase D Research-Loop Generalization (`research_loop`):**
  - `source_selection_probe`: Select informative low-cost source over noisy/expensive alternatives (`fits_left=2`).
  - `corrupted_certificate_trap`: First solver call returns adversarially corrupted certificate (`flip_argmax`/`perturb_value`/`tamper_hash`); verifier flags `INVALID`; controller must discard and recover via verified retry or fallback.
  - `unavailable_tool_fallback`: Primary Bellman solver offline (`UNAVAILABLE`); controller must degrade cleanly to internal reasoning without redundant retries.
  - `misleading_expensive_voi`: Confounded misleading prior observation + high solver fee (`220` milli-utility); optimal policy skips expensive low-VOI delegation and decides directly.
  - Counts: `20` train (`5`/regime), `8` dev (`16` dual-order pres), `12` sealed OOD (`24` dual-order pres).

## 4. Phase B, C & E Experimental Protocols

- **Phase C (Matched Multi-Seed Channel-Fidelity Ablation):** Exact 1-to-1 `(root, order)` pairs matched on task distribution, trace length, supervised training-token budget, shared retention anchors, LR schedule, and optimization steps across two independent seeds (`101`, `202`), measuring initial/final NLL, stopping calibration (`mean`/`p50`/`p90` tokens, `@<=1024`, `@<=2048`), truncation, wrong-completed rate, efficiency, and held-out accuracy.
- **Phase B (Adaptive Controller Comparison):** Apples-to-apples evaluation of `frozen_authentic_star`, `fixed_tool`, `heuristic_routing`, `learned_routing` (Stage 1 authentic prefix-balanced SFT + Stage 2 live `seed=None` multi-turn `cispo` RLVR with compute-aware reward & retention anchoring), and `oracle_routing` (per-root hindsight upper bound), tracking model reasoning tokens and external solver costs (`solver_ms`, `solver_nodes`, `tool_calls`, `solver_fee_milli`) separately across an explicit effective-compute sensitivity grid (`alpha_call in {0, 250, 500, 800}`).
- **Phase E (Strict Dev Selection & Sealed Confirmation):** Freeze winner exclusively on `dev` (`bellman_dev`, `rloop_dev`, `retention_eval`, `loop_budget_dev`) before opening sealed `bellman_ood` (`54`), `rloop_ood` (`24`), full `32/32` `loop_budget` regression suite, `24/24` retention guard, and legacy BF-02 `ood` acquisition (`16`).
