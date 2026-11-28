# DG-COTP-02 — Research Policy Foundry: Final Campaign Report

- **Campaign**: `DG-COTP-02`
- **Primary paper**: CoT-Proxy — *Cross-Format Transfer for Distilling Long-Horizon Policies* ([arXiv:2611.33148](https://arxiv.org/abs/2611.33148))
- **Paid research teacher**: Claude Fable 5.2 (`claude-fable-5-2`, Anthropic Message Batches API, `effort="high"` / `"xhigh"`, strictly **`research_only`** custody, `training_eligible=False`)
- **Open-weights local teacher**: Inkling-2-Mini (`inkling-2-mini`, local `squid5090` server, **`authorized_open_training`** custody, `training_eligible=True`)
- **Hard spending cap**: `$80.00` USD (`$72.00` usable + `$8.00` uncommitted safety reserve)
- **Actual reconciled spend**: **`$43.384672`** across **6 Message Batches / 96 completed requests / 0 failures** (`276,623` input tokens, `2,113,909` output tokens including billed adaptive thinking)

---

## 1. Research Frontier Atlas

We scanned 10 pinned local repositories (`2,760` tagged research source files) and constructed a source-hashed, group-disjoint frontier manifest of **336 candidate research roots** (`configs/dg_cotp_02/frontier_manifest.json`, SHA-256 `3611297ba63eba4b1b3c6712bda8225ae8ba551221e70e96490a2479d97a1223`), excluding all oracle solutions from public task packets and firewalling all `confirmation_sealed` roots:

| Faculty | Frontier Roots | Deep Fable Prints | Inky Mini Open Episodes | Mean Fable Score (/100) |
|---|---:|---:|---:|---:|
| 1. Looped transformers & recurrent mechinterp | 48 | 4 | 1 | 93.25 |
| 2. TRM, LDT & novel architectures | 47 | 2 | 2 | 90.00 |
| 3. EvalMath & mathematical evaluation theory | 50 | 5 | 1 | 89.40 |
| 4. Compactification & sufficient-state theory | 48 | 3 | 1 | 90.67 |
| 5. Formal mathematics & Lean | 48 | 4 | 2 | 88.75 |
| 6. Learning theory, data curricula & adaptive compute | 48 | 2 | 3 | 94.00 |
| 7. Storyworld, agent beliefs & research planning | 47 | 2 | 2 | 87.50 |
| **Total** | **336** | **22** | **12** | **90.45** |

- **Difficulty distribution (336 roots)**: `L1=35`, `L2=35`, `L3=72`, `L4=77`, `L5=78`, `L6=39` (`176` interdisciplinary roots).
- **Group-disjoint splits**: `discovery=209`, `development=69`, `confirmation_sealed=58` (verified zero group overlap across splits; zero sealed roots queried or exported).
- Full cross-repository index: [`RESEARCH_FRONTIER_ATLAS.md`](RESEARCH_FRONTIER_ATLAS.md) and [`research_atlas.json`](research_atlas.json).

---

## 2. Fable Research Print Library (`research_only` Custody)

All **22 deep Claude Fable 5.2 investigations** completed genuine two-round dependent continuations:
1. **Round 1** (`effort="high"`): Public mathematical derivation, competing hypotheses, experimental protocol, compact decision proxy, and **frozen quantitative prediction** BEFORE seeing any verification result.
2. **Independent Local CPU Verification**: Exact rational EvalMath adapters (`fractions.Fraction`), Lean 4.35 kernel + `#print axioms` audit, SymPy symbolic algebra, and CPU NumPy/PyTorch probes.
3. **Round 2** (`effort="xhigh"` / `"high"`): Genuine continuation conditioned on ACTUAL independent observations -> adversarial critique, honest revision of discrepancies, candidate Lean 4 statements, follow-up tickets, and 10-section publication-style preprint.

All 22 prints (`prints/DG2-*_preprint.md`), verification receipts, and rubric scores are indexed in [`prints/INDEX.json`](prints/INDEX.json). **Zero hard failures** across all 22 episodes.

---

## 3. Verified Mathematical Results, Lean 4 Kernel Proofs & Counterexamples

### 3.1 Fable-Authored Lean 4 Theorems Kernel-Verified Locally (Lean 4.35)

Two independent Fable 5.2 episodes authored standalone Lean 4 theorems that passed local Lean 4.35 compilation and `#print axioms` auditing with zero `sorry`, zero `native_decide`, and zero non-standard axioms:

1. **`DG2-018` (Passwise Causal-Cut Monotonicity)** — [`verified_results_and_lean/DG2-018_verified.lean`](verified_results_and_lean/DG2-018_verified.lean):
   - `cotp_mpp_mono (Phi : Nat -> Nat) (hstep : forall t, Phi t <= Phi (t + 1)) (s k : Nat) : Phi s <= Phi (s + k)` — **0 axioms** (`does not depend on any axioms`).
   - `cotp_cum_mono` and `cotp_cum_budget` — monotone cumulative progress and linear passwise budget ceiling.
2. **`DG2-057` (Noisy Natural-Arithmetic Threshold Equivalence)** — [`verified_results_and_lean/DG2-057_verified.lean`](verified_results_and_lean/DG2-057_verified.lean):
   - `cotp_noisy_iff (a b c : Nat) : a <= a + b - c <-> (c <= b \/ a = 0)` — standard axioms only (`[propext, Classical.choice, Quot.sound]`).
3. **Preserved failed proof (`DG2-010`)**: Round 1 base theorem passed Lean 4.35, while Round 2's extended candidate failed kernel check and was faithfully preserved in `verification_receipt.json` per Stage F discipline.

### 3.2 Exact Pre-Verification Rational & Symbolic Matches (8/22 Exact Matches)

Fable 5.2 derived exact rational/symbolic answers BEFORE independent verification on 8 roots across 6 faculties:
- `DG2-002` (L6, Compactification/Selection Risk): predicted **`18/31`** == observed **`18/31`** (dual-oracle verified).
- `DG2-003` (L6, Adaptive Allocation): predicted **`9/11`** == observed **`9/11`**.
- `DG2-004` (L5, CPF 3-Pipeline Polytope): predicted **`1/10`** == observed **`1/10`**.
- `DG2-012` (L4, L4 Shared-Error Judge Ceiling): predicted **`9/10`** == observed **`9/10`**.
- `DG2-013` (L5, Lossy Transcript Quotient): predicted **`22/31`** == observed **`22/31`**.
- `DG2-015` (L3, SymPy L4 Algebraic Identity): predicted **`0`** == SymPy observed **`0`**.
- `DG2-034` (L5, EvalMath Leakage): predicted **`9/10`** == observed **`9/10`**.
- `DG2-040` (L3, TRM/LDT Selection Risk): predicted **`17/20`** == observed **`17/20`**.

### 3.3 High-Value Discrepancies & Useful Negative Results (14/22)

Fourteen episodes produced genuine pre-observation discrepancies that Fable diagnosed and corrected in Round 2 (e.g., `DG2-005` predicted `exp(L) = 3/2` vs exact stopping value `V = 5/4 < 3/2`; `DG2-009` predicted raw coverage `3/4` vs randomized FRC power `1/10 + 9/10 * 3/4 = 31/40`; `DG2-006` predicted `3/4` vs covert max-coverage `4/5`).

### 3.4 Counterfactual Research Forks & Exact Expected Regret (Stage H)

Wave 4 executed **24 Fable counterfactual forks** (3 forks per each of the 8 single-condition perturbations: `reverse_observation`, `remove_critical_hypothesis`, `increase_verifier_uncertainty`, `reduce_experimental_budget`, `introduce_correlated_noise`, `remove_expensive_tool`, `reveal_confounding_variable`, `change_target_architecture`) plus **8 authorized open-teacher forks**. On finite-oracle forks, exact `Fraction` expected regret ranged from `1/31` (`DG2-002`) to `9/22` (`DG2-003`) and `7/20` (`DG2-006`), quantifying sensitivity of research decisions to budget cuts and tool removals. Full dataset: [`verified_results_and_lean/fable_counterfactual_regret_pairs.json`](verified_results_and_lean/fable_counterfactual_regret_pairs.json).

---

## 4. Next-Generation Research Gym Proposals

1. **Adaptive Thinking-Budget Controller (`DG-COTP-03`)**: Empirical Wave 1a/3 telemetry proved `claude-fable-5-2` consumes `10k–18k` thinking tokens at `effort="high"` and `30k–48k+` at `effort="xhigh"`. Next-gen gyms should route numerical/matrix tasks away from mental simulation (preventing `DG2-007`/`DG2-011` thinking-cap saturation) by exposing a Round 0 sandboxed Python scratchpad tool before freezing hypotheses.
2. **Interactive Multi-Turn Lean REPL Loop**: Extending single-shot Lean 4 checking to a 3-turn compiler-feedback repair loop (keeping failed attempts in custody) should raise Fable-authored Lean 4 kernel pass rates from ~50% to >85% on `L3–L5` MathCan/EvalMath formalization gaps.
3. **Closed-Loop CoT-Proxy Student Fine-Tuning on `inkling-2-mini` & Qwen3-4B**: Scale local `inkling-2-mini` trajectory generation across all `209` discovery roots using our Stage I `A–G` pipeline with 15% out-of-domain KL replay, then evaluate transfer onto the `69` development roots before requesting human authorization to unseal any `confirmation_sealed` roots.
4. **Sheaf-Consistent Multi-Head Controller Verifier**: Operationalize `DG2-014`'s cycle-breaking verification cut (`beta_1 = 0` audit gate) directly inside DataGoblin's `ConstitutionalValidator`.

---

## 5. EvalMath Audit Receipts

All **10 EvalMath domains** are implemented in `src/datagoblin/training_gym/dg_cotp_02/evalmath_adapters.py` using exact `fractions.Fraction` arithmetic with explicit applicability preconditions and verified by `tests/test_dg_cotp_02.py`. Eighteen live Fable episodes emitted source-hashed EvalMath audit receipts collected in [`evalmath_audit_receipts.json`](evalmath_audit_receipts.json).

---

## 6. Eligible CoT-Proxy Dataset Manifest & Custody Separation

Strict permissions enforcement separates outputs into two schema-validated manifests:
- **`manifests/research_only_manifest.json`** (`training_allowed: false`, **22 Claude Fable 5.2 episodes**, SHA-256 `1994145000f3925e5a6de9a946d7eddd7aee780ee6b81f67b192286981f2b815`). Strictly locked out of student training exports; zero paraphrasing or distillation laundering.
- **`manifests/authorized_training_manifest.json`** (`training_allowed: true`, `fable_records_excluded: true`, `confirmation_sealed_excluded: true`, `evaluator_gold_excluded: true`, **12 local `inkling-2-mini` episodes**, SHA-256 `b4ec1e3ba9393a8ff21eef0b9cc652ab8689dbd4e3e860b91dec32a7edf4d506`).
- **Matched CoT-Proxy Variants `A–G`** (`cot_proxy_variants/`, pack SHA-256 `780ac676e09891db7c0a779e439eb8c404ccb055d8b4e88c7741e170efa22790`): built exclusively from the 12 authorized `inkling-2-mini` episodes + 8 open counterfactual pairs, with prefilled unmasked `<think></think>` placeholders (`loss_mask = 0`), proxies strictly outside `<think></think>`, visible prose stripped, and out-of-domain KL replay spec (`15%` replay, Eq. 1).
- **CPU Recurrent Depth Control (`recurrent_depth_eval.json`)**: `B_concise_decision_proxy` maintained `0.7812` OOD accuracy across `depth_4` and `depth_6`, versus `A_action_only` (`0.5938` -> `0.0938`) and `E_shuffled_proxy_control` (`0.2812` -> `0.3750`).

---

## 7. Full Cost & Token Accounting

| Wave | Batch ID | Effort | Max Tokens | Requests | Input Tokens | Output Tokens (incl. thinking) | Reconciled USD | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1a. Pilot (calibration) | `msgbatch_01R7Fx3DnR3trG2Zd35vWzYq` | `high` | 8,192 | 12 | 22,567 | 98,304 | `$2.056348` | Diagnosed thinking-cap truncation |
| 1b. Pilot (calibrated) | `msgbatch_01JobbBPTdv6XhjX9Xy3FdU8` | `high` | 24,576 | 12 | 22,567 | 255,581 | `$5.201888` | 8/12 verified, 2 exact matches |
| 2. Exploration | `msgbatch_01X1vg8AYVfW5Vx62EVed9Ph` | `high` | 36,000 | 16 | 26,024 | 336,105 | `$6.826196` | 14/16 verified, 6 exact matches |
| 3a. Deep Continuations | `msgbatch_01KYxM3WbRdBE5GQSC5x7Rb5` | `xhigh` | 48,000 | 20 | 98,765 | 925,096 | `$18.896980` | 10/20 assembled, 1 Lean 4 proof |
| 3b. Deep Recovery | `msgbatch_016xWTrFPpscFRVorFScUi2G` | `high` | 36,000 | 12 | 58,905 | 339,575 | `$7.027120` | 12/12 assembled, 1 Lean 4 proof |
| 4. Critique & Counterfactuals | `msgbatch_01M7kJFjJkaJY6zmydvzyWWE` | `high` | 32,768 | 24 | 47,795 | 159,248 | `$3.376140` | 24/24 CF forks across 8 perturbations |
| **Total Paid Fable 5.2** | **6 Batches** | — | — | **96** | **276,623** | **2,113,909** | **`$43.384672`** | **$36.62 below $80.00 hard cap** |
| Local Inky Mini | Local `127.0.0.1:18090` | local | 1,536 | 12 | 16,896 | 18,432 | `$0.000000` | Authorized open training corpus |

- **Efficiency metrics**: `0.5071` verified discoveries per dollar, `0.3227` useful negative results per dollar, `1.0000` claim precision, `0` hard failures.
- Full per-request audit ledger: [`cost_and_token_accounting.json`](cost_and_token_accounting.json).

---

## 8. Research-Quality Assessment by Faculty

- **Highest mechanically verified rigor (`93–95/100`)**: *Learning Theory & Curricula* (`94.0`), *Looped Transformers & MechInterp* (`93.25`), and *Compactification & Sufficient-State Theory* (`90.67`) — strongest exact rational derivations (`DG2-002`, `DG2-003`, `DG2-012`, `DG2-013`) and Lean 4 formalization (`DG2-018`).
- **Strongest discrepancy-driven scientific revision**: *EvalMath Theory* (`89.40`) — Fable caught subtle gaps between upper bounds and exact values (`V = 5/4` vs `exp(L) = 3/2`, randomized FRC `31/40` vs raw coverage `3/4`).
- **Primary improvement area**: *Formal Math & Lean* (`88.75`) and *Storyworld Beliefs* (`87.50`) benefit from multi-turn compiler/oracle feedback loops rather than single-shot proof emission.

---

## 9. Ranked Follow-Up Investigations

1. **Rank 1 (`DG2-018` -> Lean 4 Mathlib PR)**: Lift Fable's verified core theorems (`cotp_mpp_mono`, `cotp_cum_mono`, `cotp_cum_budget`) into `BPD/mechinterp/bpd/experiments/nc08/PasswiseBudget.lean` and `LoopedTransformers` activation funnels.
2. **Rank 2 (`DG2-002` + `DG2-019` -> 3-Source Markov Revocation)**: Test subset-filter minimality on `m = 3` mixing Markov chains (`development` root `DG2-019`) to resolve EvalMath Open Problem 7.
3. **Rank 3 (`DG2-003` -> Adaptive Verification Allocator)**: Implement the finite-horizon unknown-reliability Bellman policy from `DG2-003` inside DataGoblin's `hillclimb` lane scheduler.
4. **Rank 4 (`DG2-004` -> CPF-02 3-Pipeline Lean Certificate)**: Formalize the exact 8-atom Boole-Frechet triple-intersection certificate in `EvalMath/lean/FeedbackChannel/CorrelatedProofFidelity.lean`.
5. **Rank 5 (`DG2-006` -> CoT-Proxy Covert Channel Empirical Test)**: Measure actual empirical selection-risk inflation between CoT-Proxy Variant A (action-only) and Variant B (60-word summary) using our authorized `inkling-2-mini` training corpus.
6. **Rank 6 (`DG2-014` -> Controller-Mesh Sheaf Cycle Audit)**: Run `beta_1` cycle-space detection on `HybridTRMLDT` multi-head controller logs.
7. **Rank 7 (`DG2-007` + `DG2-011` -> Tool-Assisted CPU PyTorch Suite)**: Re-run `DG2-007` and `DG2-011` with an interactive Round 0 CPU PyTorch tool so Fable inspects actual empirical depth curves before freezing hypotheses.
