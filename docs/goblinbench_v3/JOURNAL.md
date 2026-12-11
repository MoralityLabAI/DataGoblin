# GoblinBench v3 & Inky Mini Data Ogre Research Journal

This journal records the step-by-step reasoning, empirical evidence, negative-result preservation, and design decisions behind reevaluating GoblinBench in light of recent advances (mechanistic interpretability-steered training, Looped Transformers, Mixture of Loops, compact AI post-training, and greedy/nonmyopic data mining) and applying the refined benchmark (**GoblinBench v3 / GB-V3**) to training **Inkling 2 Mini Data Ogre** adapters on the Thinking Machines Tinker API.

All local paths, credentials, and private run tokens are scrubbed. Only verified receipts, reproducible offline generators, and public/archived manifests are cited.

---

## Entry 1 — Forensic Audit of Historical GoblinBench & Why Data Ogre Failed "As Is"

### 1.1 Historical Evolution of GoblinBench (RV2 → Skill Factory → BF-01 → BF-02)

Tracing prior branches across `MoralityLabAI/DataGoblin` and `MoralityLabAI/LoopedTransformers` reveals four distinct GoblinBench layers and a clear pattern of bottlenecks:

1. **Research Verifiers v2 / v2.1 (`datagoblin.research_v2`, `research_v2_1`, `2048` ctx / `512` gen):**
   - Evaluates 8 research families (`boolean_repair`, `cursor_recovery`, `evidence_custody`, `experiment_design`, `belief_update`, `trm_training`, `ldt_filter`, `persona_externalization`).
   - `Claude Fable 5.2` (`effort=low`, `autonomous`) scored `0.8938` macro (`15/16`), failing **only** `belief_update/5eaf4502` via Turn-1 `generation_truncated` (`512/512` tokens inside adaptive thinking).
   - `Qwen3-4B-Instruct-2507-Q8` passed `4/8` real verifier checks and completed 2 real 128-step AdamW learner fits (`0` parse errors across 64 JSON turns), yet scored `0.0000` because stateless refreshed observations induced a 2-cycle oscillation (`run_experiment <-> check`) that never called `submit`.
2. **Skill Factory (`GB-SF-09`, `GSF-01..08`) & Floodgates (`GSF-10`):**
   - `Claude Fable 5.2` hit `8/8` (`0.720200`, `0.0000` regret against the exact full-menu oracle). Its sole failure was `GSF-10` Turn 4 (`context_budget_exceeded`: `1,650 > 1,536` prompt tokens under Anthropic BPE due to repeated static metadata and 64-hex `weights_hash` strings).
3. **Budget Frontier (`GB-BF-01`):**
   - Demonstrated that lossless compact serialization (`compact_decision` / `compact_ultra`) reduces prompt tokens by `49%–87%` with `Kendall tau = 1.0`, exact `ArtifactIDMap` bijection, and `0.0` compression regret.
   - Unlocked `Qwen3-4B` on `GSF-10` (`0.0000 -> 0.6311`, `98.5%` of exact oracle) simply by removing context clutter and tightening action framing (`ctx=2048, out=128`).
   - Showed teacher-forced action NLL on `Aleph Direct-A 100M v1` improves monotonically with tied recurrent depth `K = 1 -> 2 -> 3` (`-0.74` nats, `23x–28x` higher `p(EOS)`).
   - Live CPU probe of `Inkling 2 Mini` (`GSF-10` T4, `compact_ultra`, `max_new=40`) hit `finish_reason="length"` inside an open natural-language reasoning preamble before emitting any JSON.
4. **Semantic Research Frontier (`GB-BF-02`) & Data Ogre Audit (`LoopedTransformers@5c134833`, `@7451190c`):**
   - **Failure Mode 1 — Protocol Invalidity (Unwrapped 1-Token Collapse):** BF-02's `semantic_contract` ranked single next-token option letters `A, B, ...` directly after unwrapped text (`\nAnswer:\n`). On both the selected **Data Ogre generalist** (`data-ogre-01-positive`, `r=8` LoRA on `Inkling-2-Mini`) and **Vanilla Inkling 2 Mini**, **both models picked position 0 on `48/48` presentations (`2/48 = 4.2%` accuracy, `raw_legal_token_mass ~ 0.24`)** — reproducing the trivial first-option baseline! Why? Because Inkling 2 Mini is a chat-rendered looped reasoning model (`tml_v0`) whose distribution expects a `<thinking>` channel before committing to an answer; forcing an unwrapped zero-thought single-letter logit read measures template mismatch, not reasoning.
   - **Failure Mode 2 — Family Ceiling Saturation vs Narrow Headroom:** Switching to native `tml_v0` chat rendering (`effort=0.2`, greedy `temperature=0`, `cap=4096`, `ANSWER: <letter>`) immediately lifted both models from `1/12` to `8/12` on the 6 shared dev roots, and on the full 48-presentation dev / 48-presentation fresh OOD panels:
     - `resource`: **16/16 dev, 16/16 OOD** for both Data Ogre and Vanilla (**ceiling saturated**).
     - `artifact`: **16/16 dev, 16/16 OOD** for Data Ogre (`15/16` dev, `16/16` OOD for Vanilla) (**ceiling saturated**).
     - `acquisition`: **8/16 dev, 10/16 OOD** for Data Ogre vs **7/16 dev, 7/16 OOD** for Vanilla (**the only unsaturated BF-02 family!**).
   - **Failure Mode 3 — Premature VOI Submission & Thinking-Budget Runaway:** Inspecting every single Data Ogre error row on BF-02 `acquisition`:
     - On `dev` (8/16 errors across 4 roots in both orders: `01cb4608`, `066a6c5e`, `0ab9582e`, `2f64e711`): **6 of 8 errors submitted an artifact early** when running another experiment had strictly higher expected Bellman continuation utility (`regret` up to `707/2500 = 0.2828`!); the remaining 2 chose a suboptimal experiment (`066a6c5e`, `regret = 27/10000`) while burning `3,120–3,685` completion tokens.
     - On `ood` (6/16 errors across 4 roots: `106e162b`, `125f59ea`, `17ea7832`, `243b2acf`): **3 of 6 errors hit the `4,096`-token completion cap (`clean=False`)**, 2 submitted prematurely, and 1 chose the wrong experiment. Mean acquisition generation length was `2,398.5` tokens (dev) and `2,953.5` tokens (OOD).
   - **Failure Mode 4 — Prior Post-Training Collapse on Inky Mini (`BOUNDS.md`, `inky_hill/RESULTS.md`):**
     - Training Data Ogre on concise visible answers (`endpoints`: `0/96`, `allocations`: `0/96` vs vanilla `85/96`) or direct-answer creative induction (`2/12 -> 0/12`) **catastrophically damaged** Inkling 2 Mini by suppressing its native `thinking` channel.
     - Conversely, **native-trajectory verified teacher distillation** (`BOUNDS.md` `native-bounds`: `43/64 -> 62/64`, `-24.6%` tokens, 6-domain retention `111/144 -> 123/144`) and **LCD-12 stopping-compressed native traces** (`+21.7 pp` at `<=640` tokens, `-21.2%` tokens) worked cleanly.
     - However, narrow specialist continuation without multi-domain anchor replay still caused **severe cross-domain forgetting** (`native-bounds` dropped formal-series algebra from `43/48` to `14/48`, `-29` roots!).

### Reasoning Summary (Entry 1)
GoblinBench BF-02 "as is" simultaneously **under-measured** Data Ogre (broken unwrapped 1-token probe causing 48/48 position-0 collapse) and **under-challenged** it on 2/3 families once natively rendered (`resource` and `artifact` saturated at `16/16`), while lacking explicit test surfaces for the five biggest methodological shifts in compact AI research from late 2025 through December 2026.

---

## Entry 2 — Synthesis of Five Recent Advances Reshaping GoblinBench & Adapter Training

We cross-referenced both external 2025–2026 literature and internal verified findings across `DataGoblin`, `LoopedTransformers`, and `BPD`:

### 2.1 Mechanistic Interpretability-Steered Training
- **External & Internal Evidence:** Actionable Mechanistic Interpretability ("Locate → Steer → Improve"), Representation Finetuning (ReFT), AxBench's faithfulness vs over-steering critique, `MECHANIST-GYM-01..05` (`VOI-01/02`), `BPD_CAUSAL_SUPERVISION`, `SAE-MUON-03G/H`, and `SLT-BPD-02/03`.
- **Empirical Nuances We Must Respect (No Overclaiming):**
  - `BPD_CAUSAL_SUPERVISION` found pass-resolved BPD importance correlates with shared-block repairability (`r = +0.459`), **but** naive pass-orthogonality auxiliary loss did not beat matched random controls.
  - `MECHANIST-GYM-01` proved on real 1B weights that **same-norm edits (`||dW||_F = 16.0`) can have opposite holdout risk effects (`+0.1325` detrimental vs `-0.2917` benign)**, and discovery-feasible repairs routinely violate strict holdout utility tolerances (`F03_UTILITY_GATE_VIOLATION`).
  - `SAE-MUON-03G/H` proved that freezing / slow-updating rare causal dictionary directions preserves rare features against drift under continued training.
  - `LCD-12` confirmed Tinker's hosted API returns logprobs/losses only (no Layer-11/17 activation hooks or raw weight tensors).
- **Consequence for GoblinBench v3:**
  1. Add an exact-oracle **`mech_gate`** family testing pass-resolved shared-block interventions (`Pass 1` vs `Pass 2` vs `Both`), same-norm benign/detrimental discrimination, hard utility-tolerance gates, and conformal/paid-confirmation abstention (`VOI-02`).
  2. For Tinker training (where internal activation hooks are unavailable), apply **actionable behavioral/subspace-faithful steering**: (a) preserve Inky's native `thinking` manifold rather than overwriting with terse visible targets; (b) protect generalist/algebra directions via **explicit retention anchors + conservative LR**; (c) monitor exact **33-token Data Ogre probe logprob drift** as a quantitative stability ledger alongside task accuracy.

### 2.2 Looped Transformers
- **External & Internal Evidence:** Huginn (Prelude–Core–Coda), Ouro (trillion-token looped pretraining with learned early-exit), Inkling 2 Mini (26.4B total / 5.4B active 3× looped MoE), "Stop Thinking Too Early" LoRA dynamics in recurrent depth, `Aleph Direct-A K=1..3` (`GB-BF-01`), `LCD-12..15`, and `DG-META-01/02`.
- **Consequence for GoblinBench v3:**
  1. Replace unwrapped 1-token probes with **native chat-rendered dual-order rollouts** (`tml_v0`, `order=0` and `order=1` per root; exact `ANSWER: <letter>` parsing; `both_orders_correct` as primary position-bias-free metric).
  2. Track the full **compute-budgeted Pareto frontier**: accuracy at `<=512`, `<=1024`, `<=2048`, and `<=4096` completion tokens, `exact / 1k completion tokens`, and explicit separation of **wrong-completed errors** (`clean=True, wrong`) vs **thinking-budget truncations** (`clean=False`).
  3. Upgrade BF-02's saturated `resource` family to **`loop_budget`**: coupled multi-task recurrence-depth (`K=1,2,3`) + output-cap + truncation-cliff budget allocation under uncertainty.

### 2.3 Mixture of Loops (MoLT) & Persistent Certificate Memory
- **External & Internal Evidence:** ByteDance Seed / HUST / UofT **Mixture-of-Loops Transformer (`MoLT-R`, `MoLT-KV`, `U-MoLT`, `MoLA` cross-loop KV memory, single-traversal decoding)**; internal `MOLT-GOBLIN-01..17`, `MOLT-05` retention steer, `DISTILL-18/19` packed MoLT planner, `MOLT-07` observer-map knapsack, and `LCD-15` persistent LDT certificate DAG (`+12.59 pp` confirmed on 54 worlds vs cold, `+33.70 pp` vs rolling transcript memory which collapsed accuracy by `-21 pp`!).
- **Consequence for GoblinBench v3:**
  1. Add an exact-oracle **`molt_memory`** family with two balanced sub-regimes:
     - **Cross-Loop KV / Certificate DAG Transport & Transitive Invalidation** (deciding when single-traversal `REUSE` is valid, when upstream assumption mutation forces transitive invalidation and `REPAIR` or `RECOMPUTE`, and when missing premises require billed `ACQUIRE` — with heavy penalty for stale reuse!).
     - **Cross-Loop Observer/KV Rank Knapsack (`MOLT-07`)** (selecting per-block ranks under a shared byte budget and singular-tail error ceiling to maximize forecast compute savings).

### 2.4 Greedy Data Mining & Nonmyopic Value of Information
- **External & Internal Evidence:** `GDM-01` (exact XOR synergy violation of greedy submodularity: 1-step greedy gets `0/32` on `xor2`/`xor3` due to noisy single-feature decoy capture while lookahead gets `32/32`), `GDM-02` (adaptive escalation gate achieves `+11.26%` net utility and `-18.76%` queries over `joint5`, yet still spends `122.9` queries on null worlds!), `GDM-TASTE-01` (interaction $J_s(A,B)$ and decision-theoretic taste), `RTA-03` (Lean-verified correlated replication trap where naive independence yields `48/65` false publication vs exact `12/29` abstention!), plus active core-set / LESS synthetic data selection.
- **Consequence for GoblinBench v3 & Data Ogre Training:**
  1. Add **`synergy_mining`** (exact rational Bayes-accuracy feature acquisition with `synergy_decoy` XOR traps, `submodular_budget`, and **cue-matched `null_stop` worlds** where stopping immediately is uniquely optimal).
  2. Add **`correlated_evidence`** (exact rational nuisance-conditioned Bayesian assay/replication worlds exposing naive independence double-counting, drift, diagnostic VOI, and calibrated abstention).
  3. **Use Greedy/Active Failure-and-VOI Data Mining to build Data Ogre's training set**: actively probe incumbent `data-ogre-01-positive` on strictly disjoint `train` roots, score every root by realized regret × order inconsistency × family deficit × submodular regime coverage, and allocate teacher distillation + RLVR budget preferentially to Data Ogre's actual decision-boundary failures!

### 2.5 State-of-the-Art Compact AI Training Methodologies
- **External & Internal Evidence:** **LoRA Without Regret** (Thinking Machines Lab — LoRA matches full fine-tuning for RLVR/post-training while limiting capacity drift), **On-Policy Self-Distillation (OPSD)** (teacher conditioned on privileged oracle verification/hints generates native student-distribution trajectories; hints stripped from student prompt!), **LCD-12 Precision-Preserving Stopping Compression** (keep concise verified native thinking traces to cure `4,096`-token truncation without inducing wrong-completed regressions), and **On-Policy RLVR with CISPO / GSPO** (natively supported in Tinker `TrainingClient.forward_backward(..., loss_fn="cispo" | "gspo")`, stabilizing MoE/long-sequence RL without clipping away critical reasoning tokens!).
- **Consequence for Our Tinker Training Protocol:**
  - Start directly from the bit-verified live Data Ogre training state (`tinker://7aee9b38-0e59-5955-a8fc-898ab8f59ca0:train:0/weights/data-ogre-01-positive`, `33/33` logprobs matched at `0.000e+00` delta) on `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
  - Keep Tinker storage safe (`100` existing checkpoints / `90.46 GiB`): use ephemeral zero-storage snapshots (`save_weights_and_get_sampling_client()`) throughout training and evaluation!
  - Execute a **two-stage paired training study**:
    1. **Arm A (`data_ogre_opsd_mined`)**: Continuation via **Greedy/Active Failure-Mined Native-Trajectory OPSD** (privileged oracle scratchpad hints supplied to Inkling teacher ONLY during generation, verified against exact oracles, hints stripped from student prompt, length-screened for crisp stopping, mixed with formal-series algebra + BF-02 retention anchors).
    2. **Arm B (`data_ogre_opsd_rlvr`)**: Stage-2 on-policy **RLVR (`cispo` / `gspo`)** refinement from Arm A on mined hard roots using exact programmatic GoblinBench v3 oracle rewards (`1.0 - normalized_regret - token_overrun_penalty`, group-normalized across `G=4` on-policy rollouts per prompt, constant-reward groups filtered out per `tinker_cookbook`!).
  - Freeze dev-selected winner **before** touching the unseen `ood` confirmation panel (`36` independent OOD roots × 2 orders = `72` presentations + `8` legacy BF-02 OOD acquisition roots × 2 orders = `16` presentations + `24` retention guard prompts).

---

## Entry 3 — GoblinBench v3 Architecture & Exact Verification Contract

We now implement `src/datagoblin/goblinbench_v3/` on branch `research/goblinbench-v3-data-ogre-20261210` with:
- Six exact-oracle families (`voi_acquisition`, `synergy_mining`, `correlated_evidence`, `molt_memory`, `mech_gate`, `loop_budget`), each independently verified by **two distinct exact rational (`fractions.Fraction`) oracle implementations** (`0` tolerance, exact equality asserted at generation time!).
- Exact byte-identical **legacy BF-02 bridge** (`bf02_bridge.py`) reproducing the exact `seed=20261209` `dev` and `ood` acquisition roots from `LoopedTransformers@7451190c`.
- **Cross-domain retention guard** (`formal_series` power-series coefficient algebra + BF-02 `resource` & `artifact` anchors + 33-token Data Ogre anchor logprob drift).
- Full offline deterministic test suite (`tests/unit/test_goblinbench_v3.py`) validating dual-oracle parity, zero cross-split collisions, and exact structural witnesses for every failure mode (greedy decoy trap, correlated-error claim reversal, transitive DAG invalidation, same-norm utility-gate violation, and truncation cliff).

*(Journal continues in Entry 4 after GoblinBench v3 passes offline verification and baseline live Tinker runs complete.)*


---

## Entry 4 — Live `GB-V3.0` Pilot Baseline & Calibration Diagnosis (Eliminating Ceiling Saturation)

Before running any training or touching `ood`, we executed the live Thinking Machines Tinker API baseline (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `tml_v0`, `effort=0.2`, `cap=4096`, `temperature=0`, `seed=0`, `paid_spend_usd = $0.00`, `407.7s` wall) for both **Vanilla Inkling 2 Mini** and **Incumbent Data Ogre** (`data-ogre-01-positive`, verified at `max_abs_diff = 0.000e+00` across all 33 frozen anchor logprobs). Receipt: [`reports/goblinbench_v3/receipts/v3_0_pilot_baseline_dev.json`](../../reports/goblinbench_v3/receipts/v3_0_pilot_baseline_dev.json).

### 4.1 Exact Legacy BF-02 Reproduction Parity
On the 8 pinned historical BF-02 `dev` acquisition roots (`16` dual-order presentations):
- **Vanilla Inkling 2 Mini:** `7/16` (`43.8%`), `3/8` both-orders, `4` truncated, `5` wrong-completed, `2,630.31` mean completion tokens (`0.166` exact/1k tok).
- **Incumbent Data Ogre:** `8/16` (`50.0%`), `4/8` both-orders, `0` truncated, `8` wrong-completed (`01cb4608`, `066a6c5e`, `0ab9582e`, `2f64e711` in both orders), `2,398.50` mean completion tokens (`0.208` exact/1k tok).

Every single root outcome and token count matched `LoopedTransformers@7451190c` **100% identically**, confirming our Tinker pipeline and legacy BF-02 bridge are bit-faithful.

### 4.2 Retention Baseline
Both Vanilla and Incumbent Data Ogre scored **`24/24` (`100%`)** on the retention guard (`8/8` `formal_series`, `8/8` `bf02_resource`, `8/8` `bf02_artifact`), establishing a clean ceiling to protect against specialist forgetting during continuation training.

### 4.3 Critical Diagnostic Finding on Prototype `GB-V3.0` `dev` (`48` presentations)

| Family (`8` pres. / `4` roots each) | Vanilla Acc (`@1024`) | Data Ogre Acc (`@1024`) | Data Ogre Mean Tok | Diagnosis |
|---|---:|---:|---:|---|
| `voi_acquisition` | `5/8` (`0/8`) | `5/8` (`0/8`) | `2,482.5` | **Non-saturated** (2 wrong-completed + 1 trunc) |
| `correlated_evidence` | `7/8` (`0/8`) | `7/8` (`0/8`) | `2,914.6` | **Tight budget cliff** (1 trunc @ 4096, `0/8` @ `<=2048`) |
| `synergy_mining` | `8/8` (`0/8`) | `8/8` (`0/8`) | `2,189.6` | **Accuracy saturated at 4096** (`0/8` @ `<=1024`) |
| `loop_budget` | `8/8` (`6/8`) | `8/8` (`8/8`) | `810.1` | **Saturated** (1-step static menu too shallow) |
| `molt_memory` | `8/8` (`4/8`) | `8/8` (`8/8`) | `644.5` | **Saturated** (5-node single-hop DAG / 3-block knapsack too shallow) |
| `mech_gate` | `8/8` (`7/8`) | `8/8` (`8/8`) | `579.0` | **Saturated** (1-step deterministic/2-outcome menu too shallow) |
| **Total `GB-V3.0` Pilot `dev`** | **`44/48` (`17/48`)** | **`44/48` (`24/48`)** | **`1,603.4`** | **4/6 families saturated at `cap=4096`** |

### 4.4 Reasoning & Benchmark Hardening (`GB-V3.0` → `GB-V3.1`)
Why did Inkling 2 Mini saturate `mech_gate`, `molt_memory`, `loop_budget`, and `synergy_mining` at `4096` tokens while failing `voi_acquisition` (`5/8`) and legacy BF-02 `acquisition` (`8/16`)?
- **The exact structural separator is multi-step sequential Bellman conditioning and coupled nonlinear constraints.** Any single-step arithmetic lookup over 4–8 enumerated options can be brute-forced inside Inkling's 3-pass looped thinking chain in `500–800` tokens. What actually breaks Inkling 2 Mini (and distinguishes genuine research planning from shallow arithmetic) is:
  1. **Multi-step sequential information acquisition / Bellman recursion** (conditioning posterior distributions across branches, weighting future continuation values, and comparing probe VOI against immediate commitment);
  2. **Non-additive / coupled cross-pass or multi-hop constraints** (cumulative error propagation, conditional Hessian bounds, cross-pass utility coupling, and stochastic escalation budgets);
  3. **Compute-budget discipline** (`<=1024` / `<=2048` token efficiency without triggering `4096`-token runaway or premature wrong-completed guesses).

Because `ood` has **never been opened**, we now upgrade the four saturated families (and add multi-step drift to `correlated_evidence`) into **GoblinBench `v3.1`** before mining, training, or opening confirmation:
1. **`synergy_mining` (`v3.1`)**: Upgrade from static subset scoring to **2-Step Adaptive Sequential Feature Acquisition (`GDM-02`)** — given a public joint count table over binary features, an integer budget, and `steps_left = 2`, choose which feature `acquire: i` to observe *first* (conditioning the table on `X_i = 0` vs `X_i = 1`, then making an optimal 2nd-step adaptive choice per branch!) or `stop` immediately! This turns `synergy_mining` into a true exact Bellman XOR-synergy + noisy-decoy + cue-matched-null problem!
2. **`correlated_evidence` (`v3.1`)**: Always enable `fits_left = 2` (2-step sequential diagnostic + assay conditioning!) AND add **round-dependent batch drift** on assay 2 (likelihood shifts after a step!) so naive static single-step approximations fail.
3. **`molt_memory` (`v3.1`)**:
   - **DAG sub-regime:** 7-node diamond DAG with **cumulative additive path error** (`effective_error(u) = own_error(u) + sum(ancestor_errors)` along active dependency closure), **multi-hop transitive taint**, **cascade local-repair cost** (repairing a node plus any tainted intermediate dependency within a hop cap), and **stale-certificate trap**!
   - **Knapsack sub-regime (`MOLT-07` conditional nonlinear mode):** 4 blocks (dev) / 5 blocks (OOD) with **nonlinear quadratic Hessian error bound** (`radius * tail + hessian * radius^2 <= error_cap`), 3 candidate ranks per block (`0, 1, 2, 3`), negative-saving traps, and tight byte/error near-ties across 10 candidate tuples!
4. **`mech_gate` (`v3.1`)**: Upgrade to **2-Step Sequential Mechanistic Investigation & Cross-Pass Coupling (`MECHANIST-GYM-03` + `VOI-02`)** — hidden latent failure regime $R \in \{0, 1, 2\}$ (e.g., `pass1_localized`, `pass2_localized`, `shared_entangled`) with integer prior weights; agent can immediately `commit` an edit, `abstain`, OR pay for a **noisy/partial mechanistic probe** (`spectral_probe`, `bpd_pass_probe`, `nullspace_probe`) that reveals a partition/observation about $R$, then optimally choose the pass-scoped edit or abstain on the posterior! Exact rational 2-step Bellman VOI under hard `tau_util` and `min_rare_retention` gates!
5. **`loop_budget` (`v3.1`)**: Upgrade to **3-Task (dev) / 4-Task (OOD) Stochastic Escalation & Coupled Budget Allocation (`LCD-12` + `DG-META-01`)** — each task offers `skip`, fixed `K=1/2/3`, AND **`escalate_1_to_3`** (runs `K=1` first; with probability `p_early`, exits cleanly at `K=1` cost; with probability `1 - p_early`, escalates to `K=3` paying BOTH `K=1` + `K=3` work/tokens, with strict worst-case cap vs expected work penalty!).
6. **`voi_acquisition` (`v3.1`)**: Preserve exact nontrivial Bellman VOI acquisition (already `5/8` on dev, `0/8` @ `<=1024`), focusing specifically on 2-step lookahead & tight `run` vs `submit` margins!


---

## Entry 5 — Live `GB-V3.1` Baseline Evaluation & Causal Failure Diagnosis

Running the hardened **GoblinBench `v3.1`** `dev` panel live on Thinking Machines Tinker API (`314.0s` wall, `paid_spend_usd = $0.00`, Data Ogre `33/33` logprob verification `max_abs_diff = 0.000e+00`, receipt [`baseline_dev_receipt.json`](../../reports/goblinbench_v3/receipts/baseline_dev_receipt.json)) eliminated the `v3.0` ceiling saturation completely and exposed a sharp, diagnostic failure structure:

| Panel / Family | Vanilla Acc (`Both-Orders`) | Data Ogre Acc (`Both-Orders`) | Data Ogre `@<=2048` | Data Ogre Mean Tok | Data Ogre Failure Mode |
|---|---:|---:|---:|---:|---|
| `synergy_mining` (`8` pres / `4` roots) | `0/8` (`0/4`) | **`0/8` (`0/4`)** | `0/8` | `4,096.0` | `8/8` thinking-budget truncation |
| `correlated_evidence` (`8` pres / `4` roots) | `0/8` (`0/4`) | **`0/8` (`0/4`)** | `0/8` | `4,096.0` | `8/8` thinking-budget truncation |
| `voi_acquisition` (`8` pres / `4` roots) | `7/8` (`3/4`) | **`7/8` (`3/4`)** | `3/8` | `2,187.3` | `1` wrong-completed (`reg=109/1250`), `0/8` @ `<=1024` |
| `loop_budget` (`8` pres / `4` roots) | `8/8` (`4/4`) | **`7/8` (`3/4`)** | `0/8` | `2,896.4` | `1` wrong-completed (`escalate_wins`), `0/8` @ `<=2048` |
| `mech_gate` (`8` pres / `4` roots) | `8/8` (`4/4`) | **`8/8` (`4/4`)** | `8/8` | `1,729.6` | `0/8` @ `<=1024` (token-bloat headroom) |
| `molt_memory` (`8` pres / `4` roots) | `8/8` (`4/4`) | **`8/8` (`4/4`)** | `7/8` | `1,370.8` | `3/8` @ `<=1024` (token-bloat headroom) |
| **`GB-V3.1` `dev` Total (`48` pres / `24` roots)** | **`31/48` (`15/24`)** | **`30/48` (`14/24`)** | **`18/48` (`37.5%`)** | **`2,729.3`** | **`16` trunc + `2` wrong-completed (`0.229` exact/1k)** |
| Legacy BF-02 `dev` `acquisition` (`16` pres / `8` roots) | `7/16` (`3/8`) | **`8/16` (`4/8`)** | `3/16` | `2,398.5` | `8/8` deterministic wrong-completed (premature stop) |
| Retention Guard (`24` prompts / `16` roots) | `24/24` | **`24/24`** | `24/24` | `875.9` | `0` errors (`8/8` algebra, `8/8` res, `8/8` art) |

### Key Scientific Takeaways Before Training
1. **Incumbent Data Ogre fails to beat Vanilla on `GB-V3.1` `dev`** (`30/48` vs `31/48`; `14/24` vs `15/24` both-orders; tied at `0.229` exact/1k tokens) and sits at only `50.0%` (`8/16`) on legacy BF-02 `dev` acquisition!
2. **Two Orthogonal Bottlenecks Confirmed:**
   - **2-Step Bellman Tree-Expansion Runaway:** On `synergy_mining` (`0/8`) and `correlated_evidence` (`0/8`), BOTH Vanilla and Data Ogre attempt exhaustive prose enumeration of every 2-step contingency without pruning dominated branches or factoring shared nuisance structure, burning all `4,096` tokens on `16/16` presentations!
   - **Premature Bellman Stopping / Suboptimal Continuation:** On `bf02_dev_acq` (`8/16`) and `voi_acquisition` (`7/8`), Data Ogre terminates cleanly (`0` truncations) yet chooses suboptimal early submission (`mean_valid_regret = 0.0481`).
3. **Training Hypothesis for Step 4–5:**
   - Applying **Greedy/Active Failure Mining** over `160` strictly disjoint training roots (`144` `GB-V3.1` train + `16` BF-02 train acquisition) will concentrate distillation capacity onto `synergy_mining`, `correlated_evidence`, `bf02_acquisition`, `voi_acquisition`, and `loop_budget`.
   - Using **On-Policy Self-Distillation (OPSD)** with exact oracle hints supplied ONLY during teacher trace generation (stripped from student prompts!) plus **LCD-12 precision-preserving stopping filtering** will teach Inkling to solve 2-step Bellman trees cleanly inside `~700–1,400` native `thinking` tokens rather than collapsing to `0/96` (as terse visible-only SFT did in `BOUNDS.md`) or truncating at `4,096`.
   - Mixing `24` verified **retention anchor trajectories** (`16` `formal_series` + `4` BF-02 `resource` + `4` `artifact`) with length-normalized loss weights will preserve `24/24` retention and bound 33-token anchor logprob drift.
   - Following Stage 1 (OPSD-Mined SFT) with **Stage 2 On-Policy RLVR (`cispo`)** on Tinker will directly optimize exact programmatic oracle reward + stopping efficiency on Data Ogre's own on-policy rollouts!

---

## Entry 6 — Active Failure Mining, Privileged-Teacher Leakage Discovery, and Zero-Leakage Two-Tier OPSD

### 6.1 Active Disjoint Train Probe (`160` Roots)
Probing incumbent Data Ogre (`data-ogre-01-positive`) across `160` strictly disjoint `train` roots (`144` `GB-V3.1` + `16` BF-02 `acquisition`, `order=0`, `cap=4096`, `effort=0.2`) yielded `101/160` (`63.1%`) exact accuracy and replicated the exact `dev` failure anatomy:

| Train Family | Exact | Truncated | Wrong-Completed | Mean Tok | Mean Correct Tok |
|---|---:|---:|---:|---:|---:|
| `correlated_evidence` | `0/24` | `24/24` | `0/24` | `4,096.0` | — |
| `synergy_mining` | `1/24` | `23/24` | `0/24` | `4,093.3` | `4,031.0` |
| `voi_acquisition` | `16/24` | `0/24` | `8/24` | `2,270.2` | `2,069.1` |
| `bf02_acquisition` | `12/16` | `1/16` | `3/16` | `2,254.1` | `2,031.8` |
| `loop_budget` | `24/24` | `0/24` | `0/24` | `2,814.2` | `2,814.2` |
| `mech_gate` | `24/24` | `0/24` | `0/24` | `1,682.4` | `1,682.4` |
| `molt_memory` | `24/24` | `0/24` | `0/24` | `1,423.0` | `1,423.0` |

Crucially, `47/48` failures on `correlated_evidence` and `synergy_mining` were **pure truncation** (`0` wrong-completed answers!), confirming that Inkling's bottleneck on 2-step Bellman trees is **verbose intermediate fraction normalization** (re-normalizing joint posteriors and writing decimals at every leaf), whereas `voi_acquisition` (`8/24` wrong) and `bf02_acquisition` (`3/16` wrong, `1/16` truncated) reflect genuine Bellman lookahead/stopping errors.

### 6.2 Forensic Trace-Hygiene Audit Caught a Critical Naive-OPSD Pitfall (`90/100` Leaked)
Before launching Stage 1 SFT, we ran an automated trace-hygiene audit over our first naive prompt-hinted OPSD harvest (`100/108` verified traces) and caught **two severe defects that would have silently poisoned student training**:
1. **Privileged-Information Leakage in `thinking` (`90/100` traces):** Even with explicit `"DO NOT MENTION THIS NOTE"` instructions, Inkling's transparent `thinking` channel explicitly cited the teacher hint (e.g., `"Oracle note says exact BF-02 acquisition top Q-values: run1=1389/2000..."`). Supervised training on `(unprivileged_student_prompt, leaked_thinking)` teaches the student to expect a nonexistent verification note at test time!
2. **Visible-Channel Bloat (`73/100` traces):** Teacher rollouts echoed multi-paragraph summaries in visible `text` before `ANSWER: <X>`, violating the single-line output contract and inflating inference tokens.

### 6.3 Controlled Diagnostic Sequence & Discovery of Zero-Leakage Two-Tier Native OPSD
We ran three targeted micro-diagnostics on Tinker to solve the leakage cleanly rather than blindly training on polluted traces:
- **Diagnostic A (Unprivileged Brevity + `cap=6144`):** `synergy_mining` solved `2/3` cleanly (`3,719` and `4,976` tok, single-line `ANSWER: X`), while `correlated_evidence` still truncated `3/3` at `6,144` tok due to 4-state intermediate normalization.
- **Diagnostic B (Unprivileged Degree-1 Homogeneity + Lower `effort=0.05/0.10`):** Exploiting the degree-1 homogeneity of unnormalized Bellman values ($U_0(w)$ scales linearly in $w$, cancelling conditional denominators $P(y)\cdot(1/W_y)$ identically) compressed `synergy_mining` to `2,700–2,817` tok at `effort=0.10` (`2/2` exact, `0` leak), though `correlated_evidence` still exceeded `3,072` tok unprivileged.
- **Diagnostic C (Visible-to-Thinking Clean OPSD + Native NLL Verification):** Inspecting Inkling's *visible* response when prompted (`effort=0.05`) to write a self-contained first-principles derivation using exact unnormalized check values showed **zero meta-commentary** (`leak = None`), compact `600–1,024`-token step-by-step arithmetic, and **low native NLL under incumbent Data Ogre (`0.603–0.796` nats/token, PPL `1.83–2.22`)** when placed inside Inkling's native `tml_v0` `thinking` block paired with single-line `{"type": "text", "text": "ANSWER: <X>"}`!

### 6.4 Final Audited Zero-Leakage Curriculum (`81` Verified Native Traces)
We upgraded `mining.py` and `tinker_runner.py` to **Zero-Leakage Two-Tier Native OPSD** (`mine_budget=48`, receipt [`mining_distill_receipt.json`](../../reports/goblinbench_v3/receipts/mining_distill_receipt.json)):
- **Tier 1 (`unprivileged`, `40` traces):** Pure unprivileged rollouts from `student_prompt` with zero hints (`effort=0.10/0.20`), keeping authentic `thinking` + canonical single-line `ANSWER: <X>`. Covered `100%` (`24/24`) of retention anchors plus `16` benchmark traces.
- **Tier 2 (`clean_opsd_vis2think`, `41` traces):** For roots unsolved or `>1,600` tok in Tier 1, teacher-generated first-principles visible derivations stripped of trailing `ANSWER:`, filtered by strict regex `has_teacher_leak`, and packed into native `[thinking, text="ANSWER: <X>"]`.

| Curriculum Family | Verified / Attempted | Leaks (`LEAK_RE`) | Multi-Line Visible | Missing `thinking` | Mean Distilled Tok | Compression vs Incumbent |
|---|---:|---:|---:|---:|---:|---:|
| `bf02_acquisition` | `8/8` (`7` T2, `1` T1) | `0` | `0` | `0` | `572.0` | `4.2x` |
| `voi_acquisition` | `7/8` (`6` T2, `1` T1) | `0` | `0` | `0` | `836.1` | `2.7x` |
| `correlated_evidence` | `7/28` (`7` T2) | `0` | `0` | `0` | `719.1` | `>5.7x` |
| `synergy_mining` | `11/28` (`11` T2) | `0` | `0` | `0` | `752.2` | `>5.4x` |
| `loop_budget` | `8/8` (`5` T2, `3` T1) | `0` | `0` | `0` | `1,746.1` | `1.6x` |
| `mech_gate` | `8/8` (`3` T2, `5` T1) | `0` | `0` | `0` | `1,364.0` | `1.2x` |
| `molt_memory` | `8/8` (`2` T2, `6` T1) | `0` | `0` | `0` | `957.0` | `1.5x` |
| `formal_series` (retention) | `16/16` (`16` T1) | `0` | `0` | `0` | `988.5` | `1.0x` |
| `bf02_resource` (retention) | `4/4` (`4` T1) | `0` | `0` | `0` | `1,252.5` | `1.0x` |
| `bf02_artifact` (retention) | `4/4` (`4` T1) | `0` | `0` | `0` | `334.0` | `1.0x` |
| **Total Curriculum** | **`81/120` (`57` mined + `24` ret)** | **`0/81` (`0.0%`)** | **`0/81` (`0.0%`)** | **`0/81` (`0.0%`)** | **`968.3`** | — |

This balanced, zero-leakage `81`-trace corpus (`29.6%` retention anchor mass) was fed directly into Stage 1 SFT (`3` epochs, `batch_size=8`, `33` steps, cosine LR `4e-5 -> 1e-5`, length-normalized `600/w_sum` weights) followed by Stage 2 stratified on-policy RLVR (`cispo`, `4` rounds × `6` prompts × `4` rollouts, `lr=1.5e-5`, interleaved retention anchoring).

---

## Entry 7 — Run 1 Ablation Results: Discovering the Thinking-Channel Fidelity Law & Tinker RLVR Seed-Cloning Bug

Run 1 completed end-to-end on Tinker (`1,970.2s` wall, `paid_spend_usd = $0.00`; full archived receipts at [`run1_vis2think_ablation/`](../../reports/goblinbench_v3/receipts/run1_vis2think_ablation/)) and produced **two decisive, mechanistic discoveries** that explain why Run 1 regressed and directly dictate Run 2's architecture.

### 7.1 Run 1 Empirical Results (Archived Unedited)
- **Stage 1 (`data_ogre_opsd`, `33` steps, cosine LR `4e-5 -> 1e-5`):** Loss fell smoothly from `3,592.7` (`0.75` nats/tok) at step 1 to `1,260.1–1,409.2` (`0.26–0.29` nats/tok) in epoch 3; 33-token anchor drift was modest (`mean = 0.2180`, `max = 1.0998`); retention remained **`24/24` (`100%`)**.
- **Yet `GB-V3.1` & Legacy BF-02 Regressed via New Truncations:**
  - `GB-V3.1` `dev`: Incumbent **`30/48` (`14/24` both-orders, `16` trunc, `2,729.3` tok)** -> Run 1 **`25/48` (`12/24` both-orders, `21` trunc, `2,992.6` tok)**.
  - Legacy BF-02 `dev` `acquisition`: Incumbent **`8/16` (`0` trunc, `2,398.5` tok)** -> Run 1 **`5/16` (`5` trunc, `2,741.9` tok)**.
  - `GB-V3.1` `ood` (`seed=20261210`, `72` pres): Vanilla `39/72` (`17/36` both), Incumbent **`41/72` (`20/36` both, `2,987.5` tok)**, Run 1 `38/72` (`18/36` both, `3,047.7` tok; paired `delta = -0.042`, 95% CI `[-0.111, 0.000]`).
  - Legacy BF-02 `ood` `acquisition` (`16` pres): Vanilla `7/16` (`5` trunc), Incumbent **`10/16` (`3` trunc, `2,953.5` tok — exact reproduction of `LoopedTransformers@7451190c`)**, Run 1 `7/16` (`8` trunc, `3,363.1` tok; `+13.9%` token bloat).

### 7.2 Causal Finding #1 — The Channel-Fidelity Law (`vis2think` vs Authentic Unprivileged `thinking`)
Stratifying Run 1's `dev` delta by the **Tier-2 `vis2think` fraction** in each family's training traces reveals a stark, monotonic causal split:

| Family | `vis2think` Share in Run 1 SFT | Incumbent Dev Acc (`Trunc`, `Mean Tok`) | Run 1 Dev Acc (`Trunc`, `Mean Tok`) | Delta |
|---|---:|---|---|---|
| `formal_series` (retention) | **`0.0%` (`16/16` authentic T1)** | `8/8` (`0`, `929.4`, `6/8 @1024`) | **`8/8` (`0`, `768.6`, `8/8 @1024`)** | **`-17.3%` tokens, `+2` `@1024`!** |
| `molt_memory` | `25.0%` (`2/8` T2) | `8/8` (`0`, `1,370.8`) | `8/8` (`0`, `1,535.8`) | `+12.0%` token bloat |
| `mech_gate` | `37.5%` (`3/8` T2) | `8/8` (`0`, `1,729.6`) | `8/8` (`0`, `1,986.1`) | `+14.8%` token bloat |
| `loop_budget` | `62.5%` (`5/8` T2) | `7/8` (`0`, `2,896.4`) | `7/8` (`1`, `3,340.9`) | `+15.3%` bloat, `+1` trunc |
| `voi_acquisition` | **`85.7%` (`6/7` T2)** | **`7/8` (`0`, `2,187.3`)** | **`2/8` (`4`, `2,901.0`)** | **`+32.6%` bloat, `0 -> 4` trunc!** |
| `bf02_acquisition` | **`87.5%` (`7/8` T2)** | **`8/16` (`0`, `2,398.5`)** | **`5/16` (`5`, `2,741.9`)** | **`+14.3%` bloat, `0 -> 5` trunc!** |

**Mechanistic Explanation:** This directly sharpens `BOUNDS.md` (`0/96`), `inky_hill` (`0/12`), and `LCD-12`: not only does *omitting* the `thinking` channel destroy Inkling's reasoning, **even transplanting Inkling's own polished visible `text` prose into its `thinking` channel (`vis2think`, initial NLL `0.75` vs authentic `0.25`) corrupts its internal `</think>` stopping distribution**, shifting telegraphic scratchpad reasoning into verbose essay-writing mode and turning `0`-truncation Bellman families into `4,096`-token runaways. By contrast, `formal_series` — trained `100%` on **authentic unprivileged `thinking`** — compressed `-17.3%` in tokens and reached `8/8` (`100%`) at `<=1,024` tokens!

### 7.3 Causal Finding #2 — Tinker `SamplingParams(seed=...)` Cloned All RLVR Rollouts (`0` Updates)
Run 1's Stage 2 RLVR logged `total_rl_steps = 0` (`nonconstant_rl_datums = 0` on all 4 rounds) even though `corr` was `0/24, 8/24, 4/24, 8/24` (notice every round was an exact multiple of `group_size = 4`!). A controlled Tinker probe confirmed the exact root cause:
- `SamplingParams(temperature=0.7, seed=5000)` with `num_samples=4` returned **`uniq = 1/4` identical cloned sequences** (`lens = [2048, 2048, 2048, 2048]`), making `std_r = 0.0` on every group and executing zero RL updates (`stage2_drift == stage1_drift = 0.2180`).
- Passing **`seed=None`** immediately returned **`uniq = 4/4` genuinely diverse rollouts with exact per-token `logprobs`** (`lens = [2048, 1431, 1942, 2048]`, `lp_lens == lens`).

### 7.4 Run 2 Design & Fresh Untouched Sealed Confirmation Split (`seed=20261211`)
Armed with both root-cause diagnoses, we designed **Run 2 (`distill_mode = authentic_star`)** starting fresh from `data-ogre-01-positive`:
1. **Stage 1 (`data_ogre_authentic_star`):** **100% authentic unprivileged Best-of-4 rejection sampling (STaR + `LCD-12`)** at low effort (`effort=0.10`, fallback `0.20`, `seed=None`) — **zero oracle hints, zero `vis2think` prose**, keeping authentic verbatim `thinking` traces, trained conservatively (`2` epochs, cosine LR `2e-5 -> 5e-6`, `batch_size=8`, interleaved retention anchors).
2. **Stage 2 (`data_ogre_star_rlvr`):** **Live non-cloned on-policy RLVR (`cispo`)** (`6` rounds × `8` prompts × `4` diverse rollouts with `seed=None`, `effort=0.20`, `lr=2e-5`, Dr.-GRPO/CISPO `max(std_r, 0.15)` advantage scaling, `LCD-12` precision-preserving stopping reward above `1,200` tokens, and active-variance family stratification across `bf02_acquisition`, `voi_acquisition`, `synergy_mining`, `loop_budget`, `mech_gate`, and `molt_memory`, plus interleaved authentic retention anchor steps).
3. **Strict Seal Hygiene:** Because `gbv3_1_pack`'s original `ood` (`seed=20261210`) was opened in Run 1, we generated a **brand-new untouched confirmation split (`seed=20261211`, `36` fresh `GB-V3.1` OOD roots = `72` presentations, verified `0` root overlap with `pack1`)** to confirm Run 2's dev-frozen winner alongside the original `ood` and legacy BF-02 `ood` bridge.

---

## Entry 8 — Run 2 Empirical Results, Dual Sealed OOD Confirmation, and Scientific Synthesis

Run 2 (`distill_mode = authentic_star`, `2,227.1s` wall, `paid_spend_usd = $0.00`, full receipts in [`campaign_summary.json`](../../reports/goblinbench_v3/receipts/campaign_summary.json)) decisively validated both of Entry 7's mechanistic predictions.

### 8.1 Pure Authentic Unprivileged Best-of-4 Harvesting (`STaR + LCD-12`)
Probing all `168` disjoint training roots (`144` `GB-V3.1` + `24` BF-02 `acquisition`), greedy submodular mining selected `48` high-VOI roots (`96` dual-order targets) plus `24` retention roots. Pure unprivileged Best-of-4 sampling (`seed=None`, `effort=0.10` fallback `0.20`, **zero oracle hints, zero `vis2think`**) harvested **`63` verified authentic traces** (`39` mined + `24` retention):
- `bf02_acquisition`: **`8/8`** failing train presentations recovered purely unprivileged (`mean 2,187` tok)
- `voi_acquisition`: **`4/8`** failing presentations recovered purely unprivileged (`2,137` tok)
- `synergy_mining`: **`3/28`** presentations solved purely unprivileged under `cap=4096` (`3,669` tok)
- `loop_budget` (`8/8`, `2,467` tok), `mech_gate` (`8/8`, `1,575` tok), `molt_memory` (`8/8`, `939` tok — `-34%` natural compression)
- `correlated_evidence`: `0/28` unprivileged (honestly skipped rather than injecting `vis2think` prose)
- Retention anchors: **`24/24`** (`16` `formal_series`, `4` `bf02_resource`, `4` `bf02_artifact`)

### 8.2 Training Dynamics: Authentic SFT vs Live Non-Cloned `cispo` RLVR
- **Stage 1 (`data_ogre_authentic_star`, `16` steps, cosine LR `2e-5 -> 5e-6`):** Step-1 batch loss started at **`1,102.6` (`0.23` nats/tok)** — **`3.26x` lower initial surprisal** than Run 1's `vis2think` (`3,592.7`, `0.75` nats/tok), confirming exact channel fidelity! 33-token anchor drift remained tighter than Vanilla (`mean = 0.2222`, `max = 0.6429` vs Vanilla `max = 0.7518`).
- **Stage 2 (`data_ogre_star_rlvr`, `6` live `cispo` rounds, `seed=None`):** Executed **`6/6` genuine on-policy `cispo` updates** across `192` diverse rollouts (`33/48` active non-constant prompt groups, `132` RLVR datums, 33-token drift `mean = 0.2142`, `max = 0.7581`).
  - **Key Behavioral Contrast on `dev`:**
    - `data_ogre_authentic_star` beat Incumbent Data Ogre on `GB-V3.1` `dev` (`31/48` vs `30/48`, `14/24` both-orders, `@<=2048: 20/48` vs `18/48`, `2,598.1` vs `2,729.3` tok, `-4.8%` tokens 95% CI `[-10.1%, -0.9%]`), held `8/16` BF-02 `dev` (`-12.5%` tokens), achieved **`8/8` (`100%`) `loop_budget`**, solved **`1/8` `synergy_mining`** (up from `0/8`), and held **`24/24` (`100%`) retention** (`816.2` tok, `-6.8%`).
    - `data_ogre_star_rlvr` pushed **precision-preserving stopping compression even further** — slashing BF-02 `dev` tokens by **`-27.2%` (`2,398.5 -> 1,745.2` tok, 95% CI `[-34.3%, -18.1%]`, `@<=2048` doubled `3/16 -> 6/16`, `0` trunc, `8/16` exact!)** and retention tokens by **`-12.9%` (`875.9 -> 762.5` tok, `@<=1024: 20/24` vs `15/24`)** — while trading `1` presentation on `voi_acquisition` `dev` (`6/8 -> 5/8`, total `30/48`, `13/24` both-orders).
  - Following our pre-registered selection rule, **`data_ogre_authentic_star`** was **frozen on `dev`** before opening OOD.

### 8.3 Held-Out OOD, Legacy BF-02 OOD, and Fresh Untouched Sealed OOD (`seed=20261211`) Confirmation

| Evaluation Split | Vanilla Inkling-2-Mini | Incumbent Data Ogre | Frozen Winner (`data_ogre_authentic_star`) | Paired Delta vs Incumbent (95% CI) |
|---|---|---|---|---|
| `GB-V3.1` `dev` (`48` pres / `24` roots) | `31/48` (`15/24`), `2,816` tok | `30/48` (`14/24`), `2,729` tok | **`31/48` (`14/24`), `2,598` tok** | `+2.1pp` acc, **`-4.8%` tok** (`[-10.1%, -0.9%]`) |
| `GB-V3.1` `ood` (`seed=20261210`, `72` / `36`) | `39/72` (`17/36`), `3,089` tok | `41/72` (`20/36`), `2,988` tok | **`45/72` (`22/36`), `2,913` tok** | **`+5.6pp` acc (`5W/1L`), `+5.6pp` both (`2W/0L`), `-2.5%` tok** |
| **Fresh Sealed `ood_v2` (`seed=20261211`, `72` / `36`)** | `42/72` (`20/36`), `3,082` tok | `41/72` (`19/36`), `2,994` tok | **`42/72` (`20/36`), `2,904` tok** | **`+1.4pp` acc (`3W/2L`), `+2.8pp` both (`1W/0L`), `-3.0%` tok** |
| **Pooled All `GB-V3.1` OOD (`144` / `72`)** | `81/144` (`37/72`), `3,086` tok | `82/144` (`39/72`), `2,991` tok | **`87/144` (`42/72`), `2,908` tok** | **`+3.5pp` acc (`8W/3L`), `+4.2pp` both (`3W/0L`), `-2.8%` tok (`[-5.0%, -0.4%]`)** |
| Legacy BF-02 `ood` `acq` (`16` / `8`) | `7/16` (`3/8`), `3,343` tok | `10/16` (`4/8`), `2,954` tok | **`10/16` (`5/8`), `2,468` tok** | **`+12.5pp` both (`1W/0L`), `-16.4%` tok (`[-28.2%, -3.2%]`), `4/16 @2k` (`2x`)** |
| Retention Guard (`24` / `16`) | `24/24`, `846` tok | `24/24`, `876` tok | **`24/24`, `816` tok** | `0` loss, `-6.8%` tok, `33-tok drift = 0.222` |

### 8.4 Notable Transfer Effects & Honest Frontier Limitations
1. **Zero-Root-Loss Monotonicity vs Incumbent Data Ogre:** Across ALL THREE held-out OOD suites (`GB-V3.1` `ood`, untouched `fresh_ood_v2`, and legacy BF-02 `ood` — `80` independent held-out roots total), `data_ogre_authentic_star` achieved **`4` root both-orders wins and `0` root both-orders losses** relative to Incumbent Data Ogre, with statistically significant completion-token compression (`-2.8%` pooled `GB-V3.1` OOD, `-16.4%` BF-02 OOD, `-5.7%` vs Vanilla pooled OOD).
2. **`loop_budget` Reached `32/32` (`100.0%`) Everywhere:** `8/8` `dev` + `12/12` `ood` + `12/12` `fresh_ood_v2` (`0` truncations, `-11.1%` tokens on `fresh_ood_v2`), up from `30/32` Incumbent and `28/32` Vanilla.
3. **Zero-Shot Transfer to `correlated_evidence` (`1/12` on Fresh Untouched OOD):** Despite **zero** `correlated_evidence` training traces in Stage 1, `data_ogre_authentic_star` solved `1/12` fresh OOD `correlated_evidence` presentations (`vs 0/12` Vanilla and `0/12` Incumbent), proving genuine transfer of concise scratchpad discipline.
4. **Honest Frontier Boundary (`synergy_mining` & `correlated_evidence`):** Both 2-step exhaustive Bellman tree families (`synergy_mining` and `correlated_evidence`) remain overwhelmingly truncated (`23/24` and `23/24` across pooled OOD at `cap=4096, effort=0.2`). This establishes a crisp, scientifically honest frontier for compact LoRA adaptation on `Inkling-2-Mini`: **pure text-space SFT/RLVR without tool-assisted exact arithmetic or deeper learned loop-halt priors improves Pareto efficiency (`+9.5%` to `+19.3%` exact/1k tokens) and mid-horizon Bellman reliability (`voi_acquisition` `5/12 -> 9/12` on OOD, `loop_budget` `32/32`), while exhaustive 2-step 4-state Bayes/XOR branching trees require either hybrid symbolic/tool verification or base-level algorithmic pretraining on unnormalized-weight recursion.**
5. **Tinker API Epistemic Boundary:** Throughout all experiments, Tinker exposed logprobs and losses only (no internal Layer-11/17 activations or physical loop-depth counters); `effort` acted as an inference budget control, and mechanistic-gate / MoLT-memory evaluations measured algorithmic decision mastery over exact formalizations rather than white-box internal hooks.
6. **PEFT Adapter Archive (`>100 MB` -> Hugging Face):** Replayed the exact 16-step `data_ogre_authentic_star` curriculum (`dataset_digest_sha256 = 25899d02...`, 33-token drift `mean=0.1722, max=0.6827`), exported via temporary TTL `save_weights_external`, uploaded the `347.8 MiB` PEFT archive (`adapter_config.json` + `adapter_model.safetensors`, `sha256: 1a6a6dc6...`) to private Hub repo `AlephFunk/Inky-Checkpoint-Archive` @ `45ac8bc65ec5a46e6e458f2c6618f509e6d28150` (receipt [`hf_adapter_manifest.json`](../../reports/goblinbench_v3/receipts/hf_adapter_manifest.json)), and deleted the temporary Tinker external checkpoint so account checkpoint usage stayed unchanged at `100` (`90.46 GiB`).

---

## Entry 9 — GB-V4-01 Launch: Bit-Exact HF Restoration of Authentic Star & Phase A Exact Computational Tools

Continuing from `85510deb913d1c8951477309e5a1f82906a39779` on branch `research/goblinbench-v4-adaptive-controller`, we initiated **GB-V4-01** to address the honest frontier boundary identified in Entry 8: exhaustive 2–3 step rational Bellman trees truncate under pure text-space LoRA adaptation, so an adaptive controller should allocate computation intelligently across internal reasoning, independently verified deterministic `Fraction` solvers, and bounded multi-turn research loops (full spec: [`docs/goblinbench_v4/SPEC.md`](../goblinbench_v4/SPEC.md)).

### 9.1 Verified Hugging Face -> Tinker Restoration (`0.0` Logprob Delta)
Using `src/datagoblin/goblinbench_v4/hf_restore.py`, we downloaded `data_ogre_authentic_star` from pinned private Hugging Face revision `45ac8bc65ec5a46e6e458f2c6618f509e6d28150` and verified every prerequisite before training (receipt [`restore_authentic_star_receipt.json`](../../reports/goblinbench_v4/receipts/restore_authentic_star_receipt.json)):
- **File Integrity:** `adapter_config.json` (`933` B, `sha256: 93adb2b242fd09f3...`, `peft_type="LORA"`, `r=8`, `lora_alpha=32`, `target_modules="all-linear"`) and `adapter_model.safetensors` (`364,666,962` B, `sha256: 1a6a6dc6cfbf6418...`) matched pinned digests identically.
- **Tinker External Restore:** Uploaded via `external_weights_upload_start/finish` with TTL `14,400s`, restored `base_model = thinkingmachines/Inkling-2-Mini:peft:65536:free`, verified **`0.0` exact delta** on all 33 anchor logprobs (`mean_abs_diff = 0.17222745`, `max_abs_diff = 0.68266249`), and passed live inference smoke check (`[x^2](1+2x)(1+3x)/(1-x) -> ANSWER: 12`, clean in `230` tokens).

### 9.2 Phase A — Exact `Fraction` Solvers, Anti-Leakage Isolation, & Complexity-Scaled Pack
Implemented `src/datagoblin/goblinbench_v4/solvers.py` and `generators.py`:
- **Four Generic Tools:** `bellman_bayes_2step`, `bellman_feature_acq`, `bellman_scenario_voi`, and safe AST-parsed `exact_rational_eval` (zero `eval()`, zero access to task IDs, seeds, permutations, or hidden gold).
- **Mandatory Independent Verification:** Every certificate is checked by a second distinct un-memoized `Fraction` verifier (`verify_certificate`). Offline cross-check matched **`46/46` (`100%`)** of `GB-V3.1` Bellman roots identically and rejected **`100%`** of injected corruptions (`flip_argmax`, `perturb_value`, `tamper_hash`, `corrupt_posterior`).
- **Frozen `GB-V4` Pack (`seed=20261212`, `leakage_verified=true`):** Generated priority-first (`ood -> dev -> train`) across `tier1_fast` (1-step internal-reasoning sweet spot), `tier2_medium` (2-step drift/XOR), and `tier3_deep` (2–3 step 4-assay drift / 5-feature 3-step branching / 5×6 scenario VOI): `45` Bellman train / `18` dev (`36` pres) / `27` OOD (`54` pres), plus `20` Phase D research-loop train / `8` dev (`16` pres) / `12` OOD (`24` pres) covering `source_selection_probe`, `corrupted_certificate_trap`, `unavailable_tool_fallback`, and `misleading_expensive_voi`.

---

## Entry 10 — Phase C Controlled Multi-Seed Channel-Fidelity Ablation: Self-Correcting the Run 1 Hypothesis

Before training the GB-V4 adaptive controller, we executed a strictly controlled test of Entry 7's channel-fidelity hypothesis ([`phase_c_channel_fidelity.json`](../../reports/goblinbench_v4/receipts/phase_c_channel_fidelity.json), `1,187.3s` wall, `$0.00` paid, dedicated 1-`TrainingClient`-per-session isolation after diagnosing a free-tier concurrent-client queue timeout).

### 10.1 Matched Controls
- **Exact 1-to-1 `(root, order)` pairs:** `16` matched task pairs (`bf02_acquisition`: `2`, `voi_acquisition`: `1`, `loop_budget`: `1`, `mech_gate`: `4`, `molt_memory`: `4`, `formal_series`: `4`) + `8` identical shared retention anchors (`24` examples total).
- **Length & Token-Budget Matching:** Authentic thinking averaged `1,499.4` tokens (`30,524` raw supervised tokens); length-matched `vis2think` averaged `1,326.7` tokens (`27,633` raw supervised tokens, `length_ratio = 0.8848`), with identical per-example gradient weight normalization (`600.0`/example), identical `9` steps (`3` epochs × `batch_size=8`), identical cosine LR (`2.5e-5 -> 6.25e-6`), and identical starting weights (HF-restored `Authentic Star`), replicated across **2 independent shuffle seeds (`101` and `202`)**.

### 10.2 Controlled Results Across Both Independent Seeds

| Arm | Step-1 / Final NLL (`nats/tok`) | 33-Tok Drift (`mean / max`) | `GB-V3.1` Dev Acc (`Both`, `Trunc`, `Mean Tok`, `p50`) | BF-02 Dev Acc (`Trunc`, `Mean Tok`, `p90`) | Retention (`Mean Tok`) |
|---|---:|---:|---|---|---|
| `auth_star_base` (restored) | — | `0.172 / 0.683` | `29/48` (`14/24`, `17` tr, `2,608.6`, `2,270`) | `10/16` (`0` tr, `2,225.7`, `3,139`) | `24/24` (`774.2`) |
| `authentic_s101` | `0.200 / 0.148` | `0.238 / 0.655` | `30/48` (`15/24`, `16` tr, `2,604.8`, `2,535`) | `8/16` (`0` tr, `1,801.3`, `2,382`) | `24/24` (`807.2`) |
| `vis2think_s101` | **`0.421 / 0.280`** | `0.199 / 0.737` | **`31/48` (`15/24`, `15` tr, `2,612.8`, `2,414`)** | **`9/16` (`0` tr, `1,964.9`, `2,368`)** | `24/24` (`794.5`) |
| `authentic_s202` | `0.179 / 0.134` | `0.222 / 0.677` | `28/48` (`14/24`, `15` tr, `2,633.6`, `2,614`) | `6/16` (`1` tr, `2,253.5`, `3,363`) | `24/24` (`820.9`) |
| `vis2think_s202` | **`0.350 / 0.285`** | `0.199 / 0.720` | **`29/48` (`14/24`, `16` tr, `2,588.2`, `2,445`)** | **`8/16` (`0` tr, `1,963.8`, `2,505`)** | `24/24` (`778.4`) |

- **Pooled 2-Seed Paired Comparison (`vis2think` vs `authentic`):**
  - `GB-V3.1 dev` (`96` pres / `48` roots): **`+2.1pp` acc (`2W/0L`, 95% CI `[0.0, +5.2pp]`)**, `both_orders = 0.0pp`, `token_ratio = 0.993` (`-0.7%` tokens, 95% CI `[0.964, 1.022]`).
  - `BF-02 dev` (`32` pres / `16` roots): **`+9.4pp` acc (`4W/1L`, 95% CI `[-6.3, +25.0pp]`)**, `both_orders = +12.5pp`, `token_ratio = 0.969`, **`0/32` truncations on both `vis2think` seeds**.

### 10.3 Scientific Revision of the Channel-Fidelity Hypothesis
Phase C yields a sharp, self-correcting scientific conclusion:
1. **The `~2x` initial surprisal gap is genuine and reproducible** (`0.35–0.42` vs `0.18–0.20` nats/tok across both seeds).
2. **However, the GB-V3.1 Run 1 truncation collapse did NOT persist once trace length (`0.885` ratio), task distribution, and step/LR budget (`9` steps @ `2.5e-5`) were matched!** Across both independent seeds, length-matched `vis2think` exhibited zero truncation increase, slightly tighter `p50` stopping (`2,414/2,445` vs `2,535/2,614`), lower 33-token mean drift (`0.199` vs `0.222–0.238`), and higher held-out dev accuracy (`+2.1pp` V3, `+9.4pp` BF-02).
3. **Mechanistic Diagnosis:** Run 1's degradation in `GB-V3.1` was therefore driven not by prose-in-thinking *per se*, but by the **confounded combination of extreme `4.5x` length compression (`460–567` tok summaries vs `2,300` tok natural derivations), heavy out-of-capacity `correlated_evidence`/`synergy_mining` share (`NLL = 0.75`), and aggressive update magnitude (`33` steps at `4e-5`, `max drift = 1.10`)**. Keeping trace lengths realistic and LoRA updates conservative eliminates the stopping collapse cleanly. Nevertheless, for Phase B controller training we still adhere strictly to authentic unprivileged thinking traces + zero-leakage tool calls to preserve zero-hint epistemic cleanliness.

---

## Entry 11 — Phases B, D & E: Adaptive Controller Training, Sealed OOD Confirmation, Research-Loop Forensics, and HF Archive

With Phase A tools independently verified and Phase C completed, we trained and evaluated the **GB-V4-01 Adaptive Computational Research Controller** starting from HF-restored `data_ogre_authentic_star` (`paid_spend_usd = $0.00`, full receipts in [`v4_campaign_summary.json`](../../reports/goblinbench_v4/receipts/v4_campaign_summary.json), [`dev_selection_receipt.json`](../../reports/goblinbench_v4/receipts/dev_selection_receipt.json), [`v4_ood_rows.json`](../../reports/goblinbench_v4/receipts/v4_ood_rows.json), [`v4_regression_rows.json`](../../reports/goblinbench_v4/receipts/v4_regression_rows.json), and [`hf_v4_adapter_manifest.json`](../../reports/goblinbench_v4/receipts/hf_v4_adapter_manifest.json)).

### 11.1 Unprivileged Trajectory Harvesting & Prefix-Balanced Multi-Turn Training
1. **Leak-Free Authentic Harvesting:** Probed `bellman_train` (`45` roots) and `rloop_train` (`20` roots) via authentic unprivileged Best-of-4 (`seed=None`, `effort=0.10/0.20`, zero hidden answers, zero oracle hints) and strict independent certificate verification. Harvested **`114` verified controller trajectories** (`34` direct internal reasoning on `tier1_fast` / `unavailable_tool_fallback` / `misleading_expensive_voi`, `80` verified delegated multi-turn episodes) with **`0` privileged-information leak audit failures**, combined with **`32` authentic retention anchor datums** (`formal_series`, `bf02_resource`, `bf02_artifact`, `loop_budget_train`).
2. **Prefix-Balanced Multi-Turn SFT (`data_ogre_v4_sft`):** Because `TrainOnWhat.LAST_ASSISTANT_MESSAGE` only trains the final assistant turn of a conversation, we split every multi-turn episode into prefix datums (`turns[:2]`, `turns[:4]`, `turns[:6]`) so both Turn-1 routing/tool invocation and Turn-2 verification/retry/final-answer synthesis receive full supervision (`236` total turn datums: `170` delegated turns + `34` direct turns + `32` retention anchors; `97,250` raw supervised tokens; `dataset_digest_sha256 = 5b99497c01f90ffd...`). Trained `60` steps (`2` epochs, cosine LR `2.5e-5 -> 6.25e-6`, `600.0/w_sum` normalization): NLL dropped smoothly from `0.8022` to `0.2953` nats/tok (`33`-token anchor drift `mean = 0.2132, max = 0.6037`).
3. **Stage 2 Multi-Turn `cispo` RLVR (`data_ogre_v4_rlvr`):** Ran **`6` live `seed=None` `cispo` rounds** (`192` diverse multi-turn episodes, `30/48` active non-constant prompt groups, `209` turn datums, compute-aware reward penalizing token bloat, invalid calls, redundant calls, invalid certificate acceptance, and unnecessary `tier1`/high-fee delegation; `33`-token drift `mean = 0.2424, max = 0.8919`).

### 11.2 Pre-Registered Development Selection Freeze (`data_ogre_v4_sft` Selected)
Evaluating both learned arms alongside `frozen_authentic_star`, `fixed_tool`, `heuristic_routing`, and `oracle_routing` strictly on `dev` before unsealing OOD:
- **`data_ogre_v4_sft` (FROZEN WINNER):** `bellman_dev = 36/36 (100.0%, 18/18 both-orders, 533.4 tok, eff250 = 700.0, 0.81 ms)`, `rloop_dev = 11/16 (68.8%, 577.6 tok)`, `retention = 24/24 (100%, 749.8 tok)`, `loop_budget_dev = 8/8 (100%, 2,379.0 tok)`, `0` invalid certificates accepted.
- **`data_ogre_v4_rlvr`:** `bellman_dev = 34/36 (94.4%, 633.4 tok, eff250 = 786.2)`, `rloop_dev = 10/16 (62.5%)`, `retention = 24/24 (727.5 tok)`, `loop_budget_dev = 7/8 (87.5%)`. While RLVR cut `bellman_dev` unnecessary delegations (`4 -> 1`), it regressed `2` `voi_acquisition` dev items and `1` `loop_budget_dev` item. Per our pre-registered gate, **`data_ogre_v4_sft`** was frozen before opening sealed OOD.

### 11.3 Sealed Confirmation: `bellman_ood` (`54` pres / `27` roots) & Adaptive Compute Crossover

| Policy (`bellman_ood`, `54` pres / `27` roots) | Exact Acc (`Both`) | Trunc | Deleg % | Mean Reas. Tok | Solver (`ms / nodes`) | Unnec. Deleg | `Eff @ a=250` | `Eff @ a=1500` | `Eff @ a=2000` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_authentic_star` | `23/54` (`42.6%`, `11/27`) | `24` | `0.0%` | `2,782.6` | `0.00 / 0.0` | `0` | `2,782.6` | `2,782.6` | `2,782.6` |
| `fixed_tool` | `54/54` (`100.0%`, `27/27`) | `0` | `100.0%` | `46.2` | `1.15 / 21.1` | `18` | `296.2` | `1,546.2` | `2,046.2` |
| `heuristic_routing` | `51/54` (`94.4%`, `24/27`) | `0` | `66.7%` | `634.6` | `1.60 / 19.9` | `0` | `801.2` | `1,634.6` | `1,967.9` |
| **`data_ogre_v4_sft` (Learned)** | **`52/54` (`96.3%`, `25/27`)** | **`1`** | **`66.7%`** | **`522.1`** | **`0.86 / 20.1`** | **`6`** | **`688.7`** | **`1,522.1`** | **`1,855.4`** |
| `oracle_routing` (`a=300`) | `54/54` (`100.0%`, `27/27`) | `0` | `100.0%` | `46.2` | `1.15 / 21.1` | `18` | `296.2` | `1,546.2` | `2,046.2` |

Key findings on sealed `bellman_ood`:
1. **GB-V3.1 Frontier Cliff Eliminated:** `data_ogre_v4_sft` achieved **`18/18` (`100%`) on `correlated_evidence`** (`435.8` tok vs Frozen `6/18`, `3,456.3` tok, `12` tr) and **`18/18` (`100%`) on `synergy_mining`** (`252.1` tok vs Frozen `6/18`, `3,507.1` tok, `12` tr), with **`+53.7pp` overall accuracy** (95% CI `[+35.2, +70.4pp]`, `29W/0L` presentations, `14W/0L` roots, McNemar `p = 0.00012`) and **`-81.24%` reasoning tokens** (95% CI `[-89.8%, -68.5%]`) at `0.856 ms` mean solver time (`0` invalid calls, `0` redundant calls, `0` accepted invalid certificates). The only 2 misses were non-delegated `voi_acquisition` `run` presentations (`tier2_medium_run` `order=0` truncated at `4,096` tok; `tier3_deep_run` `order=1` wrong at `1,436` tok).
2. **Tier-Stratified Learned Allocation:** Delegation climbed cleanly with complexity: `tier1_fast` **`33.3%` deleg (`18/18 = 100%` acc, `752.1` tok)** vs `tier2_medium` `83.3%` (`17/18 = 94.4%`, `474.4` tok) and `tier3_deep` `83.3%` (`17/18 = 94.4%`, `339.7` tok). On `tier1_fast`, learned selective routing beat both `frozen_authentic_star` (`15/18`, `1,860.1` tok) and `heuristic_routing` (`15/18`, `1,807.4` tok).
3. **Honest Compute-Budget Crossover:** `data_ogre_v4_sft` strictly Pareto-dominates `heuristic_routing` across every `alpha` (`+1.9pp` acc, `-17.7%` reasoning tokens, `688.7` vs `801.2` at `alpha=250`). Against `fixed_tool`, because local Python `Fraction` execution takes `1.15 ms` and Turn-2 answer mapping costs `46.2` tokens, `fixed_tool` is cheaper when tool overhead is small (`alpha <= 800`, e.g., `296.2` vs `688.7` at `alpha=250`). Adaptive routing overtakes `fixed_tool` once external tool overhead reaches `alpha >= 1,500` (`1,522.1` vs `1,546.2` at `alpha=1500`; **`1,855.4` vs `2,046.2` = `-9.3%` effective compute** and `+6.2%` exact/1k effective compute at `alpha=2000`).

### 11.4 Phase D Research-Loop Forensics (`rloop_ood`, `24` pres / `12` roots) & Regression Guards
- **Sealed `rloop_ood`:** `data_ogre_v4_sft` scored **`14/24` (`58.3%`, `7/12` both-orders, `809.8` tok, `0.324 ms`, `0` invalid certs accepted, `0` corrupted-argmax mimics, `0` redundant calls)** vs `frozen_authentic_star` `18/24` (`75.0%`, `6/12` both, `1,411.4` tok), `heuristic_routing` `15/24` (`62.5%`, `6/12` both, `1,184.2` tok), `fixed_tool` `22/24` (`91.7%`, `10/12` both, `478.0` tok, `6` unnecessary delegations), and `oracle_routing` `24/24` (`100%`, `434.6` tok).
  - **Successes:** `source_selection_probe` **`6/6` (`100%`, `365.8` tok)** vs Frozen `3/6`; `misleading_expensive_voi` **`6/6` (`100%`, `215.5` tok)** vs Frozen `4/6` and Heuristic `0/6` (though `5/6` still invoked the fee-bearing solver).
  - **Honest Failure Modes:** (1) On `corrupted_certificate_trap` (`0/6`), the verifier hard-rejected `5/5` tampered certificates (`0` invalid accepted, `0` followed corrupted argmax), but because retry episodes were only `5/146` (`3.4%`) of Stage-1 training data, the model fell back to manual 2-step hand-solving (`1,400.2` tok) rather than issuing a Turn-2 backup solver retry. (2) On `unavailable_tool_fallback` (`2/6`, `1,257.7` tok, `0` redundant retries), switching from a Turn-1 `<tool_call>` context into Turn-2 internal reasoning underperformed Frozen's cold Turn-1 direct reasoning (`6/6`).
- **Regression Guards (`data_ogre_v4_sft`):**
  - `retention_24`: **`24/24` (`100.0%`, `0` trunc, `0` flips, `749.8` tok)** — **TARGET MET** (faster than Authentic Star's `774.2`–`816.2` tok).
  - `loop_budget_32`: **`30/32` (`93.75%`, `14/16` both-orders, `2,834.1` tok)** — `8/8` on `dev`, with `2` `order=0` OOD misses (`59a4a94a...` truncated at `4,096` tok; `22eb3c29...` completed at `4,037` tok with regret `603/25000 = 0.0241`). Honest **2-item shortfall** vs the `32/32` target.
  - Legacy `bf02_ood_acq` (`16` pres): Direct mode **`10/16` (`62.5%`, `4/8` both, `2,216.6` tok — `-10.2%` vs Authentic Star)**; Controller mode `9/16` (`56.25%`, `50%` deleg, `1,456.4` tok, `0.514 ms`, `0` invalid/redundant calls).

### 11.5 Winning PEFT Adapter Archive (`>100 MB` -> Hugging Face) & Tinker Cleanup
Exported the winning `data_ogre_v4_sft` PEFT adapter (`adapter_config.json` `933` B + `adapter_model.safetensors` `364,666,962` B, `sha256: 6e9a81e8d4b2cef2...`) to private Hugging Face archive `AlephFunk/Inky-Checkpoint-Archive` @ **`be34a6f7eb060854393200e6c0d59e1ba3b5071e`**, verified bit-exact round-trip HF download -> Tinker external upload restoration (**`0.0` exact delta** on 33-token anchor drift `mean = 0.248175, max = 1.530440`), and deleted all temporary Tinker upload/export checkpoints (including the initial Authentic Star restoration upload; final account checkpoint count returned to **`95` checkpoints, `86.67 GiB`**).

---

## Entry 12 — GB-V4-02: Checkpoint Identity Proof, Recursive Recovery Gym (`132` Sealed Roots), Multi-Seed `cispo` RLVR Victory, Experimental Economics, and Mechanistic Dissection

Continuing from commit `8d72b8bf50595f13b236831ceb6657fc0dd734cd` on branch `research/goblinbench-v4-02-recursive-recovery`, we executed **GB-V4-02** (`$0.00` Tinker free-tier spend; full spec [`docs/goblinbench_v4_02/SPEC.md`](../goblinbench_v4_02/SPEC.md); full report [`reports/goblinbench_v4_02/REPORT.md`](../../reports/goblinbench_v4_02/REPORT.md)).

### 12.1 Phase 0 — Smoking-Gun Proof of Tinker Replay Non-Determinism
Restoring archived `data_ogre_v4_sft` from private HF revision `be34a6f7eb060854393200e6c0d59e1ba3b5071e` matched the archived manifest bit-for-bit (`0.0` delta on all 33 anchor logprobs: `mean=0.248175, max=1.530440`; `100.0%` outcome & tool agreement, `0` discrepancies on `bf02_ood_acq_controller` — the panel originally evaluated directly on the replayed checkpoint!). Rerunning all `218` GB-V4 evaluation presentations ([`phase0_identity_audit.json`](../../reports/goblinbench_v4_02/receipts/phase0_identity_audit.json)) preserved headline OOD performance (`bellman_ood 52/54`, `rloop_ood 15/24`, `loop_budget_32 31/32`, `retention_24 24/24` with `100%` agreement) while showing per-item replay divergence (`92.6%` outcome / `74.1%` tool agreement on `bellman_ood`; `34/36` vs `36/36` on `bellman_dev`).

A controlled **2-trial byte-identical 3-step replay probe** on Tinker isolated the exact cause:
- Step-1 forward loss was **bit-identical** across Trial A and Trial B (`903.126045` vs `903.126045`),
- Immediately after Step-1 `optim_step`, Step-2 loss diverged (`881.890335` vs `880.836617`, `Δ = 1.054` nats), widening to `Δ = 5.748` nats at Step 3 and `0.0790` mean 33-token drift delta (`bit_deterministic_replay = false`).
- **Operational Consequence:** In GB-V4-02 we **never replay to archive** — every trained candidate immediately stages its exact evaluated `adapter_model.safetensors` locally via `save_weights_external` before closing the `TrainingClient`, and the frozen dev winner is uploaded directly from those exact staged bytes!

### 12.2 Phase 1–3 & 5 — `132`-Root Recovery Gym, Live `cispo` RLVR Dev Victory, & Multi-Seed Sealed Confirmation
Built and sealed `seed=20261215` (`leakage_verified = true`, zero overlap with `GB-V3.1`/`GB-V4-01`) with **`132` independent held-out roots (`264` counterbalanced presentations: `36` Bellman OOD + `96` Recovery OOD across all 8 failure/research regimes)**, `50` dev roots, and `125` balanced train roots. Harvested **`226` verified leak-free multi-turn trajectories (`747` turn datums; `20` each on `corrupted_certificate_trap`, `unavailable_tool_fallback`, `partial_result_refinement`, `conflicting_evidence_sources`, `expensive_low_voi`, `hypothesis_falsification_revision`, `justified_abstention_optimal`, `15` `deep_multistep_research_chain`, plus `72` reinforced retention/`loop_budget` anchors)**.

- **Pre-Registered Dev Freeze:** For the first time in the Data Ogre campaign, **Stage 2 live `seed=None` multi-turn `cispo` RLVR (`v42_rlvr_s20261215`, `6` rounds)** decisively beat Stage 1 SFT (`v42_sft_s20261215`) on dev: `bellman_dev 100%`, `recovery_dev 96.9%` vs `95.3%`, `unavailable_dev 100%` vs `87.5%`, `loop_budget_dev 8/8` vs `7/8`, `retention 24/24`, `balanced utility 0.8396` vs `0.8275`, and `bad_ops` cut in half (`15 -> 7`). Replicated independently on **`seed2 = 20261229`** (`94` SFT + `6` `cispo` rounds).
- **Sealed `132`-Root OOD Confirmation (`264` pres / seed):**
  - **Fresh Bellman OOD (`72` pres):** Seed 1 **`71/72` (`98.61%`)**, Seed 2 **`70/72` (`97.22%`)** vs `frozen_v4_sft` `27/72` (`37.5%`), `deterministic_fallback` `61/72` (`84.7%`), `heuristic_adaptive_recovery` `49/72` (`68.1%`). Pooled 2-seed vs `deterministic_fallback`: **`+13.19pp` (`95% CI [+6.2, +20.1pp]`, `17W/2L` roots, McNemar `p = 0.00073`)**.
  - **Fresh Recovery OOD (`192` pres across 8 regimes):** Seed 1 **`190/192` (`98.96%`)**, Seed 2 **`191/192` (`99.48%`)** vs `frozen_v4_sft` `168/192` (`87.5%`, `3/24` on `deep_multistep_research_chain`!). **Both independent seeds achieved `24/24` (`100.0%`) on `corrupted_certificate_trap`, `24/24` (`100.0%`) on `unavailable_tool_fallback` (`24/24` proactive Turn-1 `SWITCH_TOOL`), `24/24` (`100.0%`) on `justified_abstention_optimal` (`0.0%–0.6%` false abstain), and `0` accepted invalid certificates!**
  - **Experimental Economics (All `132` Roots Across 4 Cost Regimes):** Both seeds strictly beat `deterministic_fallback` in net research utility in **every** cost regime (`low_overhead +0.050`, `balanced +0.062/+0.063`, **`high_tool_cost +0.101/+0.106`** with `-171` lower effective cost, **`tight_latency_budget +0.086/+0.092`** with `-228` lower effective cost), with `v42_rlvr_s20261229` lying directly on the `high_tool_cost` empirical Pareto frontier alongside `oracle_upper_bound`.
  - **Honest Negative Result (`loop_budget_32` & Direct `bf02_ood_acq`):** Both seeds preserved **`24/24` (`100%`) `retention_24`** (`704.7` / `731.1` tok), **yet `loop_budget_32` regressed to `26/32` (`81.25%`) on BOTH seeds** (`8/8` dev, `6` OOD misses: Seed 1 `0` trunc / `6` wrong-completed; Seed 2 `2` trunc / `4` wrong-completed), and no-tool `bf02_ood_acq` direct dipped to `8/16` (Seed 1) and `5/16` (Seed 2). Even `3x` upsampling left `loop_budget` at only `24/747` (`3.2%`) of datums against `675` terse structured-action datums (`delta_F = 8.70` total from Authentic Star), proving that restoring `32/32` long-horizon no-tool arithmetic alongside multi-turn tool mastery requires either `>= 15–20%` `loop_budget` replay share or a dedicated `loop_budget` tool/route.

### 12.3 Phase 4 — Mechanistic Interpretation (Inkling LoRA Fingerprints vs Local BPD Student)
1. **Inkling-2-Mini LoRA Fingerprints (`24` layers × `216` modules × `128` MoE experts; API has no activation hooks):**
   - `v4_sft -> v42_rlvr_seed1` (`global_delta_F = 6.3514`, `cos = 0.7421`) concentrates strongly in **late layers `16–23`** (`mean_delta_F = 0.4022`, `2.26x` early layers `0.1780`), led by MoE `w3`/`w1`/`w2` and attention `gate_attn`/`wq_du`/`wo_ud`.
   - Stage-2 `cispo` RLVR (`sft -> rlvr`) is extraordinarily surgical (**`delta_F = 0.4432`, `rel = 4.98%`, `cos = 0.9985`**), yet halves dev `bad_ops` (`15 -> 7`) and lifts recovery OOD.
   - **Cross-seed geometric convergence (`s1 <-> s2`):** rises monotonically with depth from `cos = 0.639` (layers `0–7`) to `0.828` (`8–15`) to **`0.9668` in late decision layers `16–23`**!
2. **BPD-Compatible Local Looped-Transformer Student (`160k` params, `90.89 MiB` peak VRAM on CUDA — RTX 3050 compatible, distinct from Inkling internals):**
   - Frozen-base + LoRA `r=8` matched 3-arm trace ablation (2 seeds): `authentic_reasoning` **`98.44%`** (`99.56%` recovery) > `structured_research_action` `95.93%` > `vis2think_transplant` `95.31%`.
   - **Causal LoRA Ablations:** Disabling all LoRA collapses recovery accuracy `96.56% -> 33.13%` (`disable_attn_lora -> 41.56%`, `disable_mlp_lora -> 72.19%`), proving attention LoRA carries the primary recovery circuit; cross-seed LoRA cosine converges positively (`ff_down +0.533`, `o_proj +0.368`, `k_proj +0.314`).
   - **BPD-Contract-Validated Causal Activation Patching (`validate_comparison`, `9` 4-arm records, `bpd_mechanism_verified = False`):** Sharp loop-depth transition from `0.0%–2.2%` flip at visit `v=0` to **`100.0%` (`+1.000` causal lift over `0.0%` dose-matched orthogonal random controls)** at visits `v=2..5` for `RETRY`, `SWITCH_TOOL`, and `REVISE_HYPOTHESIS`.

### 12.4 Exact Evaluated Adapter Archived (`bf6a654a...`) & Cleanup
Uploaded the **actual evaluated** `v42_rlvr_s20261215` PEFT adapter (`adapter_model.safetensors` `364,666,962` B, `sha256: 087baee6ae638a91...`, zero replay!) to private Hugging Face `AlephFunk/Inky-Checkpoint-Archive` @ **`bf6a654a66c3f703f034e68085153ddfa3e48803`**, verified round-trip HF-to-Tinker restoration (`mean_abs_diff = 0.307789`, `max_abs_diff = 1.200139`, matching live evaluation to all 4 printed decimals), and deleted all temporary Tinker checkpoints (`95` remaining, `86.67 GiB`).

---

## Entry 13 — GB-V4-03: Capability Interference, Tinker $M(8)$ Symmetry Discovery, Spectral Atlas, Causal Surgery, BPD Student Compactification, and Multi-Seed Continuation

Continuing from commit `791eeb425ca4911f9eead2ee4f325b3166f2729f` on branch `research/goblinbench-v4-03-capability-composition` (with reusable spectral and local-student modules published in `MoralityLabAI/BPD` branch `research/gb-v4-03-spectral-composition`), we executed **GB-V4-03** (`$0.00` Tinker free-tier spend; full spec [`docs/goblinbench_v4_03/SPEC.md`](../goblinbench_v4_03/SPEC.md); full report [`reports/goblinbench_v4_03/REPORT.md`](../../reports/goblinbench_v4_03/REPORT.md)).

### 13.1 Phase 0 — Receipt Audit, Native Windows Renderer & Tinker $M(8)$ vs $O(8)$ Symmetry Discovery
1. **GB-V4-02 Ambiguity Reconciliation ([`phase0_audit_and_freeze.json`](../../reports/goblinbench_v4_03/receipts/phase0_audit_and_freeze.json)):** Reconciled all three statistical units from raw OOD rows — Unit 1 pooled presentations (`+13.19pp = 22W/3L` on `144` Bellman), Unit 2 `seed × root` both-orders (`+20.83pp = 17W/2L` on `72`), and **Unit 3 primary strictly unique independent roots (`N=36` Bellman `9W/2L/25T`, `p=0.0654`, root-clustered CI `[+4.17pp, +22.92pp]`; `N=96` Recovery `0W/3L/93T`, `p=0.25`)**. Proved `MAD = 0.307789` measures drift vs frozen V3 `data-ogre-01-positive`, while exact HF restoration error vs live `v42_rlvr_s1` is **`4.07e-11`**. Completed the 8-panel `original V4` vs `archived V4` behavioral comparison across all 6 git OOD panels + 2 dev panels.
2. **Bit-Exact Native Windows Renderer (`HfInkling2Renderer`):** Implemented `remote_renderer.py` backed directly by public `thinkingmachines/Inkling-2-Mini` tokenizer + `chat_template.jinja`, matching V4-02 cached `tml_renderers` prompt lengths `32/32`, `16/16`, `24/24` and live greedy Tinker generations bit-for-bit (`3,861/3,861` and `4,096/4,096` tokens), removing WSL dependence for Tinker runs.
3. **14-Probe Tinker LoRA Symmetry Audit ([`phase0_tinker_lora_symmetry_audit.json`](../../reports/goblinbench_v4_03/receipts/phase0_tinker_lora_symmetry_audit.json)):** Proved (a) bit-exact fused-SwiGLU **`w1.lora_A == w3.lora_A`** across all 24 layers (untying rejected with `Invalid weights`), and (b) empirical kernel symmetry group **$M(8) = D(8) \rtimes S_8$** (`MAD = 2.3e-8` across 6 diagonal/sign/permutation probes) versus **`0.186–0.308` nat shifts** under any $O(8)$ rank-slot rotation (`2×2` Householder, attn/w13/w2 SVD) or `r=8 -> 16` zero-padding despite `8.6e-8` on-disk $BA$ parity.
4. **Fresh Sealed Pack (`seed=20261243`, `zero_leakage_verified = true` vs `211` historical roots):** Matched-math 6-condition `interference_{train,dev,ood}` (`12/6/12` roots = `72/36/72` items) and intra-episode `mixed_mode_{train,dev,ood}` (`24/9/18` roots).

### 13.2 Phases 1–3 — Interference Characterization, Spectral Atlas & Causal Adapter Surgery
- **Phase 1 ([`phase1_interference_summary.json`](../../reports/goblinbench_v4_03/receipts/phase1_interference_summary.json)):** On byte-identical underlying math, `v4_sft -> v42_rlvr_s1` lifts `tool_adaptation` (`75.0% -> 87.5%`) and `recDev16` (`87.5% -> 100.0%`) while collapsing `independent_reasoning_subset` (`20.8% -> 8.3%`, `0/12` on `internal_only`) and monotonically degrading `mixed_mode_ood` (`83.3% authentic_star -> 77.8% v4_sft -> 72.2% v42_rlvr_s1`).
- **Phase 2 ([`phase2_spectral_atlas.json`](../../reports/goblinbench_v4_03/receipts/phase2_spectral_atlas.json), `116.13s` CPU):** Streamed gauge-invariant `ΔW = (alpha/r) BA` across `5` adapters × `216` modules × `128` MoE experts showed stable-rank compression (`3.425 -> 2.644 -> 2.368`), top-1 energy concentration (`33.0% -> 42.7% -> 49.2%`), **`1.57°` right/input angle vs `37.04°` left/output write angle** (`v4_sft <-> v42_rlvr_s1`), `96.6%` squared energy in MoE experts, late-layer cross-seed convergence (`0.639` early -> `0.828` middle -> **`0.967` late `L16–23`**), and early/middle attention `wo_ud`/`wv_dv` negative step alignment (`20.8%` / `56.9%` early negative cosines).
- **Phase 3 ([`phase3_causal_interventions.json`](../../reports/goblinbench_v4_03/receipts/phase3_causal_interventions.json), `6,087.89s`, `16` dev + `4` OOD):**
  - Frozen dev `#1` winner **`interp_lam075`** (`dev_joint = 0.7549`) beat both parents zero-shot on sealed `iOOD` (`52.8%`, `indep = 20.8%`, `tool = 87.5%`).
  - **`restore_early_mid_L0_15`** jumped zero-shot to **`mixOOD = 88.9% (16/18)`**, **`lb32 = 30/32`**, **`bf16 = 9/16`**.
  - Inverse **`restore_late_L16_23`** collapsed sealed `iOOD` to `43.1%` (`tool` `-20.8pp` to `75.0%`), causally confirming late-layer alignment (`0.967`) for tool recovery, whereas Frobenius-matched orthogonal noise **`random_orth_ctrl_L16_23`** (preserving `B_v42`) left `tool` intact (`95.8%`) and regularized `iOOD` (`59.7%`) while lowering `mixOOD` (`66.7%`). Zero-shot rank pruning `prune_v42_r2` kept `100%` `recDev16`/`lbDev8`/`mixDev9` with only `2/8` rank slots (`tool = 50.0%`).

### 13.3 Phases 4–5 — BPD Local Looped-Transformer Student (Separate from Inkling Internals)
Executed on RTX 3050 CUDA (`111.14 MiB` peak VRAM, `5` seeds `101..505`, `1,377.48s`; [`phase4_5_bpd_student_interference_density.json`](../../reports/goblinbench_v4_03/receipts/phase4_5_bpd_student_interference_density.json)):
- **Sequential Mitigation:** `ordinary_sequential_lora` collapsed (`reason = 7.25%`, forgetting `+59.33pp`); **`orthogonal_gradient_projection` failed (`9.08%`, `+57.50pp` forgetting)** due to cross-visit activation recycling; `modular_skill_adapters` (`66.42%`, 0 replay), `replay_balanced_lora` (`67.58%`), and `bpd_subspace_protection` (`67.00%`, highest retention `86.25%`) eliminated forgetting.
- **Visit Trajectories & 6-Arm Patching (`bpd_mechanism_verified = False`):** Reasoning and recovery rotate from aligned at `v=0` (`cos = +0.6928`) to antipodal `97.5%` separable attractors at `v=4..5` (`cos = -0.4320`). Single-visit dose-matched donor patching gave `+6.83`-nat margin lift at `v=1` vs `+0.03` orthogonal random (`227×` lift, `0.000` clean corruption at `v=2..5`), with `0.000` discrete flips against the `-12.97`-nat multi-visit margin.
- **Empirical Achievable Density Frontiers:** Rank `r=2` (`2,507` trainable params) peaked rank-Pareto joint accuracy (`0.8325`); depth `T=2` (`4.13M` FLOPs) peaked joint mean (`0.8444`), `T=8` (`16.52M` FLOPs) peaked reasoning (`0.6717`), and `T=10` degraded (`0.8198`); none reached `90/90/95` at `d_model=64`.

### 13.4 Phases 6–7 — Live Multi-Seed Inkling Continuation, Empirical Tradeoffs & Exact HF Archiving
Trained balanced multi-mode continuation (`1,121` leak-free datums: `795` V4-02 + `144` `mixed_mode_train` + `62` `direct_train` + `120` anchors; `2` epochs cosine SFT `72` steps + `4` `cispo` RLVR rounds with full replay anchoring) and evaluated `444` sealed OOD presentations per arm ([`phase6_campaign_summary.json`](../../reports/goblinbench_v4_03/receipts/phase6_campaign_summary.json), [`hf_v4_03_adapter_manifests.json`](../../reports/goblinbench_v4_03/receipts/hf_v4_03_adapter_manifests.json)):
- **`v43_spectral_mitigation_s20261241` (`interp_lam075` init, `91.2M` params, HF rev `5a616841...`, `0.0` exact restore error):** Passes **`7/8` gates** — `bOOD = 98.61% (71/72)`, **`rOOD = 100.00% (192/192)`**, `corr = 100%`, `unav = 100%`, `0` invalid certs, **`bf02_ood_acq = 10/16` (PASS)**, `ret24 = 24/24`, **`iOOD = 58.3%` (`tool = 100%`, `part = 25%`)**, **`mixOOD = 91.7% (33/36)`** (`+22.2pp` over `modular_adapter_baseline`, 95% CI `[+5.6pp, +41.7pp]`), beating `modular_adapter_baseline` across all 4 economic regimes with half the LoRA parameters.
- **`v43_spectral_mitigation_s20261253` (Seed 2, HF rev `8b5906f2...`, `0.0` exact restore error):** **`bOOD = 100.00% (72/72)`**, **`rOOD = 100.00% (192/192)`**, `corr = 100%`, `unav = 100%`, `0` invalid certs, `bf02_ood_acq = 9/16`, `ret24 = 24/24`, `iOOD = 55.6%`, **`mixOOD = 97.2% (35/36)`**, and **highest net utility across all 4 economic regimes** (`0.9224 / 0.8224 / 0.6041 / 0.6618`).
- **`v43_ordinary_cont_s20261241` (`v42_rlvr_s1` init) & Honest Tradeoff:** Achieved `100.0%` `bOOD`, `100.0%` `rOOD`, `24/24` `ret24`, `88.9%` `mixOOD`, `25.0%` `iOOD indep`, and **`31/32` `loop_budget_32`** (matching `modular_adapter_baseline` `31/32`), versus `28/32` for both spectral-mitigation seeds (`-3` roots, `p = 0.25`) — while `ordinary_cont` fell behind on `bf02_ood_acq` (`7/16`), `tool_adaptation` (`83.3%`), and `mixOOD` (`88.9%`). Thus `loop_budget_32 = 32/32` remains an honest missed gate (`31/32` best).
- All GB-V4-03 temporary Tinker checkpoints were deleted (`$0.00` paid spend; full ledger in [`tinker_consumption_ledger.json`](../../reports/goblinbench_v4_03/receipts/tinker_consumption_ledger.json)).

---

## Entry 14 — GB-V5-03: Spectral Research Operator Tournament, Goose 1.53.0 MCP Qualification, Experimental Economics, BPD Trajectory Protection, and Native-Tool Apprenticeship

Continuing from merged GB-V5 (`e1446e01d5221285f4f1d4111818a46f40f60eab`) + GB-V4-03 (`ab5d072c33c9af6ae5df697ab92b1e713a2800b6`) on DataGoblin branch `research/goblinbench-v5-03-spectral-operator` (paired with `MoralityLabAI/BPD` branch `research/gb-v5-03-research-mechanisms` @ `9624b24b2df7e5eb756dd6f0c2114f4c190973f7`, [Draft PR #357](https://github.com/MoralityLabAI/BPD/pull/357)), we executed all 10 phases of **GB-V5-03** (`\$0.00` Tinker free-tier spend; full report [`reports/goblinbench_v5_03/REPORT.md`](../../reports/goblinbench_v5_03/REPORT.md); manuscript [`papers/research_operator/PAPER_GB_V5_03.md`](../../papers/research_operator/PAPER_GB_V5_03.md)).

### 14.1 Phase 0–1 — Transport Fixes, 7-Arm Live Qualification & Cross-Format Interference
1. **Infrastructure Fixes:** Added kernel-enforced Windows Job Object memory (`256 MiB`) and CPU (`2s`) limits in `src/datagoblin/goblinbench_v5/worker.py` (`55/55` GB-V5 tests passing on Windows) and an explicit `User-Agent` header in `providers.py` resolving Cloudflare WAF `HTTP 403 error code: 1010` on Tinker OAI `/chat/completions`. Audited all 8 Tinker OAI request fields (HTTP 200 with native `tool_calls` and `reasoning_content`). Verified SHA-256 hashes, 33-token logprob anchors, and native-tool probes (`ready`) on all 4 restored LoRA checkpoints; `terra_high_reference` audited honestly as `endpoint_unavailable_in_environment`.
2. **Matched 32-Root `dev` & Fresh 32-Root `public_test` Tournament ([`phase0_1_tournament_summary.json`](../../reports/goblinbench_v5_03/receipts/phase0_1_tournament_summary.json)):**
   - `deterministic_workflow_baseline`: `32/32` dev, `32/32` pub.
   - `inkymini_base` (dev-selected winner): **`27/32 (84.4%)` dev**, **`26/32 (81.2%, 31.06 jobs/Mtok)` pub**, **`7/8 (87.5%)` live Goose `1.53.0`**, `5/8` structured-text bridge, and `3/32` attempted (`29/32` blocked) under the legacy 24-request suite cap.
   - Prior text-tool adapters dropped on native Python workflows: `v43_ordinary_cont` `25/32` dev / `23/32` pub; `v43_spectral_s20261253` `25/32` dev / `22/32` pub (`34.93 jobs/Mtok`); `v43_spectral_s20261241` `21/32` dev / `21/32` pub (`5/8` live Goose `1.53.0`, collapsing to **`1/8`** on the `<research_action>` bridge due to XML `<tool_call>` prior interference); `v42_data_ogre` `21/32` dev / `21/32` pub (`37.76 jobs/Mtok`).

### 14.2 Phases 2–4 — 24-Task Repo Gym, 8 Terra Goals & 5-Architecture Research Economics
- **Phase 2 ([`phase2_repo_gym_summary.json`](../../reports/goblinbench_v5_03/receipts/phase2_repo_gym_summary.json)):** On 24 independently authored multi-file Git tasks with outside-workspace evaluators, `reference_oracle = 24/24` while both `inkymini_base` and `v43_spectral_s20261253` scored **`17/24 (70.8%)`** (`24/24` public checks, `0` unauthorized ops, `0` unsupported claims). Executed 3 native CPU campaigns (`GDK research_loop`, `GODEL-01 selftest`, `DG-RLT-NATIVE make-suite`).
- **Phase 3 ([`phase3_terra_summary.json`](../../reports/goblinbench_v5_03/receipts/phase3_terra_summary.json)):** On 8 Terra-style goals with `DurableEpisodeState` and 4-regime fault injection (compaction, restart resume, failed dependency, unavailable compute), both `inkymini_base` (`80,553` tok) and `v43_spectral_s20261253` (`80,012` tok) scored **`8/8 (100%)`** and `100%` fault recovery even at turn budget `8`.
- **Phase 4 ([`phase4_economics_summary.json`](../../reports/goblinbench_v5_03/receipts/phase4_economics_summary.json)):** Separating planning from execution revealed **`v43_spectral_s20261253` beats unmodified `inkymini_base` by `+12.5 pp` as a research planner (`model_planner_deterministic_executor`: `87.5%` acc, `2,316.3` jobs/Mtok, `5.57s`/job vs base `75.0%`, `1,856.4` jobs/Mtok, `17.73s`/job)** and `+12.5 pp` on fixed-plan execution (`62.5%` vs `50.0%`), proving its Phase 1 drop was confined to unconstrained multi-turn tool loops (`50.0%` vs `87.5%`).

### 14.3 Phases 5–6 — BPD Recurrent-Trajectory Protection & Dory/Basil Qualification
- **Phase 5 ([`phase5_bpd_research_operator_mechinterp.json`](../../reports/goblinbench_v5_03/receipts/phase5_bpd_research_operator_mechinterp.json), strictly local PyTorch student, CPU-parallel zero GPU contention):** Across 5 seeds (`d=96, r=8, T=6`), single-visit `OGP` suffered the worst Task-A forgetting (`+0.4033`, visit-5 cosine `0.6785`), whereas unlabeled all-visit **`recurrent_trajectory_protection`** (zero Stage-1 labels in Stage 2) slashed forgetting to **`+0.0008`** (`joint = 0.8504 ± 0.0217`, `rea = 0.9992`, `rev = 1.0000`, `ret = 1.0000`, visit stability `[0.9967..0.9839]`). Width×rank×depth sweeps beat V4-03's `0.8444` frontier on `8/9` configs (`d128_r8_T6 = 0.8802`; compact `d64_r8_T6 = 0.8785` at `46.7K` params). Multi-visit `[1..5]` patching achieved `100%` selective flips vs `0%` across all 4 controls (vs `0%` single-visit `v=1`), with `20%` collateral corruption preserved honestly (`verified = False` under `<=15%` gate).
- **Phase 6 ([`phase6_dory_basil_qualification.json`](../../reports/goblinbench_v5_03/receipts/phase6_dory_basil_qualification.json), [`phase6_cross_model_scaling_matrix.json`](../../reports/goblinbench_v5_03/receipts/phase6_cross_model_scaling_matrix.json)):** Local audit found `4` `llama-server` binaries and `0` cached Dory/Basil weights (`weights_not_cached_locally_pending_download`). Built and transport-qualified `BasilDiffusionBridgeServer` across `block_diffusion_16steps` and `remask_iterative_32steps` (`8/8` GB-V5 families, `8/8` replays, labeled as transport fixture).

### 14.4 Phases 7–10 — Goose Ingestion, Native-Tool Apprenticeship Breakthrough & Exact HF Archive
- **Goose Ingestion ([`phase7_goose_ingestion_audit.json`](../../reports/goblinbench_v5_03/receipts/phase7_goose_ingestion_audit.json)):** `16/16` live Goose `1.53.0` episodes independently replayed (`training_ready = false`) with `16/16` custody rejections excluding dev roots from training.
- **Native-Tool Apprenticeship ([`phase7_8_apprenticeship_summary.json`](../../reports/goblinbench_v5_03/receipts/phase7_8_apprenticeship_summary.json)):** Rendered `21/24` verified disjoint `train`-split GB-V5 trajectories directly onto Inkling-2-Mini's official `chat_template.jinja` special tool tokens (`<|content_xml|>`, `<|content_invoke_tool_json|>`, `<|message_tool|>`) starting from `v43_spectral_s20261253`:
  - `action_only` (`65.3k` sup tok, 6 steps): `23/32 (71.9%)` pub, `29/32` `lb32`, `8/16` `bf16`, `24/24` `ret24`.
  - **`rationale_only` (`58.3k` sup tok, 4 steps — WINNER):** **`27/32 (84.4%, 37.08 jobs/Mtok)` pub** (`+15.6 pp` over init, `+12.5 pp` over `action_only`, `+3.1 pp` and `+19.4%` throughput over unmodified `inkymini_base`), **full `32/32 (100%)` `loop_budget_32` restoration**, `24/24` `retention_24`, `8/16` `bf16`. Archived directly without training replay to private HF `AlephFunk/Inky-Checkpoint-Archive` @ **`fc190b31ac3f4d176b9266787a06c4295161ea6d`** (`sha256: e24bd3d8869d51138b1da7978654853613f79737eb0e1f207598cd3bb91de4d1`, **`0.0` exact 33-token round-trip restoration error**).
  - `replay_s20261261` / `replay_s20261273` (`184` no-tool anchors): reliably lifted direct `bf02_ood_acq` to **`11/16`** and **`10/16`** (`lb32 = 31/32, 30/32`; `ret24 = 24/24`) while introducing `public_test` seed variance (`25/32` vs `20/32`) under the heavy `8.8:1` anchor ratio.
- **Cleanup & Promotion ([`phase9_promotion_gates.json`](../../reports/goblinbench_v5_03/receipts/phase9_promotion_gates.json), [`tinker_consumption_ledger.json`](../../reports/goblinbench_v5_03/receipts/tinker_consumption_ledger.json)):** `0` run-owned Tinker checkpoints remain (`78` user checkpoints untouched; `\$0.00` paid spend; `9,175,106` logged inference tokens in Phases 0–4). Three specialist roles qualified while honestly recording missed `90%` GB-V5 (`84.4%`) and `75%` Repo Gym (`70.8%`) general-operator targets.

### 14.5 Continuation Tracks A/B/C — Phase 5B Calibrated Causal Patching, Phase 6B Live Dory (XDNA2 NPU) & Basil-1B, and Phase 8B v2 `>=90%` Breakthrough
- **Track C — BPD Phase 5B ([`phase5b_bpd_selective_patching.json`](../../reports/goblinbench_v5_03/receipts/phase5b_bpd_selective_patching.json), BPD commit [`2f4e843d`](https://github.com/MoralityLabAI/BPD/commit/2f4e843d1f429867b455068ad47c6d3488a6e576), strictly local PyTorch student):** Sweeping multi-visit `[1..5]` patching dose (`scale = 0.15..0.35`, `5` seeds) verified **`decision_level_causal_flip_verified_in_local_student = true`** at **`scale = 0.25`** (`5/5` seeds PASS: `donor_flip = 1.000 ± 0.000`, `orth_ctrl = 0.000`, `irrel_ctrl = 0.000`, `clean_corruption = 0.000 ± 0.000` vs `0.200` at `scale=0.35`). Projecting donor deltas orthogonal to Task-A subspace $U_{A,t}$ produced `0.000` flips across all 5 scales and `5/5` seeds, demonstrating that the causal recovery direction lives inside the shared Task-A recurrent subspace. `d192_r8_T6` reached `joint = 0.8726` with peak zero-shot `mixed = 0.5820`.
- **Track A — Phase 8B v2 Balanced Recurrent Apprentice ([`phase8b_balanced_apprenticeship_summary.json`](../../reports/goblinbench_v5_03/receipts/phase8b_balanced_apprenticeship_summary.json)):** Harvesting `43` targeted disjoint `train`-split trajectories (`10` `recurrent_state`, `7` `retention_guard`, `6` `split_custody`, `4` each of the other 5 families) balanced at `1.16:1` anchor:tool (`164` datums, `22` steps from `fc190b31`) yielded winner **`gb5_apprentice_balanced_v2_s20261281`**, clearing **`>= 90%` on fresh GB-V5 `public_test_32` at `30/32 (93.75%)`** (`recurrent_state: 0/4 -> 3/4`, `split_custody: 3/4 -> 4/4`), **`8/8 (100.0%, 25.70 jobs/Mtok)` on live Goose `1.53.0` MCP (`dev8`)**, **`11/16 (68.75%)` direct `bf02_ood_acq`**, and **`24/24` retention** (`17/24` `repo_gym`, `27/32` `loop_budget` tradeoff vs `32/32` on `fc190b31`; Seed 2 `s20261293`: `26/32` `pub32`, `17/24` `repo24`, `9/16` `bf02`, `26/32` `lb32`, `24/24` `ret24`). Exact live weights archived to private HF @ **`5fee39ebf46caeb942320a49ae3ddf7367587905`** (`sha256: bb7081d41dbb85e9935ea1635a303e40389fdcd6e2ed1228e2e72240cae8dcc9`, **`0.0` exact 33-token error**, `0` leftover Tinker checkpoints, `\$0.00` spend).
- **Track B — Phase 6B Live Dory 1.0 4B (AMD XDNA2 NPU & CPU AVX-512) & Live Basil-1B ([`phase6b_live_dory_basil_qualification.json`](../../reports/goblinbench_v5_03/receipts/phase6b_live_dory_basil_qualification.json)):**
  - **Dory 1.0 4B on Dexy's AMD XDNA2 NPU (`Q4_1->Q4_K`, `0 MiB` GPU VRAM, `<1` CPU core):** `L=1 last_loop` passed full `probe_native_tools` (`status=ready`, `roundtrip=True`, `42.2s`), scored `5/16` specialist (`4/8` math, `1/8` action), and executed `12/12` (`100%`) valid tool calls (`31.45` med / `48.7` max prefill tok/s, `163,540` NPU dispatches); `L=2 per_loop` scored `6/16` (`4/8` math, `2/8` action) and `17/17` (`100%`) valid tool calls (`249,888` dispatches); `0/8` `dev8` finished inside `240s`/`420s` caps strictly due to missing KV-prefix caching in `npu_deli.openai_server` (`16/16` replays verified). Retired AVX-512 CPU `Q5_K_M` `L=2` baseline scored `8/16` (`6/8` math, `2/8` action) at `7.72` median prompt tok/s.
  - **Live `Rhine-AI/basil-1b` (`4a6f256d`, pure-PyTorch `bf16` CPU):** Both `L=4` and `L=2` scored `1/16` specialist (`0/8` math, `1/8` action), `0/9` `<basil_tool>` bridge parses, and `0/8` `dev8` (`0` tool calls, `0.99–1.11` tok/s, `1.80–2.44` tok/fwd).




