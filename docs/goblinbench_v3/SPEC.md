# GoblinBench v3.1 (`GB-V3.1`) Specification

**Schema:** `datagoblin-goblinbench-v3.1`  
**Legacy Bridge Schema:** `dg.gb_bf02.v1`  
**Package:** `src/datagoblin/goblinbench_v3/`  
**Predecessors Preserved:** `research_v2`, `research_v2_1`, `skill_factory` (`GB-SF-09`/`GSF-10`), `goblinbench_bf01`, `goblinbench_bf02`.

## 1. Design Principles

1. **Native Chat-Rendered Dual-Order Evaluation (No Unwrapped 1-Token Probes):** Every multi-option task is evaluated through the model's native chat renderer (e.g., `tml_v0`, `effort=0.2`, `temperature=0`, `seed=0`, `cap=4096`) under **two independent option permutations** (`order=0` and `order=1`) with an exact single-line `ANSWER: <letter>` extraction contract. Both orders must match an exact optimal action for `both_orders_correct = True`.
2. **Exact Rational Dual-Oracle Verification:** Every task in all six families plus the formal power-series retention suite is scored in exact `fractions.Fraction` arithmetic by a primary solver and cross-checked by an independent enumerator/tree verifier. Any discrepancy aborts pack generation.
3. **Zero Ceiling Saturation & Multi-Step Adversarial Regimes (`v3.0 -> v3.1` Hardening):** An initial `v3.0` pilot (`44/48` on Data Ogre) revealed saturation on 4/6 single-step families. `v3.1` hardened all four into sequential Bellman, cumulative-error, or stochastic escalation games (`30/48` Data Ogre, `31/48` Vanilla on `dev`) so shallow heuristics fail while exact rational reasoning remains uniquely optimal.
4. **Compute-Budgeted Pareto Frontier:** All rollouts report exact accuracy at completion caps `<=512`, `<=1024`, `<=2048`, and `<=4096` tokens, `exact / 1k completion tokens`, mean rational oracle regret, **wrong-completed rate** (`clean=True, correct=False`), and **truncation rate** (`clean=False`).
5. **Strict Split Custody & Cross-Domain Retention Guard:** `ood`, `dev`, and `train` are generated priority-first (`ood -> dev -> train`) from disjoint cryptographic seed namespaces with structural OOD scaling and canonical semantic-key deduplication across all splits. Every trained adapter is gated by a **cross-domain retention guard** (formal power-series algebra + legacy BF-02 `resource`/`artifact` + exact 33-token Data Ogre anchor logprob drift).

## 2. Six Exact-Oracle `GB-V3.1` Task Families

| Family | Motivating Advance | Exact Utility / Oracle (`Fraction`) | Non-Trivial `v3.1` Regimes | OOD Shift |
|---|---|---|---|---|
| `voi_acquisition` | BF-02 partial-info Bellman planning | Exact posterior Bellman DP cross-checked by full-tree recursion | Balanced `run` vs `submit` VOI tension, multi-step lookahead, unsafe-artifact penalty | 5 experiments × 6 scenarios (vs 4 × 4), shifted budgets |
| `synergy_mining` | Greedy Data Mining (`GDM-01/02`, `GDM-TASTE-01`) | Exact **2-step adaptive sequential feature acquisition** Bellman DP (`steps_left=2`, branch-specific step-2 choice) | `synergy_decoy` (XOR pair beats noisy single-feature decoy), asymmetric branch lookahead, `null_stop` | 5 candidate features, tighter budgets, richer joint tables |
| `correlated_evidence` | Correlated Replication & Drift (`RTA-03`) | Exact **2-step** nuisance-conditioned `(H, Z)` Bellman DP with `drift_p_pos` assay drift & diagnostic probe (`fits_left=2`) | Shared-nuisance replication reversal, diagnostic-then-assay sequencing, round-2 assay drift | Higher wrong-claim penalty, 3-assay drifted menus |
| `molt_memory` | Mixture of Loops (`MoLT-KV`/`U-MoLT`, `MOLT-07`, `LCD-15`) | Dual sub-modes: (a) **diamond DAG cumulative path error** + multi-hop `cascade_repair` / `reuse_fallback` / `acquire_and_reuse`; (b) **conditional nonlinear `MOLT-07` rank knapsack** (`radius * tail + hessian * radius^2 <= error_cap`) | Cumulative ancestor error overflow, multi-hop repair cost vs full recompute, negative-savings cache trap | Deeper 6-node diamond DAGs, 4-block knapsacks, tighter error ceilings |
| `mech_gate` | MechInterp Steered Training (`Mechanist-Gym`, `BPD`, `SAE-Muon`, `VOI-02`) | Exact **2-step sequential mechanistic intervention** over 3 hidden failure regimes `R in {0,1,2}` with paid diagnostic `probe(p)` + hard `tau_util` and `min_rare_retention` safety gates | Same-Frobenius-norm opposite-behavior decoys, regime-conditioned safety violations, paid probe VOI vs immediate commit/abstain | Tighter `tau_util` & rare-retention gates, noisier probes |
| `loop_budget` | Looped Transformers (`BF-01`, `LCD-12`, `DG-META-01`) | Exact **3-to-4 task coupled adaptive `K=1 -> K=3` stochastic escalation** knapsack under hard worst-case token & work caps | Expected-vs-worst-case escalation trade-off, `peaked`/`harmful`/`cliff` recurrence profiles, infeasibility cliff (`-1`) | 4-task coupled pools, tighter shared token & work caps |

## 3. Companion Panels

- **Legacy BF-02 `acquisition` Bridge (`dg.gb_bf02.v1`):** Byte-exact reproduction of `seed=20261209` BF-02 `dev` (8 roots × 2 orders = 16) and fresh `ood` (8 roots × 2 orders = 16, excluding the 2 legacy probe roots) for apples-to-apples comparison against prior Data Ogre results (`8/16` dev, `10/16` OOD).
- **Retention & Drift Guard:** 8 fresh formal power-series algebra problems (`A(x)B(x)/D(x)` coefficient extraction), 4 BF-02 `resource` × 2 orders, 4 BF-02 `artifact` × 2 orders (24 prompts total), plus exact 33-token logprob drift against Data Ogre's pinned restore reference (`data-ogre-01-positive`).

## 4. Training, Hygiene, and Statistical Selection Protocol

1. **Active Submodular Failure Mining:** Incumbent Data Ogre is probed on 160 disjoint `train` roots (`144` `GB-V3.1` + `16` BF-02 `acquisition`); a submodular marginal utility score selects the highest-VOI failing/bloated roots with guaranteed per-family coverage (`min_per_family=4`).
2. **Zero-Leakage Two-Tier Native Self-Distillation (Clean OPSD):**
   - *Tier 1 (Unprivileged):* Sample directly from `student_prompt` with zero hints at `effort=0.10`/`0.20`; retain authentic `thinking` + single-line `ANSWER: ...` when verified `<=1600` tokens.
   - *Tier 2 (Visible-to-Thinking Clean OPSD):* For roots unsolved or bloated in Tier 1 (e.g., 2-step Bellman families), prompt the teacher (`effort=0.05`) with exact algebraic check values to emit a self-contained first-principles derivation in its visible response, strip `ANSWER: ...`, enforce a strict zero-leakage regex filter (`has_teacher_leak`), and pack into native `tml_v0` `[thinking, text="ANSWER: ..."]`.
3. **Two-Stage Continuation Training on Tinker Free Tier (`$0.00`):**
   - *Stage 1 (`data_ogre_opsd`):* Native `tml_v0` SFT with per-example length-normalized weights, cosine LR decay, and interleaved retention anchors (`formal_series`, BF-02 `resource`/`artifact`).
   - *Stage 2 (`data_ogre_opsd_rlvr`):* Stratified on-policy RLVR (`cispo`) with exact oracle rewards, gentle stopping-efficiency shaping (`>1400` tok), and interleaved retention anchoring.
4. **Frozen Dev Selection & Sealed OOD Confirmation:** Pre-registered selection on `dev` + retention guard freezes the winning candidate before opening `ood` (36 roots × 2 orders = 72) and legacy BF-02 `ood` acquisition (8 roots × 2 orders = 16). Uncertainty uses **root-clustered paired bootstrap** (10,000 resamples) and exact two-sided McNemar tests.
