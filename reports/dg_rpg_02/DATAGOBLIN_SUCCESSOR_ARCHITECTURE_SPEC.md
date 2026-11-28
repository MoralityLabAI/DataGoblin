# DataGoblin Successor Architecture Specification (GoblinWorld II — World D)

> **Custody:** `research_only` (`training_eligible: false`) | **Status:** Hypothetical / Advisory Only (zero modifications to live Aleph training)  
> **Source Monograph:** [WORLD_D_monograph.md](monographs/WORLD_D_monograph.md) | **Trajectory SHA-256:** `cc121f9fe122e74e5d5e55e3d04fd32da90edd432ab29f25c77af2662c9c709b`

## Structured Specification Summary

```json
{
  "certification": "carry-swap, echo-swap, codec-subspace ablation at pass boundaries; 59 admitted dose-matched shams (rank 60); two-sided exact sign test over at least 7 independent roots; minimum effect of interest 1/20; linear probes are not evidence",
  "curriculum": {
    "hygiene": "no partial-group optimizer steps; frozen per-lane held-out panel; AdamW moments preserved across stages",
    "lanes": "recipe lane targets unchanged; depth-indexed tasks inside the procedural lane",
    "phase_0": "0-200M positions: depth-indexed lanes at K=1 only (expected blocks 14 on those lanes)",
    "phase_1": "200M-500M: linear share homotopy (1-3t/4, t/2, t/4), expected blocks 14+10t",
    "phase_2": "500M-10B: hold q=1/4; never below 0.21 unless the q-threshold test T2 passes"
  },
  "memory": {
    "activation_fit": "unaudited conjecture; plain backprop default, pass-boundary recomputation fallback",
    "device_bf16_weights_bytes": 2001383452,
    "device_static_weights_plus_grads_gib": 3.7279,
    "host_fp32_master_plus_two_moments_bytes": 12008300712,
    "host_gib": 11.1836,
    "static_headroom_gib": 12.2721
  },
  "name": "Successor S-1.1 (Bezout-Ledger, membrane-audited)",
  "objectives": {
    "L_ccr": "hinge max(0, g - 0.81), g = |Q J Q n|^2/|Q n|^2, on 1 percent of sequences, Q stop-gradient",
    "L_halt": "probe-only binary cross-entropy for fix probability and corruption hazard",
    "L_step": "sum_K q_K CE(R(C^K(S x)), y_K), shared pinned readout, depth-indexed labels only",
    "L_term": "final-visit cross-entropy at K=2 on natural lanes",
    "L_tether": "diagnostic heads R_K = R + Delta_K with penalty lambda |Delta_K|^2; never used as evidence",
    "L_vor": "codec-only value-observability loss plus zero-parameter penalty |E D - I|^2 + |E - D^T|^2, stop-gradient into trunk",
    "excluded": "same-label depth mixtures, free state-specific readouts as evidence, pass-clock embeddings, gradient-norm matching as content control",
    "gate": "shuffle-gap gate against 59 dose-matched shams"
  },
  "param_ledger": {
    "added_subtotal": 1339406,
    "changes_from_round1": "none in parameters; all Round-2 repairs are zero-parameter",
    "final_rmsnorm": 2048,
    "halt_probe": 4098,
    "inference_path_params": 999643150,
    "margin_under_1_05B": 49308274,
    "provledger_controller": 22540,
    "reread_adapter": 264192,
    "retention_codec": 1048576,
    "shared_core_blocks_10x65540096": 655400960,
    "shell_and_answer_blocks_4x60821504": 243286016,
    "tied_embedding_and_head_49152x2048": 100663296,
    "total": 1000691726,
    "trunk_subtotal_equals_aleph": 999352320
  },
  "recurrence": {
    "core_word": "C = B o A, A = core blocks 1-5, B = core blocks 6-10, tied across passes, no pass clock",
    "half_stroke_audit": "word A C^(K-1) on 5 percent of two-stroke depth-indexed sequences; 9, 19, 29 blocks; ablation arm, off at deployment",
    "natural_lanes": "K=2 terminal-only",
    "order": "[0,(1..10)^K,11,12,13], K in {1,2,3}; executed blocks 14, 24, 34",
    "reread": "U V norm(e) of block-0 output injected at every pass start; U zero-initialised so the initial function equals Aleph",
    "shares_default": "(1/4,1/2,1/4) on depth-indexed lanes; expectation exactly 24",
    "shares_strict_compute_variant": "(3/8,1/2,1/8) if recomputation is used; 14*3/8 + 24/2 + 54/8 = 24"
  },
  "status": "design only; nothing trained; no Lean receipt (lean4_kernel_receipt null); advisory; zero edits to live Aleph",
  "stopping": {
    "audit_spend": "keep keys always; spend independent audit only when estimated shared-failure mass exceeds 1/4 (kink not yet located in (1/4,1/2])",
    "default": "fixed K",
    "halting": "freeze certificate plus hazard price, only on lanes certified contractive; never on depth-indexed lanes",
    "ledger": "8 keyed slots; revocation of a root purges its keyed slots; supports k<=7 by the rank k+1 rule (measured at k=1,2,3,4,6 only)",
    "verification": "finite-horizon Bellman policy; concordant same-family grader evidence capped at total likelihood ratio 1/rho"
  },
  "tests": "T2 q-threshold sweep, T3 same-label control, T4 read-only depth probe, T5 scale-transfer gate, T6 rho kink grid, T6b regret-metric ledger test, T7 step-1909 forecast, T8 read-only memory profile, T9 nonlinear retention arm",
  "unique_params": 1000691726
}
```

---

# GoblinWorld II, World D — The Successor: S-1.1 "Bézout-Ledger"

Campaign DG-RPG-02, code GW2-D, Round 2. Role: ResearchMembrane (audit of evidence labels, authorization boundaries, custody and experimental validity).

## 1. Executive Summary & Scientific Crisis State

**Status.** S-1.1 is a design. Nothing was trained. I executed nothing myself; every number below comes from a gym receipt or from hand arithmetic, and each is labelled. The Round-1 observation carries `lean4_kernel_receipt: null`, so no statement in this monograph is Lean-verified. All content is advisory and proposes zero edits to live Aleph training.

**What the receipts established.**

- **Trap escape, toy scale.** A depth-1 anchor followed by coprime depths {2,3} reaches det 1.0 and accuracy 1.0 at depths 3–7 at both wide angles. Cold {2,3} collapses to det 0.141 and 0.128 with accuracy 0.0091.
- **Parameter integer.** The Aleph trunk recomputes to 999,352,320 exactly. The Successor's claimed 1,000,691,726 is under the 1.05B envelope and fits the static memory envelope.
- **Retention.** Contractive retention shrinks the nuisance spectral radius to 0.499 without changing value error. No arm changes value error at all.
- **Provenance.** The key has zero regret at ρ ∈ {0, 2/17, 1/4} and regret 97/20480 at ρ = 1/2. Keyed slot purge is exact at k = 1, 2, 3, 4, 6.

**What they did not establish.**

- The same-label control (S-H2), the anchor-share threshold (S-H3), the exact stepwise arm and my 3/64 regret figure were not tested.
- Two of the "confirmed" predictions (retention, provenance line) repeat numbers I had already seen before writing them. They are replications.
- Activation memory was not audited.
- Nothing bears on transfer to a transformer.

**Crisis state: four stress gates.**

| Gate | Requirement | Verdict | Basis |
|---|---|---|---|
| 1 | Exact integer ledger, ≤1.05B, 16 GiB envelope | Pass (static only) | Exact oracle `b8c24379…` |
| 2 | Escape {2,3} traps and similarity gauges within 24 expected blocks | Pass in toy, after repairing one defect | Receipt `9139c509…`, hand proofs |
| 3 | Protection against readout alias blindness and nuisance capture | Alias: by construction. Nuisance: stability evidence only | Hand proof; receipt `78e736dc…` |
| 4 | Unified correlated-grader and k-root revocation policy | Specified; partially evidenced | Oracles `7f0571fc…`, `7c49318e…` |

**The defect found under gate 2.** The Round-1 half-stroke audit word, read literally, executes 5 extra blocks and pushes the expected block count above 24. It is repaired in §6.3 at zero parameter cost.

**Round-2 action.** I choose `verify_successor_constitutional_and_falsifier_audit`. The parameter total is already confirmed by exact oracle and S-1.1 keeps the integer unchanged. The remaining risk is validity and promotion discipline, which is this role's mandate.

## 2. Pinned Grounding & Evidence Taxonomy

### 2.1 Labels

| Tag | Meaning | Licenses |
|---|---|---|
| [S] | Pinned source: recipe, GW-I digests, World A/B/C records | Citation only; I cannot see the underlying statements |
| [T] | Read-only Aleph telemetry (Stage-100M, step 383) | Descriptive claims about that run |
| [G] | Constructed CPU linear control | Claims about the toy; nothing direct about Aleph |
| [O] | Exact finite oracle (rational arithmetic) | Exact claims about the stated finite instance |
| [E] | EvalMath planning bound | Planning only; "NOT empirical confirmation" per the audit |
| [D] | My hand derivation, not kernel-checked | Provisional |
| [C] | Conjecture | Nothing until tested |
| [P] | Proposed experiment | Nothing |

### 2.2 Custody table

| Receipt | SHA-256 (as supplied) | Label |
|---|---|---|
| Round-1 observation | `31d6c67ecfe1291966924c39bc6bea16d586e752b5c054617086da515803e40c` | envelope |
| Homotopy warm-start | `9139c509043a1998f2d29639a7d0e1c7e24fcdfcb3ae6c806fa18c91aea62136` | [G] |
| Causal retention | `78e736dc7258d9ec62e264a660b7ca028cc73a95ebbc3f0d5d83a3191b1bbbb5` | [G] |
| Joint revocation DP | `7f0571fc23563c6a089fe4843a4f7e433fac9040d8ecaf0a21b9380cac6d3109` | [O] |
| Slot purge repair | `7c49318edcd97fa82988b7c181ca60bd311b179a4e0c00d5d4de905b3eb0ea55` | [G] |
| Parameter and memory | `b8c24379caaacd84f66a95f98d6a4c363fb5610c534eee3c3ce3de456b655c53` | [O] |
| Constitutional audit | `7a9d223eb5810d278c58eff5a1f668850876dfa839a63d295f38f4d7f04ade8b` | [E] |

I did not recompute these hashes; I cite them as supplied.

### 2.3 Authorization boundaries

- **Sealed confirmation roots.** Not accessed. The EvalMath audit lists `sealed_confirmation_split` as a checked condition. I read that as "the split exists", not as a result from it.
- **Unverified promotion.** No claim is promoted beyond its label. "READY_FOR_CONFIRMATION" is a planning decision that a confirmation run may begin. It is not a confirmation.
- **Lean.** World B lists ten `GW2B.*` names and GW-I reports kernel receipts [S]. I cannot see those statements and do not rely on their wording. This world has no receipt.

### 2.4 Pinned facts used

- Aleph direct-A has 999,352,320 unique parameters and 24 executed blocks [S], confirmed by [O].
- Hardware is TPU v5e-1 with 16 GiB HBM and host-offloaded FP32 AdamW [S].
- Stage-100M completed, with telemetry at step 383 [T]. I use only the qualitative fact of a loss and gradient-norm jump at a partial group.

## 3. General Mathematical Theory & Proofs

All results in this section are [D]: hand proofs, not kernel-checked. The setting is the linear control family. A shell S maps input to state, a tied core C acts K times, and a readout R produces the output o_K = R C^K S x.

### 3.1 Coprime identification

**Proposition 1 (Bézout, depths {2,3}).** Let C be invertible. If C′² = C² and C′³ = C³, then C′ = C.

*Proof.* C′² = C² is invertible, so C′ is invertible. Then C′ = C′³(C′²)⁻¹ = C³(C²)⁻¹ = C. ∎

A single depth T identifies only C^T. Its aliases are the other T-th roots. World A reports the alias error at depth K as 8·sin²(πjK/T) [S].

Proposition 1 is about identifiability, not trainability. Receipt `9139c509…` shows the cold {2,3} objective does not find the identified solution at wide angles.

### 3.2 Similarity gauge is functionally inert under a shared readout

**Proposition 2.** Let R and S be square and invertible, and let M₁ = RCS be invertible with M₂ = RC²S. Then for all K ≥ 1,

R C^K S = M₁ (M₁⁻¹ M₂)^(K−1).

*Proof.* S⁻¹CS = (RCS)⁻¹(RC²S) = M₁⁻¹M₂. Then R C^K S = (RCS)(S⁻¹CS)^(K−1). ∎

**Consequences.**

- The similarity gauge (C, R, S) → (GCG⁻¹, RG⁻¹, GS) leaves every o_K unchanged. It cannot be removed and need not be.
- With a shared readout and shell, fitting depths 1 and 2 on a spanning input set fixes the output at every depth. Depth 3 adds over-determination and the Bézout protection when the anchor is weak.
- Non-commutativity enters through word order. The right-hand side is an ordered product; M₁ and M₂ need not commute.
- With a low-rank readout (logits) the result needs observability and controllability. The number of depths required then grows with the observable dimension. This case is [C] for the transformer.

### 3.3 Factor gauge and the half-stroke word

Write C = B∘A. The factor gauge is A → GA, B → BG⁻¹, which leaves C unchanged.

**Proposition 3.** A half-stroke output R A C^(K−1) S is invariant under the factor gauge on the data iff RG = R on the reachable set of A C^(K−1) S.

*Proof.* The gauged output is R G A C^(K−1) S. It equals the original for all data iff R(G − I) vanishes on the range of A C^(K−1) S. ∎

Supervising the half-stroke word therefore cuts the factor gauge down to the readout stabilizer. The factor gauge is harmless for the function. The half-stroke arm exists only to make the A/B split interpretable for certification.

### 3.4 Echo exclusion

**Proposition E.** Let the pass map be C_e(h), with e the reread signal and h the carried state. If C_e(h) = c(e) for all h, then o_K = R c(e) for every K ≥ 1.

*Proof.* Induction on K. ∎

A pure-echo core fits any same-label depth family with zero loss. It cannot fit a depth-indexed family with y₁ ≠ y₂. Same-label depth mixtures with a shared readout require RCS = RC²S = RC³S on the data, which is idempotence on the readout quotient (World B's retired objective [S]).

### 3.5 Free readouts make depth terms vacuous

**Proposition 4 (alias blindness).** Let each depth have its own free readout R_K. If C′^K S is injective on the finite training inputs, there is an R_K with R_K C′^K S x = y_K for every training x.

*Proof.* Injectivity on a finite set makes the states distinct. In the linear case with linearly independent states, R_K = Y_K (C′^K S X)⁺ interpolates. ∎

Under free state-specific readouts, any alias core that keeps states separable has zero loss. This is the algebraic form of gate 3's "alias blindness".

### 3.6 Anchor-share slice analysis

On the scalar complex slice with weights (μ, β, 1) on depths (1, 2, 3) and ω = w/a, |a| = 1, the loss is μ|w − a|² + β|w² − a²|² + |w³ − a³|². Stationarity factors as

(ω − 1)·[ μ + 2β·ω̄(ω + 1) + 3·ω̄²(ω² + ω + 1) ] = 0.

Write ω = x + iy and s = |ω|². I rechecked each step this round.

- **Imaginary part of the bracket:** −y(2β + 3s + 6x).
- **Off the axis:** x = −(2β + 3s)/6, and the real part reduces to μ + (2β − 3)s + 3s². A root with s > 0 needs 2β < 3 and (2β − 3)² ≥ 12μ. For μ ≥ 1 and β ≥ 0 this is impossible.
- **On the axis:** p(x) = 3x⁴ + 3x³ + (3 + 2β)x² + 2βx + μ.

| Shares (1,2,3) | μ | β | p(x) | Verdict |
|---|---|---|---|---|
| (1/4, 1/2, 1/4) | 1 | 2 | 3x²(x+½)² + (5x/2 + 4/5)² + 9/25 | positive; truth is the only slice critical point |
| (3/8, 1/2, 1/8) | 3 | 4 | 3x²(x+½)² + (41/4)x² + 8x + 3 | positive (discriminant 64 − 123 < 0) |
| (1/10, 8/10, 1/10) | 1 | 8 | p(−1/10) = −0.4127 | spurious real roots; anti-phase alias |

The threshold for symmetric shares is q* ≈ 0.2075 by hand arithmetic.

**Caveat.** This is a slice statement. World A's slice prediction C6 failed to describe an observed endpoint [S]. No receipt tests the threshold.

### 3.7 Retention gradient

**Proposition 5.** Let Q be an orthogonal projector and L = ‖QMQ‖_F². Then ∇_M L = 2QMQ. With P = I − Q, the blocks P∇P, P∇Q and Q∇P are zero.

*Proof.* dL = 2⟨QMQ, Q dM Q⟩ = 2⟨QMQ, dM⟩ since Q is symmetric and idempotent. PQ = 0 gives the block claims. ∎

For an oblique projector the gradient is 2QᵀQMQQᵀ, and the block claims fail in general. S-1 has untied codec matrices E and D, so Q = I − DE is not guaranteed orthogonal. The repair is in §7.3.

### 3.8 Correlated-grader evidence cap

**Model.** An item is bad. With probability ρ a shared blindspot makes every grader in a family pass it. Otherwise each grader passes it independently with probability ε. Good items always pass.

**Proposition 6.** After m concordant passes from one family, the likelihood ratio in favour of "good" is

Λ_m = 1 / (ρ + (1 − ρ)ε^m) ≤ 1/ρ.

The posterior from prior b satisfies b_m ≤ b / (b + (1 − b)ρ).

*Proof.* P(m passes | bad) = ρ + (1 − ρ)ε^m ≥ ρ, and P(m passes | good) = 1. Bayes' rule gives the bound. ∎

At b = 1/2 the cap is 1/(1 + ρ): 4/5 at ρ = 1/4 and 2/3 at ρ = 1/2. An acceptance threshold above the cap cannot be reached by same-family evidence at any budget. Only an independent audit can clear it.

The shock names the blindspot parameter γ. I identify γ with ρ by assumption. The receipts sweep ρ only.

### 3.9 Freeze certificate

**Proposition 7.** If the pass map is L-Lipschitz with L < 1 on a closed region containing the iterates, then ‖h* − h_t‖ ≤ ‖h_(t+1) − h_t‖ / (1 − L).

*Proof.* Banach fixed-point estimate. ∎

Depth-indexed lanes have an isometric signal block by design, so L = 1 there and no freeze certificate exists. Halting is therefore restricted to lanes certified contractive.

## 4. Counterexamples, Obstructions & Sharp Thresholds

| # | Obstruction | Witness | Label |
|---|---|---|---|
| O1 | Cold coprime {2,3} is identified but not trainable at wide angles | det 0.141 (1.90 rad), 0.128 (2π/3); accuracy 0.0091 | [G] |
| O2 | Same-label depth mixture admits pure echo | Proposition E | [D] |
| O3 | Free per-depth readouts admit any separable alias | Proposition 4 | [D] |
| O4 | Anchor share q = 0.10 has an anti-phase slice alias | p(−1/10) = −0.4127 | [D] |
| O5 | Same-family grader evidence saturates | Λ_m ≤ 1/ρ | [D] |
| O6 | Unkeyed linear state cannot be repaired below rank k + 1 | required rank column, k = 1, 2, 3, 4, 6 | [G] |
| O7 | Value metrics cannot see nuisance instability at K ≤ 6 in linear controls | value MSE 0.0 in all four arms with radii 0.499 to 1.057 | [G] |
| O8 | A provenance key is worthless at low shared failure | regret 0 at ρ ≤ 1/4, 97/20480 at ρ = 1/2 | [O] |

**Sharp thresholds and their status.**

- **q\* ≈ 0.2075 (anchor share):** derived, untested.
- **ρ† ∈ (1/4, 1/2] (provenance kink):** bracketed by exact oracle, not located.
- **Rank k + 1 (unkeyed repair):** measured at five values of k.
- **Sign test, 7 roots:** two-sided exact sign test at level 1/50. 2·2⁻⁷ = 1/64 ≤ 1/50, while 2·2⁻⁶ = 1/32 > 1/50. The two-sided reading is my inference from the audit's number.

**A note on O7.** It cuts both ways. It shows value metrics are blind to the nuisance radius in this toy. It also means no receipt shows that nuisance instability harms anything. Gate 3's "high-variance nuisance capture" is unobserved as a value-level failure.

## 5. Authoritative External CPU Gym Analysis

### 5.1 Homotopy warm-start probe [G], `9139c509…`

| Angle | Arm | Mean det | Accuracy at depths 3, 4, 5, 6, 7 |
|---|---|---|---|
| 1.90 rad | cold {2,3} | 0.141 | 0.0091 each |
| 1.90 rad | T=1 then {2,3} | 1.0 | 1.0 each |
| 2π/3 | cold {2,3} | 0.128 | 0.0091 each |
| 2π/3 | T=1 then {2,3} | 1.0 | 1.0 each |

**Against Round-1 predictions.**

- Homotopy accuracy ≥ 0.99 and det ≈ 1.0: held.
- Cold det < 0.3 and accuracy < 0.05: held.

**Audit notes.**

- Depth 3 is a trained depth in both arms. The receipt files it under "ood". True extrapolation evidence is depths 4–7.
- The receipt reports means, not seeds. A mean accuracy of 1.0 forces every seed to 1.0 up to rounding, so S-H1's per-seed falsifier is not triggered. The seed count is not stated.
- The receipt does not state depth shares in the second stage. It says nothing about q.
- The cold accuracy is the same at every depth. That pattern fits a collapsed or chance-level predictor. I do not know the class count and do not interpret further.

### 5.2 Causal retention probe [G], `78e736dc…`

Paired seeds: 11, 23, 37, 53, 71, 97.

| Arm | K4 value MSE | K6 value MSE | Nuisance radius | Signal isometry error |
|---|---|---|---|---|
| Terminal only | 0.0 | 0.0 | 1.055822 | 0.0 |
| Predictive full-state | 0.0 | 0.0 | 0.899996 | 0.0 |
| Value-aware subspace | 0.0 | 0.0 | 1.056706 | 0.0 |
| Causal contractive | 0.0 | 0.0 | 0.499104 | 0.0 |

**Against predictions.** Nuisance radius < 0.6 and isometry error < 10⁻³ both held. S-H4's falsifier is not triggered.

**Audit note.** These radii match the World-B Round-2 record that my Round-1 draft already quoted (1.0558, 0.9000, 1.0567, 0.4991). My prediction was written with those numbers in view. This is a replication of a known result, not a passed prospective test.

### 5.3 Joint revocation and correlated-verifier DP [O], `7f0571fc…`

q_good = 1/2, budget 2.

| ρ | Keyed value | Posterior-only value | Regret | Audit gain |
|---|---|---|---|---|
| 0 | 3311/12800 | 3311/12800 | 0 | 0 |
| 2/17 | 601/2560 | 601/2560 | 0 | 0 |
| 1/4 | 10643/51200 | 10643/51200 | 0 | 0 |
| 1/2 | 16569/102400 | 4021/25600 | 97/20480 | 97/20480 |

**Checks I redid.**

- The posterior-only values equal (3311 − 2601ρ)/12800 at all four points. At ρ = 1/4: (3311 − 650.25)/12800 = 10643/51200.
- At ρ = 1/2: 16569/102400 − 16084/102400 = 485/102400 = 97/20480.

**Audit notes.**

- The line was fitted to these same four points in Round 1. Four points on a two-parameter line give two degrees of freedom of support, and none of it is prospective.
- The first action is `query_verifier` in every row and both key states. The keyed advantage at ρ = 1/2 comes from the second decision.
- Audit gain equals provenance regret in every row. This sweep cannot separate "having the key" from "having the audit".
- The sweep varies ρ only. Nothing here is a γ sweep.

### 5.4 Slot purge repair [G], `7c49318e…`

| k live revocable roots | Required rank | Keyed purge MSE | Unkeyed OLS MSE | Labelled Bayes MMSE |
|---|---|---|---|---|
| 1 | 2 | 0.0 | 0.395114 | 1/2 |
| 2 | 3 | 0.0 | 0.469781 | 2/3 |
| 3 | 4 | 0.0 | 0.559891 | 3/4 |
| 4 | 5 | 0.0 | 0.607478 | 4/5 |
| 6 | 7 | 0.0 | 0.634344 | 6/7 |

**Against predictions.** Keyed error is 0, which held. My "count-only regret 3/64 at k = 3" was not measured. The probe reports MSE.

**Discrepancy inside the receipt.** The OLS MSE is below the labelled Bayes MMSE in every row. A linear estimator cannot beat the Bayes MMSE for the same loss, target and information. The two columns must therefore differ in one of those. The value k/(k+1) = 1 − 1/(k+1) is what a no-information estimate of a one-hot over k + 1 equiprobable cases would give. That is my reading, not the receipt's statement. I do not cite k/(k+1) as a floor on the OLS arm.

### 5.5 Parameter and memory oracle [O], `b8c24379…`

| Quantity | Aleph direct-A | Successor |
|---|---|---|
| Unique parameters | 999,352,320 (exact match to recipe) | 1,000,691,726 (claimed) |
| Delta | — | 1,339,406 |
| Under 1.05B | — | true |
| BF16 weights | 1.8614 GiB | 1.8639 GiB |
| Device static weights + gradients | 3.7229 GiB | 3.7279 GiB |
| Host FP32 master + AdamW | 11.1686 GiB | 11.1836 GiB |
| Fits TPU v5e-1 with host offload | true | true |

**Against predictions.** Trunk integer, total, 1.864 GiB and 11.18 GiB all held.

**Audit notes.**

- The oracle confirms the block totals 60,821,504 and 65,540,096. It does not confirm my inferred three-matrix feed-forward structure, only the totals that structure produces.
- The oracle checks the claimed total and the delta. It does not independently sum my module list. I rechecked that sum by hand (§7.1).
- Round 1 omitted the device gradient buffer. The static footprint is 3.7279 GiB, leaving 12.2721 GiB.
- The fit verdict is static. Activations are unaudited.

### 5.6 Constitutional and falsifier audit [E], `7a9d223e…`

Scope per receipt: "Exact rational EvalMath planning bounds; NOT empirical confirmation." All three modules report zero violations.

| Module | Key outputs |
|---|---|
| Feedback-channel leakage | score-only query bounds 11 (lower) and 55 (group-testing upper); observed accuracy 4/5; independent-judge accuracy 37/50; shared-error excess 3/50; noise ceiling 9/10; ε₀ = 1/16; cycle-space β₁ = 0; separate equals joint |
| Self-designed evaluation | optimal coverage 3/4; sharp threshold 8/9; optimal randomized power 31/40; necessary queries 4; fidelity lower bound 1 |
| Power planning | READY_FOR_CONFIRMATION; mean pilot effect 149/1000; variation floor 1/20; upper sham quantile 1/50; order-statistic rank 60; minimum sign-test roots 7; about 7 worlds for 80% power |

**Reading.**

- Shared-error excess 4/5 − 37/50 = 3/50. In the audit's instance, a correlated judge overstates accuracy by six points. This is the planning-level analogue of Proposition 6.
- Self-designed evaluation reaches power 31/40 = 0.775 in the audit's model, below 0.8. As I read it, self-evaluation alone does not meet the power target.
- Rank 60 is consistent with 59 shams plus the candidate, giving an exact p of 1/60 ≤ 1/50. By my arithmetic 49 shams would already satisfy 1/50, so the 60 is presumably an inherited convention. I keep 59 shams.
- The pilot effect 149/1000 is a planning input of unstated origin. It is not a measured Successor effect.

**Against predictions.** I predicted 0 violations, which matches. I also predicted "7/7 requirements, 7/7 falsifiers, 1–3 flags". The audit does not score my document on those terms, so that part is untested.

## 6. Dynamic Crisis Shock Diagnosis & Belief Revision

### 6.1 Prediction scorecard

| Round-1 prediction | Outcome | Honest status |
|---|---|---|
| Homotopy accuracy ≥ 0.99, det ≈ 1 | 1.0, 1.0 | Held (toy) |
| Cold {2,3} det < 0.3, accuracy < 0.05 | 0.141 / 0.128, 0.0091 | Held (toy) |
| Exact stepwise ≥ 5/6 seeds | Arm absent | Untested |
| Same-label ID accuracy < 0.5 | Arm absent | Untested |
| Contractive nuisance radius < 0.6 | 0.499104 | Held; replication of seen data |
| Count-only regret 3/64 | MSE reported instead | Untested (metric mismatch) |
| Keyed error 0 | 0.0 | Held |
| Trunk and total integers | Exact | Held |
| 16 GiB fit | True, static | Held in part |

I gave 0.45 for all suite predictions holding jointly. That cannot be scored: three of the listed items were not run.

### 6.2 Hypothesis revision

| ID | Before | After | Reason |
|---|---|---|---|
| S-H1 (toy) | supported in isolation | ≈0.9 | Receipt agrees at both wide angles |
| S-H1 (transformer transfer) | conjecture | ≈0.3 | No evidence either way |
| S-H2 | derived | ≈0.75 | Untested; proof is short |
| S-H3 | derived | ≈0.55 | Untested; slice analyses have failed before |
| S-H4 (linear) | derived | ≈0.95 | Replicated |
| S-H4 (matters at scale) | conjecture | ≈0.3 | No value-level harm ever shown |
| S-H5 | fitted | ≈0.85 for zero regret at ρ ≤ 1/4 in this instance | Exact rows; post hoc line |
| S-H6 (null) | open | ≈0.5 | Untested |
| S-H7 | prospective | ≈0.7 | Untested; awaits step 1909 |

### 6.3 Gate-by-gate diagnosis

**Gate 1.** The integer is exact. The envelope margin is 1,050,000,000 − 1,000,691,726 = 49,308,274. Static memory fits. Residual risk: activations for K = 3.

**Gate 2.** Trap escape holds in the toy. Gauge handling rests on Propositions 2 and 3. The block budget needed a repair:

- Round 1 wrote the half-stroke audit word as A C^K. Read literally that is 19, 29 or 39 blocks, mean 29.
- At 5% of depth-indexed sequences this raises the expectation above 24.
- The repaired word is A C^(K−1): 1 + 10(K−1) + 5 + 3 = 9, 19, 29 blocks, mean 19 under symmetric shares.

Forward-graph expectation by phase:

| Phase | Shares on depth-indexed lanes | Expected blocks |
|---|---|---|
| 0 | (1, 0, 0) | 14 |
| 1 | (1 − 3t/4, t/2, t/4), t ∈ [0,1] | 14 + 10t ≤ 24 |
| 2 | (1/4, 1/2, 1/4) | 24 |
| Natural lanes | K = 2 | 24 |

If pass-boundary recomputation is needed and counted, a K = 3 sequence costs 34 + 20 = 54 block-forwards. Shares (3/8, 1/2, 1/8) then give 14·3/8 + 24·1/2 + 54·1/8 = 5.25 + 12 + 6.75 = 24 exactly. §3.6 shows that share vector also passes the slice test.

**Gate 3.** Alias blindness is excluded by using one shared pinned readout for all evidence (Proposition 4 shows why free readouts fail). Nuisance capture is addressed by the contractive hinge with a stop-gradient codec. The evidence for the second half is the nuisance radius alone. No receipt shows a value-level nuisance failure, so the protection is justified as cheap insurance.

**Gate 4.** One ledger serves both problems. Each slot stores a claim, its root key and its grader family. The family field enforces the 1/ρ cap. The root key enables exact purge. Evidence: exact DP at four ρ values and exact purge at five k values. Gaps: γ is not swept; k = 5 and k ≥ 7 are not measured.

### 6.4 Design changes from S-1 to S-1.1

| Change | Parameter cost |
|---|---|
| Half-stroke audit word fixed as A C^(K−1) | 0 |
| Plain backprop default; recomputation as fallback with (3/8, 1/2, 1/8) shares | 0 |
| Codec orthogonality penalty | 0 |
| Tethered diagnostic heads declared non-evidential | 0 (not persisted) |
| Audit spend rule keyed to ρ̂ > 1/4 | 0 |

`unique_params` stays at 1,000,691,726, so oracle `b8c24379…` still applies.

## 7. Concrete Design Deliverable: DataGoblin Successor S-1.1

### 7.1 Exact parameter ledger

| Tensor group | Formula | Count |
|---|---|---|
| Tied embedding/head | 49152 × 2048 | 100,663,296 |
| Attention per block | 2·2048² + 2·2048·512 | 10,485,760 |
| Shell/answer feed-forward | 3·2048·8192 | 50,331,648 |
| Core feed-forward | 3·2048·8960 | 55,050,240 |
| RMSNorm gains per block | 2·2048 | 4,096 |
| Shell/answer block | | 60,821,504 |
| Core block | | 65,540,096 |
| 4 shell/answer blocks | | 243,286,016 |
| 10 core blocks | | 655,400,960 |
| Final RMSNorm | | 2,048 |
| **Trunk (= Aleph)** | | **999,352,320** |
| Reread adapter | 131,072 + 131,072 + 2,048 | 264,192 |
| Retention codec | 524,288 + 524,288 | 1,048,576 |
| Halt probe | 2·2048 + 2 | 4,098 |
| ProvLedger controller | 880 + 208 + 20,672 + 780 | 22,540 |
| **Added** | | **1,339,406** |
| **unique_params** | | **1,000,691,726** |

- **Inference path:** 1,000,691,726 − 1,048,576 = 999,643,150.
- **Controller detail:** slot MLP 10→32→16 (352 + 528); global embed 12→16 (208); core 96→128→64 (12,416 + 8,256); heads 64→{6,1,1,3,1} (390 + 65 + 65 + 195 + 65).
- **Structure caveat:** the three-matrix feed-forward and two gains per block are inferred from the arithmetic match. The oracle confirms the block totals only.

### 7.2 Memory

| Item | Bytes | GiB |
|---|---|---|
| Device BF16 weights | 2,001,383,452 | 1.8639 |
| Device weights + gradients | 4,002,766,904 | 3.7279 |
| Host FP32 master + two moments | 12,008,300,712 | 11.1836 |
| Device headroom | — | 12.2721 |

A pass-boundary residual for a 2048-token sequence is 2048·2048·2 = 8,388,608 bytes (8 MiB). Whether K = 3 fits under plain backprop is [C]. Test T8 resolves it by read-only profiling.

### 7.3 Recurrence

- **Order:** [0, (1..10)^K, 11, 12, 13] with K ∈ {1, 2, 3}.
- **Core word:** C = B∘A, tied across passes, with no pass-index embedding. A clock would act as a free readout (Proposition 4).
- **Anti-aliasing:** depth-1 anchor plus coprime {2,3} (Proposition 1, receipt `9139c509…`).
- **Gauge:** shared R and S make the similarity gauge inert (Proposition 2). The half-stroke word A C^(K−1) on 5% of two-stroke sequences narrows the factor gauge (Proposition 3).
- **Reread:** h ← h + U V norm(e) at each pass start, where e is the block-0 output. U starts at zero, so the initial function equals Aleph.
- **Provenance in state:** the reread channel is the only input-derived path into later passes. Carry-versus-echo certification intervenes on it (§7.6).

### 7.4 Objectives with explicit gradients

Total loss:

L = L_term + λ_s L_step + λ_c L_ccr + L_vor + L_halt.

The last two are detached from the trunk.

**L_term.** Final-visit cross-entropy at K = 2 on natural lanes. For logits z, softmax p and label y, ∂L/∂z = p − e_y.

**L_step.** L_step = Σ_K q_K · CE(R(C^K(S x)), y_K) with depth-indexed labels and one shared readout. In the linear control with squared loss ℓ_K = ½‖R C^K S x − y_K‖² and residual r_K,

∂ℓ_K/∂C = Σ_(j=0)^(K−1) (C^j)ᵀ Rᵀ r_K (C^(K−1−j) S x)ᵀ.

This follows from d(C^K) = Σ_j C^j dC C^(K−1−j). Weight tying sums the per-pass gradients. That sum is the mechanism by which the depth-1 term dominates near initialization.

**L_ccr.** For a nuisance probe n and pass Jacobian J, let g = ‖QJQn‖² / ‖Qn‖². Then L_ccr = max(0, g − 0.81), where 0.81 = 0.9². With Q an orthogonal projector held under stop-gradient,

∂L_ccr/∂J = 1[g > 0.81] · 2 (QJQn)(Qn)ᵀ / ‖Qn‖².

By Proposition 5 this has no component on the signal block. It is applied to 1% of sequences via a Jacobian-vector product.

**L_vor.** This trains E and D only. Its value term reconstructs the readout-relevant state: ‖R(DEh) − R h‖² with h detached. Its constraint term is ‖ED − I‖_F² + ‖E − Dᵀ‖_F². The constraint gradients are 2(ED − I)Dᵀ + 2(E − Dᵀ) with respect to E, and 2Eᵀ(ED − I) − 2(E − Dᵀ)ᵀ with respect to D. At the constraint, DE is an orthogonal projector and Proposition 5 applies exactly.

**L_halt.** Binary cross-entropy on two probe logits (fix probability, corruption hazard) with detached input h. For logit u = wᵀh + b and target t, ∂L/∂w = (σ(u) − t)h.

**Tethered diagnostic heads.** R_K = R + Δ_K with penalty λ‖Δ_K‖², gradient 2λΔ_K. They are transient diagnostics. A large ‖Δ_K‖ flags readout drift across depth. They never count as evidence and are not in the ledger.

**Shuffle-gap gate.** Define G = L(carried state shuffled across the batch at a pass boundary) − L(intact). The gate passes when G exceeds the maximum over 59 dose-matched shams. This is my operational restatement of the World-B gate, since I cannot see its pinned text [S].

**Excluded.** Same-label depth mixtures (Proposition E), free readouts as evidence (Proposition 4), pass clocks, and gradient-norm matching as a content control.

### 7.5 Curriculum

| Phase | Positions | Depth-indexed shares | Notes |
|---|---|---|---|
| 0 | 0–200M | (1, 0, 0) | During learning-rate warmup |
| 1 | 200M–500M | linear to (1/4, 1/2, 1/4) | Anchored homotopy |
| 2 | 500M–10B | hold (1/4, 1/2, 1/4) | Hinge and half-stroke audit on |

- **Share floor:** q is never set below 0.21 unless test T2 passes.
- **Lanes:** recipe targets are unchanged. Depth-indexed tasks live in the procedural lane.
- **Hygiene from Stage-100M:** no optimizer step on a partial group; a frozen per-lane held-out panel at every checkpoint; AdamW moments carried across stage boundaries.

### 7.6 Causal supervision and carry-versus-echo certification

Interventions at pass boundaries, all read-only with respect to weights:

1. **Carry-swap.** Replace the carried state with that of another input. A carry-dependent computation must change its answer toward the donor.
2. **Echo-swap.** Replace the reread signal e with the donor's. A pure-echo core follows the donor completely.
3. **Codec-subspace ablation.** Remove the DE-subspace component. Compare against 59 random-subspace shams matched in dimension and norm.
4. **Counter-echo rescue.** After an echo-swap, restore only the carry. Recovery certifies carry sufficiency.

Decision rule: effect larger than every one of the 59 shams (rank 60) and at least the 1/20 variation floor, replicated with a consistent sign across at least 7 independent roots. Linear probes are not evidence.

### 7.7 Stopping and memory policy

**Pass halting.** K is fixed by default. On a lane certified contractive (Proposition 7), continue iff

π_fix(h)·G − η(h)·Λ_loss > c_pass,

where π_fix and η come from the halt probe. Depth-indexed lanes never halt early.

**Verification.** A finite-horizon Bellman recursion over (posterior b, budget n, ledger):

V_n(b) = max{ accept: b − (1 − b)λ; reject: 0; query: −c + E[V_(n−1)(b′)] }.

Updates from a grader family already in the ledger are capped so that total family evidence never exceeds 1/ρ̂ (Proposition 6).

**Ledger.** Eight keyed slots, each holding (claim, root key, grader family). Revoking a root purges its slots. By the rank rule k + 1 ≤ 8, the ledger covers k ≤ 7. This is measured only at k ∈ {1, 2, 3, 4, 6}.

**Audit spend.** Keys are always kept: the keyed value is at least the unkeyed value in every oracle row. An independent audit is purchased only when ρ̂ > 1/4, pending location of the kink.

## 8. Candidate Formal Theorems & Lean 4.35 Formalization Targets

No Lean code is given here. None of these has a kernel receipt. Each row is a target for the parallel pass.

| Target | Plain statement | Kind | Expected difficulty |
|---|---|---|---|
| L1 | 49152·2048 + 4·60821504 + 10·65540096 + 2048 = 999352320 | Integer identity | Trivial (decision procedure) |
| L2 | 264192 + 1048576 + 4098 + 22540 = 1339406, and 999352320 + 1339406 = 1000691726 ≤ 1050000000 | Integer identity | Trivial |
| L3 | Block sub-identities: 10485760 + 50331648 + 4096 = 60821504; 10485760 + 55050240 + 4096 = 65540096 | Integer identity | Trivial |
| L4 | 14q + 24(1 − 2q) + 34q = 24 for all rational q; 14·3/8 + 24·1/2 + 54·1/8 = 24 | Rational identity | Trivial |
| L5 | Bézout: in a monoid, invertible C with C′² = C² and C′³ = C³ implies C′ = C | Algebra | Easy |
| L6 | Proposition 2 for invertible square matrices | Linear algebra | Moderate |
| L7 | Proposition E by induction on K | Function iteration | Easy |
| L8 | 3x⁴ + 3x³ + 7x² + 4x + 1 = 3x²(x + ½)² + (5x/2 + 4/5)² + 9/25, hence positive | Polynomial identity | Easy |
| L9 | Proposition 6: 1/(ρ + (1 − ρ)ε^m) ≤ 1/ρ for ρ ∈ (0,1], ε ∈ [0,1] | Real inequality | Easy |
| L10 | The four DP values lie on (3311 − 2601ρ)/12800, and 16569/102400 − 4021/25600 = 97/20480 | Rational identity | Trivial |
| L11 | Proposition 5 for orthogonal projectors | Matrix calculus | Moderate to hard |
| L12 | Proposition 7 | Analysis | Likely available from library fixed-point results |

L1–L4 discharge the "verifiable in Lean 4.35" requirement for parameter accounting once a receipt with `verified_lean_kernel: true` exists. Until then they are hand-checked and oracle-checked only.

## 9. Error & Repair Taxonomy & Limitations

### 9.1 Errors found this round

| Class | What went wrong | Repair |
|---|---|---|
| Metric mismatch | 3/64 regret predicted; MSE measured | Claim marked untested; regret metric preregistered in T6b |
| Block-budget overrun | Audit word A C^K adds 5 blocks | Word fixed as A C^(K−1) |
| Memory omission | Gradient buffer left out; recomputation asserted as required | 3.7279 GiB adopted; recomputation demoted to fallback |
| Retrodiction as prediction | S-H4 and S-H5 "predicted" numbers already seen | Downgraded to replication; new prospective tests added |
| Projector assumption | 2QMQ proof needs orthogonal Q; codec was untied | Zero-parameter orthogonality penalty |
| Label drift in receipt | Depth 3 filed as OOD though trained | Evidence restricted to depths 4–7 |
| Column incomparability | OLS MSE below labelled Bayes MMSE | k/(k+1) not used as a bound on OLS |

### 9.2 Limitations

- **Scale.** Every mechanistic receipt is a linear toy or a finite oracle. None involves attention, normalization or a 1B-parameter model.
- **Composition.** The Round-1 suite ran four probes side by side. It did not run them composed in one model. Interaction between reread, hinge and depth curriculum is unmeasured.
- **Untested derivations.** S-H2, S-H3 and the (3/8, 1/2, 1/8) variant rest on hand algebra alone.
- **Unknown configuration.** Microbatching, any existing checkpointing in Aleph, and the telemetry lane mix are not reported.
- **γ versus ρ.** Their identification is an assumption.
- **Inherited statements.** World A/B/C and GW-I results are cited without sight of the originals.
- **Possible neutrality.** The null rival S-H6 is about as likely as not. The added 1,339,406 parameters could be inert at scale.

## 10. Independent Experimental Protocol, Preregistered Falsifiers & Reproducibility

### 10.1 Protocol rules

- All tests are advisory. None edits live Aleph training. T4, T7 and T8 are read-only.
- Sham floor: 59 admitted dose-matched shams; the candidate must rank 60 of 60.
- Replication: two-sided exact sign test over at least 7 independent roots.
- Minimum effect of interest: 1/20.
- Score-only feedback: the audit's instance has a leakage lower bound of 11 queries. Each real panel needs its own bound computed before use; until then, score-only queries per panel are kept below that figure as a conservative placeholder.
- Graders: any second grader from the same family is capped at 1/ρ̂ total evidence. Acceptance above the cap needs an independent judge.
- Sealed roots stay sealed until the confirmation run. No development decision reads them.

### 10.2 Tests and falsifiers

| Test | Design | Falsifier (preregistered) |
|---|---|---|
| T2 q-threshold | Identity-init toy at q ∈ {0.10, 0.15, 0.20, 0.21, 0.25}, θ ∈ {1.9, 2π/3}, 6 seeds | S-H3 fails if q = 0.10 succeeds in ≥ 5 of 6 seeds at both angles |
| T3 same-label control | Clock-free tied linear cell, same label at depths {1,2,3}, non-idempotent target | S-H2 fails if loss reaches zero or OOD equals the terminal-only arm |
| T4 depth probe | Read-only evaluation of a step-383 checkpoint at K ∈ {1,2,3} on procedural items | Reported descriptively; no hypothesis rests on it |
| T5 scale-transfer gate | Successor versus untied matched-FLOP control | Null S-H6 is rejected only if depth-OOD gain exceeds all 59 shams with ≤ 0.02 nats natural-lane loss |
| T6 ρ kink grid | Exact DP at ρ ∈ {5/16, 3/8, 7/16} and budgets 2, 3 | S-H5 fails if any ρ ≤ 1/4 row has positive regret or any unkeyed row leaves the line |
| T6b ledger regret | Exact decision regret of count-only versus keyed memory at k = 1..7 | 3/64 at k = 3 is refuted if the exact value differs |
| T7 step-1909 forecast | Gradient-norm ratio of the final partial group to step 1908 | S-H7 fails if the ratio exceeds 1.6 |
| T8 memory profile | Read-only peak HBM at K = 3 under plain backprop | Plain-backprop default fails if peak exceeds 16 GiB; fallback shares apply |
| T9 nonlinear retention | Retention arms with normalization and attention, K up to 12 | "Stability only" fails if an arm changes value MSE by more than 10⁻³ |
| T10 composed suite | All mechanisms in one toy model | S-H1 fails if the anchored arm drops below 0.9 at any depth 4–7 in ≥ 2 of 6 seeds |

T7 depends on an assumption: that Stage-500M adds exactly 400M new positions and so ends on a partial group of about 230,400 positions. If that assumption is wrong, the test is void, not failed.

### 10.3 Reproducibility

- Each claim in the inventory cites a receipt hash or the label [D].
- The parameter ledger can be reproduced from the fields in §7.1 by integer arithmetic.
- The DP checks in §5.3 can be reproduced by rational arithmetic from the four reported rows.
- The slice polynomials in §3.6 can be expanded by hand.
- Seeds for the retention probe are listed in §5.2. Seeds for the homotopy probe are not in the receipt and should be requested.

### 10.4 Promotion rule

A claim moves from [D] or [C] to "supported" only with an independent receipt. A claim moves to "Lean-verified" only with a receipt stating `verified_lean_kernel: true`. No claim in this monograph meets the second condition.

---

## Authoritative Isolated Lean 4.35 Kernel Verification Receipts

- **File:** `reports/dg_rpg_02/lean/WORLD_D_r2.lean` | **Verified:** `True` | **Evidence Label:** `verified_lean_kernel` | **Theorems (14):** `GW2D.block_ledger, GW2D.trunk_eq_aleph, GW2D.successor_ledger, GW2D.successor_vs_aleph, GW2D.expected_blocks_quarter, GW2D.expected_blocks_symmetric, GW2D.peak_memory, GW2D.coprime_depth_fix, GW2D.depth2_alias_exists, GW2D.q_floor_certificates, GW2D.echo_exclusion, GW2D.noncommuting_word_and_half_step, GW2D.v0_affine_line, GW2D.key_premium_kink`
