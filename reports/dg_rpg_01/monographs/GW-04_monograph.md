# GoblinWorld Monograph — GW-04: COMPRESSED MEMORY

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Archivist -> Alchemist`  
> **Catalog Roots:** `SRS-093, SRS-094, SRS-075, SRS-014` | **Shock Event:** `memory_loses_dependency_and_revocation` | **Trajectory SHA-256:** `b6bf8f9ddfde052f0e5a2d713b165167540a3d061cd4bb8dac2516ccc9ed0238`

# GW-04 COMPRESSED MEMORY: Continuation-Sufficient Memory under Delayed Revocation

DG-RPG-01 monograph, roles Archivist → Alchemist. Catalog roots: SRS-093, SRS-094, SRS-075, SRS-014.

## 1. Executive Summary & World State

**Question.** What must a compressed memory retain so that decisions stay optimal when a provenance source is revoked later?

**Result.** The external exact oracle (DG2-002) returned one rational counterexample. Two histories, obs(A,1) and obs(B,1), have the same posterior marginal 5/8 but different optimal actions, both before and after revocation of source A. A memory that keeps only the posterior merges them and pays a reported exact regret floor of 1/32.

This supports the quotient-floor hypothesis H1 on one instance. It does not test my Round-1 XOR regret table, the predictive-versus-value hypothesis H2, the funnel hypothesis H3, or the reader-mismatch hypothesis H4.

**Caveats that bound every claim below.**
- Round 2 returned a gym payload identical to Round 1, with the same receipt hashes. It is not independent evidence and establishes no general bit bound.
- The top-level `exact_oracle_regret` field reads "0" in Round 1 and "1/32" in Round 2, with no documented semantics.
- The Lean receipt covers Round 1 only: two theorems, no axioms, statements not visible to me.

**World state after Round 2.** Compute units 4, verifier calls 4, wall minutes 19. No shock is active. The Round-1 shock `memory_loses_dependency_and_revocation` is diagnosed in Section 5.

## 2. Pinned Empirical & Mathematical Background

**Evidence classes used in this monograph.**

| Class | Content | Source |
|---|---|---|
| Exact external oracle | DG2-002 revocation counterexample | Observations R1 (`8c707964…`) and R2 (`0bae997b…`); oracle receipt `3f5e572f…`; adapter receipt `0942c6c4…` |
| Lean kernel | Two theorem names, empty axiom lists | `reports/dg_rpg_01/lean/GW-04_r1.lean` |
| Historical context | AF-01, RRC-11/12, TRM supervision study | Carried from my Round-1 notes; not re-verified here |
| Hand derivation | Theorems A–C, Corollary D, XOR table | This document; not machine-verified |

**Historical context, as stated in Round 1.** AF-01 task-only codecs held 100% task accuracy with 33.3% audit match. Three seeds cannot support neural claims under the 59-world rule. These figures motivated the choice of exact actions and are not evidence for the claims below.

**Setup.** Histories h carry observations tagged with provenance roots. Continuations c include future observations, revocation tokens rev(ρ) and filler steps. Q*(h,c,a) is the optimal value of action a. Revocation satisfies Q*(h·rev(ρ)·c, a) = Q*(purge_ρ(h)·c, a). Memory z = φ(h) is formed before c is seen.

## 3. Competing Hypotheses & Mathematical Derivations

**Hypotheses.**
- **H1, quotient floor.** Zero regret requires every memory fibre to have a common optimal action under every positive-probability continuation. Regret is a step function of state count.
- **H2, predictive suffices.** A rate-limited predictive state matches decision-optimal regret at equal capacity.
- **H3, funnel contraction.** Failures come from recurrent contraction during the delay, not from state count.
- **H4, reader mismatch.** The AF-01 audit gap is a misaligned readout, not lost information.

**Theorem A (value sufficiency).** Let M(h) = (Q*(h,c,a))_{c,a}. A decoder recovering Q* from φ(h) exists iff φ(h) = φ(h′) implies M(h) = M(h′).
*Proof.* Equal codes force equal decoded rows. Conversely, define the decoder by any fibre representative; rows are constant on fibres, so it is well defined. ∎
The minimal value-sufficient memory has |H/~| states.

**Theorem B (revocation congruence).** With ~0 the congruence without revocation and L the set of live revocable roots, h ~rev h′ iff purge_R(h) ~0 purge_R(h′) for every R ⊆ L. The floor therefore rises with the number of live roots. Delay enters only through L.

**Theorem C (regret identity).**
Reg(φ) = E[max_a Q*(h,c,a)] − E_{z,c}[max_a E[Q*(h,c,a) | z,c]] ≥ 0.
This is a Jensen gap of max over fibres. It is zero iff each positive-probability (z,c) fibre has a common maximiser. The condition is weaker than Theorem A, so there is an action floor below the value floor.

**Corollary D (linear rank).** With additive evidence T = S_0 + Σ S_j and single-root revocations, the continuation functionals T and T − S_ρ span rank k+1. An exact linear memory needs rank ≥ k+1. Status: hand-derived only.

**Constructed XOR control, re-derived here.** Bits b1, b2 are iid fair. The continuation is keep with probability 1−2q, rev1 with probability q, rev2 with probability q. Targets are b1⊕b2, b2 and b1 respectively.

| States | Best partition | Regret |
|---|---|---|
| 1 | trivial | 1/2 |
| 2 | XOR split, or singleton versus triple | min(q, 1/4) |
| 3 | merge {00,11}, or merge a same-b1 or same-b2 pair | min(q/2, (1−q)/4) |
| 4 | identity | 0 |

Checks:
- The XOR split errs half the time under either revocation, giving 2q·½ = q.
- A singleton-versus-triple split has accuracy 2/3 on the triple under every continuation, giving ¾·⅓ = 1/4.
- Merging {00,11} errs only under revocation, giving ½·2q·½ = q/2.
- Merging {00,01} errs under keep and rev1, giving ½·(1−q)·½ = (1−q)/4.

The crossover in the three-state row is at q = 1/3. The Round-1 table is a hand calculation that agrees with this recheck. It has not been verified by the oracle or by Lean. The Round-1 derivation text was truncated mid-sentence in the record supplied to me, so the original construction paragraph is incomplete.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

**Round 1 (Archivist).**
- Action proposed and executed: `verify_exact_revocation_quotient_floor`. No fallback was applied.
- Proxy: exact enumeration is cheap, yields exact-finite evidence and anchors later comparisons, whereas three seeds cannot power neural claims.
- Evidence label: `exact_analytical_finite_oracle`. Top-level `exact_oracle_regret`: "0".
- Resources: compute 8 → 6, verifier calls 8 → 6, wall minutes 35 → 27.

Oracle payload (DG2-002, schema `dg.cotp03.revocation_quotient_oracle.v1`):

| Quantity | h | h′ |
|---|---|---|
| Marginal | 5/8 | 5/8 |
| Value of act | 1/16 | 1/16 |
| Value of abstain | 0 | 0 |
| Value of wait | 1/8 | 0 |
| Optimal action | wait | act |
| Post-revocation optimal action | abstain | act |

Posterior-only minimum expected regret: **1/32**. The payload is marked `advisory_only: true`.

**Round 2 (Alchemist).**
- Action proposed and executed: `audit_memory_provenance_bit_bound`. No fallback and no shock.
- Proxy: the shock showed that the posterior drops a provenance dependency, so the next step was to audit how much provenance must be kept before spending compute elsewhere.
- Top-level `exact_oracle_regret`: "1/32".
- Resources: compute 6 → 4, verifier calls 6 → 4, wall minutes 27 → 19.
- The gym payload is identical to Round 1 in every field, including both receipt hashes.

**Hand check of 1/32.** If h and h′ are equally likely within the merged fibre:

| Single action for the fibre | Regret on h | Regret on h′ | Expected regret |
|---|---|---|---|
| act | 1/16 | 0 | 1/32 |
| wait | 0 | 1/16 | 1/32 |
| abstain | 1/8 | 1/16 | 3/32 |

The minimum is 1/32, matching the oracle. The equal weighting is my assumption. The observation does not state the prior, and it gives no post-revocation values, so I cannot recompute post-revocation regret.

## 5. Dynamic Shock Diagnosis & Belief Revision

**Shock.** `memory_loses_dependency_and_revocation`: a posterior-only summary merged obs(A,1) and obs(B,1) and dropped the dependency on source A just before rev(A).

**Diagnosis under Theorems A–C.**
- The two histories have different continuation rows: wait is worth 1/8 against 0, and the post-revocation optima differ. Merging them violates value sufficiency (Theorem A).
- Their maximiser sets, {wait} and {act}, are disjoint. The merged fibre has no common maximiser, so regret is strictly positive (Theorem C). The oracle gives its exact size.
- The posterior marginal is identical for both, so no function of the posterior alone can repair this. The missing information is which source the evidence depends on, and that is exactly what revocation acts on (Theorem B).

**Redesign.** The memory must be keyed by provenance root as well as by belief. On this instance it must carry at least one binary distinction beyond the posterior. This follows from the oracle values and the criterion above. It was not separately output by the Round-2 audit.

**Belief revision.**

| Hypothesis | Before | After | Reason |
|---|---|---|---|
| H1 | favoured, unverified | supported on one exact instance | Disjoint maximisers give a positive exact floor |
| H2 | disfavoured by hand calculation | untested | The oracle tested a posterior-only memory, not a matched-capacity predictive one |
| H3 | weakly disfavoured | untested | No delay or capacity sweep was run |
| H4 | open | open | No probe was run |

**Reading of the scalar field.** Regret 0 in Round 1 would fit a continuation-sufficient memory and 1/32 in Round 2 would fit a posterior-only memory. This is an interpretation, not an observed fact.

## 6. Lean 4.35 Formal Verification Status

There is one receipt.

| Field | Value |
|---|---|
| File | `reports/dg_rpg_01/lean/GW-04_r1.lean` |
| Round | 1 |
| `verified_lean_kernel` | true |
| Theorems declared | `continuation_rows_separate`, `one_bit_memory_collides` |
| Axioms by theorem | none for either theorem |

Limits of the receipt:
- It does not include the theorem statements. The names suggest a row-separation fact and a one-bit collision fact, but I do not assert what they prove or that they formalise Theorems A–C or the 1/32 value.
- There is no Round-2 Lean receipt.
- Theorems A–C, Corollary D, the XOR table and the 1/32 hand check have no Lean support known to me.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**RIQ-GRU v2.** This is advisory only and has no empirical support.

- **State.** z = (s, Ledger). s is a GRU aggregate. The ledger holds one additive slot per live revocable root. On rev(ρ) a learned retract removes slot ρ from s. When a root's window closes, its slot is folded into s.
- **Loss.** L_task + λ_cf·L_cf + λ_q·L_quot + λ_comm·L_comm + β·Rate, as in Round 1. L_cf is the counterfactual-purge value loss with roots sampled uniformly, L_quot is the quotient loss, and L_comm is the purge-commutation loss.
- **New term, L_coll.** Mine pairs with equal posterior marginal and different exact continuation rows, which is the DG2-002 pattern, and apply the separation hinge to them. This targets the shock's failure mode directly.

**Matched controls.**
1. Posterior-only memory at matched parameters and rate. It should exhibit the 1/32 floor on the DG2-002 instance.
2. Predictive-only GRU with the same parameters, rate and update count.
3. Ledger-free GRU with the same total state dimension.
4. Random pair mining at equal dose, to ablate L_coll.
5. Sham revocation with shuffled root labels.
6. Natural-frequency instead of uniform-root revocation weighting.
7. Exact oracle ceiling and an untrained heuristic baseline.

**Statistical unit.** Generator world × seed. Results are pilot-only unless at least 59 independent sham worlds calibrate the null. The manifest hash is frozen before held-out scoring.

## 8. Error & Repair Taxonomy

| Error class | What happened | Repair |
|---|---|---|
| Instance mismatch | The H1 falsifier targeted my XOR control, but the oracle evaluated a different two-history instance | Label the table hand-derived; run the partition enumeration on a pinned instance |
| Low-information action and cost misestimate | I estimated about 1 compute unit per action and the observed cost was 2; Round 2 duplicated the Round-1 payload | Budget 2 units per action; require a novelty check before choosing an action |
| Ambiguous scalar and unseen formal statements | `exact_oracle_regret` changed without documentation; the Lean statements are not visible | Report both verbatim; cite Lean by name and axiom status only |

## 9. Counterexamples, Limitations & Open Questions

**Counterexample established.** Posterior sufficiency is false for decisions under revocation: equal marginals of 5/8, disjoint optimal actions, exact floor 1/32.

**Limitations.**
- There is one instance and one history pair, with no capacity curve, no delay sweep and no k > 1.
- The history weighting behind 1/32 is assumed, not observed.
- The oracle payload is itself marked advisory-only.
- The adapter is named `xor_value_aware_memory_revocation`, but its payload contains no XOR comparison. H2 is untouched.
- No neural result exists in this episode.

**Counterexample to over-reading H1.** Value sufficiency is not necessary for zero regret. Two histories with different rows but a shared maximiser may be merged at no cost. The floor that governs regret is the action floor.

**Open questions.**
1. Does the XOR table survive exact enumeration?
2. At matched capacity, does a predictive state lose to a value-aware one?
3. Above the floor, is regret flat in the delay d?
4. What do the two Lean theorems state?
5. Is the dead/tainted distinction linearly recoverable from AF-01 task codecs?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Gym: DG2-002-PLE (partition-lattice enumeration).**
1. Pin the DG2-002 history set, prior, continuation distribution and Q* table, and record the hash.
2. Enumerate every set partition of the reachable histories. For each, compute exact rational regret by the Theorem C formula.
3. Report minimum regret per state count, the action floor and |H/~rev|, for k = 1, 2, 3 roots.
4. Include the two-root XOR control with the registered prediction 1/2, min(q,1/4), min(q/2,(1−q)/4), 0, evaluated at q on both sides of 1/3.
5. Falsifiers: any exact value that differs from the table, or any zero-regret partition containing a fibre with no common maximiser.

**Cost.** About 2 compute units and 2 verifier calls, extrapolated from the two observed actions. This leaves one further action. I would spend it on `evaluate_value_aware_vs_predictive_xor`.

**Reproducibility anchors.**
- Round-1 observation: `8c707964be9cdeddf68c024c6d930facbe8d38bb45294bc8b24c26da8c3406b3`
- Round-2 observation: `0bae997bd9ea6e97a576bf8af58430dcb29b161799b170322d6760adb6231a84`
- Oracle receipt: `3f5e572f3f54986526ae65e079b6d69368beeaab8d711d472e7e4312e56b46be`
- Adapter receipt: `0942c6c4207d364fb4cba9c3ec50d857d3014d3a39834fdbea624c30f5e598ce`
- Lean file: `reports/dg_rpg_01/lean/GW-04_r1.lean`
- Memory records: GW-04-M1 and GW-04-M2

**Additional Lean request.** Formalise the three-row regret table of Section 4 and the common-maximiser criterion on the two-history instance, and return the theorem statements with the receipt.
