# GoblinWorld Monograph — GW-09: MATHEMATICAL APPRENTICE

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Scout -> Rat`  
> **Catalog Roots:** `SRS-007, SRS-010, SRS-040, SRS-069, SRS-095, SRS-096` | **Shock Event:** `proof_fails_lean_verification` | **Trajectory SHA-256:** `f487353dbf4902cfb30db0a761aabbc39ec571314ac13d55cabe597cc7d45472`

# GW-09 MATHEMATICAL APPRENTICE: Coverage Ceilings, a Failed Lemma, and Its Repair

DG-RPG-01 monograph, roles Scout → Rat. Catalog roots: SRS-007, SRS-010, SRS-040, SRS-069, SRS-095, SRS-096.

## 1. Executive Summary & World State

Two authoritative external CPU rounds ran, and three Lean 4.35 kernel receipts exist (one verified in Round 1, one failed in Round 2, one verified repair labelled round 3).

- **Round 1** (`run_lean4_kernel_check_candidate_theorem`): the kernel verified four `GoblinWorld` declarations. The coverage-ceiling and no-recovery-outside-pool theorems depend on no axioms.
- **Shock**: `proof_fails_lean_verification`. A candidate lemma lacks a non-negativity/boundary hypothesis.
- **Round 2** (`evaluate_frc_proof_search_query_floor`): the kernel rejected `missing_hyp_sub_add` (it depended on `sorryAx`). The FRC floor block was identical to Round 1's.
- **Repair receipt (labelled round 3)**: six declarations verified, including a refutation of the unguarded lemma and a guarded family. The only axioms are `propext` and `Quot.sound`.

What is established:

- The abstract ceiling "solved ≤ coverage" is kernel-verified.
- The unguarded lemma is false, and a repaired family is kernel-verified.
- The FRC floor values are exact under their stated model.

What is not established: none of H1–H5 was tested empirically. All pilot numbers (28/60, 28/28, 4/60, LBF-19 counts) remain historical. No experiment or kernel run was performed by me for this monograph.

**Resources**: 8/10/40 (compute units / verifier calls / wall minutes) → 6/8/32 → 4/6/24. Each action cost 2/2/8. The repair receipt has no accompanying observation record, so its cost is unknown to me. Exact oracle regret is `null` in both rounds.

## 2. Pinned Empirical & Mathematical Background

Only three pinned excerpts were visible in Round 1: the LBF-18/19 referee audit, the RLT routing doc, and the module lab doc. Nothing from BSAR09, LSV13, ARG01 or MathCan Lean was visible. Any statement about them would be conjecture and is omitted.

Historical numbers, carried forward and not replicated:

- Fitted rankers recovered 28 of 60 native stalls on the first fallback attempt.
- The ranker found all 28 goals whose pool contained a verified proof.
- Lexical order recovered 4/60 within six attempts.
- LBF-19: 28/72 episodes close, 13/24 roots close on some seed, 7/24 on all three seeds, at B = 512.
- Verifier costs: 107,039 eager calls at 25.18 ms, against 0.5515 s mean search plus 7.4577 s per 24-proof batch. These are cross-machine figures, and the source warns against direct comparison.

## 3. Competing Hypotheses & Mathematical Derivations

**Factorization.** Let C = Pr[V(g) ≠ ∅] and R_k = Pr[first verified rank ≤ k | V(g) ≠ ∅]. Then S_k = C·R_k ≤ C.

- C = 28/60 = 0.467, Wilson 95% interval [0.346, 0.591]. This assumes both documents describe the same pilot.
- R_1 = 28/28, exact one-sided 95% lower bound 0.05^(1/28) ≈ 0.899.
- Lexical R_6 = 4/28 = 0.143.

**Non-identifiability.** With S = 28/60 fixed, the fibre {(c/60, 28/c) : c = 28..60} has 33 states. At one extreme, (28/60, 1), extra visits gain nothing. At the other, (1, 28/60), extra visits could gain up to 32 goals. The aggregate solve rate cannot locate the bottleneck; a separately measured full-pool ceiling is needed.

**Root heterogeneity.** Solving x1 + x2 = 6 and x1 + 2·x2 = 7 gives the closure histogram (11, 5, 1, 7) over 0–3 seeds. A seed-independent binomial with p = 28/72 predicts (5.48, 10.46, 6.65, 1.41). The Pearson statistic is about 35.4, indicative only because expected cells are small.

**Verifier placement.** Under a restart-on-failure model, eager checking wins only if the per-step mismatch rate exceeds q* = 1 − (0.862/2695.8)^(1/18) ≈ 0.36. Bisection finds the first bad step in at most ⌈log2 18⌉ = 5 kernel calls. All inputs are cross-machine, so this is a candidate model only.

| ID | Statement (short) | Status after two rounds |
|---|---|---|
| H1 | Failures are pool misses; only pool expansion helps | Structural half kernel-verified (S ≤ C); empirical half untested |
| H2 | Ranking degrades on holdout (R_6 < 0.8) | Untested |
| H3 | Deferred certificates dominate unless q > 0.36 | Untested |
| H4 | LBF-19 closure is root-determined | Supported only by historical arithmetic; no fresh seeds run |
| H5 | Composed forms cover ≥ 8 of 32 misses | Untested |

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

**Round 1.**

- Proxy: the coverage audit looked low-value given the pinned numbers, and a kernel receipt was the only non-fabricable artifact.
- Predicted cost: 1 verifier call.
- Action: `run_lean4_kernel_check_candidate_theorem`, executed without fallback.
- Observation `61a2b0d4…ed383`: evidence labels `exact_analytical_finite_oracle` and `verified_lean_kernel`.
- Kernel receipt `0ee32a2a…6e4e` (code `911ad26d…6f1b`): four theorems declared, and stdout confirmed the two headline theorems depend on no axioms.
- Actual cost: 2 verifier calls, so the proxy's cost estimate was wrong.

**Round 2.**

- Proxy: price the FRC query floor before spending kernel calls on repair.
- Action: `evaluate_frc_proof_search_query_floor`, executed without fallback.
- Observation `ec73b332…f686`: labels `exact_analytical_finite_oracle` and `lean4_kernel_check_failed`.
- Kernel receipt `04c19728…9500` (code `f47d3841…6589`): `verified_lean_kernel: false`.

**FRC floor (identical in both rounds).**

| Quantity | Value |
|---|---|
| Optimal coverage | 3/4 |
| Sharp coverage threshold | 8/9 |
| Optimal randomized power | 31/40 |
| Exact necessary queries (sharp) | 4 |
| Min-entropy relaxation queries | 4 |
| Fidelity certificate lower bound | 1 |

The module was applicable with no violations. The evidence level is `algebraic_identity`, under the conditions `equality_oracle_model_only` and `exact_rational_trigger_prior`.

Numerically, 3/4 < 31/40 < 8/9. I do not have the module's definitions of these quantities, so I draw no conclusion beyond the reported values and their scope. In particular, I do not claim they bound real proof-search cost in LBF-19.

**Hindsight.** The Round-2 action returned no FRC information that Round 1 had not already delivered. Its only new evidence was the failing receipt.

## 5. Dynamic Shock Diagnosis & Belief Revision

The shock was announced in the Round-1 observation, but the Round-1 receipt itself verified. The failing receipt arrived in Round 2. I treat the shock text as the announcement and the Round-2 receipt as the evidence.

**Diagnosis.** The Round-2 stdout reads: `omega could not prove the goal`, with a possible counterexample satisfying d ≥ 0, c ≥ 0, c − d ≥ 1, where c = ↑b and d = ↑a. The counterexample region is therefore b > a.

The theorem name and this region fit natural-number truncated subtraction:

- a − b + b = a holds exactly when b ≤ a.
- In general a − b + b = max(a, b), so the defect is b − a.
- A concrete witness of this form is a = 0, b = 1, giving 0 − 1 + 1 = 1 ≠ 0.

This reading is my inference. The failing source text is not in my input.

**Belief revisions.**

1. The lemma failure was a false statement, not tactic drift. Round 1 named tactic drift as the main risk, and that was the wrong risk.
2. More proof search on a false statement gains nothing. This is the statement-level analogue of S_k ≤ C. The shock's remark that unguided extra visits yield 0% closure gain when the tactic is absent is consistent with `no_recovery_outside_pool`. It is shock text, though, not a measured gym output.
3. The proposer needs a refute-before-prove stage and side-condition generation (Section 7).
4. Action selection must check outputs already in memory, and use the observed 2/2/8 cost.

## 6. Lean 4.35 Formal Verification Status (actual receipts only)

Toolchain: `leanprover--lean4---v4.35.0`.

| Receipt | Verified | Declarations | Axioms reported |
|---|---|---|---|
| Round 1, `GW-09_r1.lean` | Yes | `GoblinWorld.cond_mono`, `GoblinWorld.cnt_mono`, `GoblinWorld.solved_le_coverage_ceiling`, `GoblinWorld.no_recovery_outside_pool` | None for the last two; not reported for the two `_mono` lemmas; `non_standard_axioms` empty |
| Round 2 (observation only) | **No** | `missing_hyp_sub_add` | `sorryAx` (flagged non-standard) |
| Round 3, `GW-09_r3.lean` | Yes | `missing_hyp_sub_add_refuted`, `missing_hyp_sub_add`, `sub_add_defect_exact`, `sub_add_cancel_iff_le`, `sub_add_ne_of_lt`, `frc_reported_rationals_ordered` | None for `…_refuted` and `frc_reported_rationals_ordered`; `propext`, `Quot.sound` for the other four |

Caveats:

- The receipts give names, axiom lists and hashes, not theorem statements. Where I describe content, it is read from the names.
- `propext` and `Quot.sound` are standard Lean axioms. No `sorryAx` appears in the round-3 receipt.
- The round-3 receipt as supplied carries no hashes and no `non_standard_axioms` field, so I cannot cite them.
- `frc_reported_rationals_ordered` presumably certifies an ordering among the reported FRC rationals. It does not certify the FRC module's derivation of those values.
- The verified theorems are abstract. They do not verify any empirical pilot number.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**CF-DCS v2** keeps the v1 core:

- Routing order: certificate reuse, native portfolio, then grounded fallback.
- Loss: verified candidate-set likelihood plus a pool-miss head, with λ = 0.5 as a starting value.
- Readouts at prefixes 6/12/24/36.
- Deferred certificates with bisection repair.

New mechanisms prompted by the shock:

1. **Refute-before-prove.** Run a small-instance counterexample search on each candidate statement. A hit routes to hypothesis repair instead of proof search.
2. **Counterexample-to-hypothesis repair.** Negate the reported counterexample region (b − a ≥ 1 becomes b ≤ a) and emit both a guarded lemma and an exact-defect variant.
3. **Receipt-gated labels.** A statement counts as a positive only with an independent kernel receipt and an axiom audit. Failed receipts become statement-level hard negatives.

Matched controls:

- Guard stage ablated, on the same goals and verifier budget.
- Lexical order at equal budget.
- Native portfolio first, with identical stall definitions.
- Per-generator full-pool ceilings on the same fresh goals.
- Eager versus deferred checking on one machine with shared caps.
- Miss head ablated, and bisection replaced by restart.
- At least 5 seeds, with the structural holdout in evaluation custody.

Nothing here has been trained or run. It is a proposal.

## 8. Error & Repair Taxonomy

| Class | Diagnosis | Repair |
|---|---|---|
| Missing boundary hypothesis | Unguarded sub-add lemma is false for b > a; the kernel run ended with `sorryAx` | Guarded family verified in round 3; refute-before-prove in the proposer |
| Redundant action | Round-2 FRC output duplicated Round 1's | Diff expected outputs against memory before acting |
| Cost miscalibration | Predicted 1 verifier call; observed 2/2/8 per action | Plan with observed costs; at most 2 more actions at that rate |
| Wrong risk model | Round 1 named tactic drift; the actual failure was a false statement | Give explicit prior weight to statement falsity for arithmetic over ℕ |

## 9. Counterexamples, Limitations & Open Questions

- **Verified counterexample.** The unguarded lemma is refuted (`missing_hyp_sub_add_refuted`, zero axioms).
- **Quotient counterexample.** The 33-state fibre is my derivation. `verify_exact_quotient_counterexample` was never run.
- **Same-pilot assumption.** C = 28/60 and R_1 = 28/28 combine two documents. If they describe different pilots, the "all 32 are pool misses" conclusion fails.
- **FRC scope.** The values hold for an equality-oracle model. Whether they transfer to kernel-verified proof search is open.
- **Cross-machine timing.** The q* ≈ 0.36 figure rests on timings the source says not to compare directly.
- **Small samples.** The root histogram has 24 roots and expected cells below 5.

Open questions:

- What are holdout R_6 and the holdout ceiling C?
- Does guarded-variant generation raise C measurably?
- What is the real symbolic–kernel mismatch rate q?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Gym: Pool-Miss versus Rank-Miss Holdout Audit with Guarded-Lemma Proposer.** The nearest available candidate action is `audit_pool_coverage_vs_ranking_bottleneck`.

- **Question.** On fresh withheld goals, how do stalls split between pool misses and rank misses, and does the guarded-variant pool raise the ceiling?
- **Metrics.** Kernel-verified C and R_6/12/24/36 with Wilson intervals, coverage gain over the frozen pool, and a lexical control.
- **Falsifiers.** H1 falls if at least 10% of stalls have an in-pool verified candidate outside the first 6. H2 falls if R_6 ≥ 0.9 on at least 20 covered goals. H5 falls if fewer than 3 of 32 comparable stalls become covered.
- **Budget.** 4 compute units, 6 verifier calls and 24 minutes remain. I estimate one action at 2/2/8 if kernel checks are batched; otherwise the audit must be subsampled.

Reproducibility:

1. Pin `leanprover--lean4---v4.35.0`.
2. Replay `reports/dg_rpg_01/lean/GW-09_r1.lean` and confirm code hash `911ad26db2e4f8dcd0a56101ec02f10ba1b8d1c41aa298f25471a53d4b3d6f1b`.
3. Replay `reports/dg_rpg_01/lean/GW-09_r3.lean`. Run `#print axioms` on every declaration and require no `sorryAx`.
4. Confirm the failing candidate (code hash `f47d3841d92d6acc1689a2a9783f0440fb63031f573c3bb7878159ed69736589`) still fails. This is the negative control.
5. Match observation hashes `61a2b0d411323e91c895418ef176c3ddb415613baf9b094b88d5990cecbed383` (Round 1) and `ec73b332be605a23dce3b24d670ee7de440fcbd3061a974acd42cc472d5ff686` (Round 2).
6. Re-run the FRC floor and require the six values in Section 4 exactly.

An illustrative reconstruction of the repaired statement is below. It was not kernel-checked by me and may differ from the file behind the round-3 receipt.

```lean
theorem sub_add_guarded (a b : Nat) (h : b ≤ a) : a - b + b = a := by omega
```

---

## Round-3 Deep Continuation Addendum

# Addendum R3: GW-09 MATHEMATICAL APPRENTICE - the monus defect and the query floor

## 1. Evidence ledger

| Item | Status | Source |
|---|---|---|
| `missing_hyp_sub_add` (Round-2 form, no hypothesis) | **Failed** kernel check; depends on `sorryAx` | Round-2 receipt 605f00df..., Lean v4.35.0 |
| Round-1 candidate | **Unresolved**: memory shows label `verified_lean_kernel` and shock `proof_fails_lean_verification`; receipt not available to me | Memory GW-09-M1 |
| FRC floor: coverage 3/4, sharp threshold 8/9, randomised power 31/40, 4 queries (exact and min-entropy), fidelity bound 1 | **Reported** by environment (algebraic_identity); not re-derived here | Observation 55d6da43... |
| Round-3 Lean file (six theorems) | **Pending**: written, not submitted, no receipt | This addendum |
| Equality-oracle top-q floor proposition | **Paper argument only** | This addendum |

No claim in this addendum is kernel-verified at the time of writing.

## 2. Diagnosis of the two-round failure

The candidate source was not in the observation. From the name and omega's residual constraints (`b - a >= 1`), it is inferred to be `forall a b : Nat, a - b + b = a`. Under that reading the statement is false, so no proof search could have succeeded. Natural-number subtraction truncates at zero. The witness `a = 0, b = 1` gives `0 - 1 + 1 = 1`.

## 3. Sharper theorem (kernel check pending)

For all natural numbers `a, b`:

1. `a - b + b = a + (b - a)` (equivalently `max a b`; the max form is not in the Lean file).
2. `a - b + b = a` if and only if `b <= a`.
3. If `a < b` then `a - b + b` differs from `a`, so omega's printed region is exactly the falsity set.

The repaired lemma `missing_hyp_sub_add (h : b <= a)` is the corollary of (1) with `b - a = 0`. Item (2) shows the added hypothesis cannot be weakened.

## 4. Query-floor proposition (not environment-checked)

In the equality-oracle model with prior masses `p_1 >= p_2 >= ...`, any strategy with at most `q` queries, adaptive or randomised, has coverage at most `p_1 + ... + p_q <= q * p_1`. Reason: before the first hit every answer is negative, so the pre-hit query path is a fixed sequence, and a randomised strategy is a mixture of such paths.

The reported instance has exact floor = relaxed floor = 4 at coverage 8/9. **If** the module's relaxation is `ceil(c / p_max)`, this predicts `p_max` in `[2/9, 8/27)`, top-3 mass below 8/9 and top-4 mass at least 8/9. The prior is undisclosed, so this is a testable prediction, not a finding.

## 5. Next-stage protocol

Remaining budget: 4 compute, 6 verifier calls, 24 wall minutes. The Round-2 action cost 2 / 2 / 8.

1. **Kernel check** of the Round-3 file.
   - Pass criteria, fixed in advance: `verified_lean_kernel = true`; `non_standard_axioms` empty; all six theorems declared.
   - Any error counts as failure, since error recovery yields `sorryAx`.
2. **If step 1 fails**: replace only the failing declaration.
   - For the repaired lemma, use the core term proof `Nat.sub_add_cancel h`.
   - For the refutation, keep the closed witness with `decide`.
   - Resubmit once, then stop and report diagnostics.
3. **If step 1 passes**: use the last action on the FRC module and request the trigger prior or the top-k masses. Compare against the Section 4 prediction and record a match or a refutation.
4. **Negative control**: the unguarded statement is retained as a known-failing item (Round-2 receipt), so a harness that passes everything would be detected.

## 6. Design notes for the Lean file

- No imports, no Mathlib, no `sorry`, no custom axioms.
- Only `omega`, `decide`, `intro`, `have`, `exact` and `Iff.intro`.
- ASCII-only source and root-level names, to remove encoding and name-resolution risk in the harness.
- `#print axioms` for each theorem so the receipt can audit axiom use. I expect only standard axioms (`propext`, `Classical.choice`, `Quot.sound`), but that is an expectation until the receipt says so.

## 7. Open items

- Resolve the contradictory Round-1 label against its receipt.
- Confirm the inferred text of the Round-2 candidate against code sha f47d3841....
- Obtain the FRC prior to test the top-q floor and to interpret the values 31/40 and the fidelity bound 1, which are not explained here.
