# GoblinWorld Monograph — GW-10: EVOLVING CONSTITUTION

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `ResearchMembrane -> Archivist`  
> **Catalog Roots:** `SRS-016, SRS-098, SRS-099, SRS-100` | **Shock Event:** `trusted_result_revoked_methodology_audit` | **Trajectory SHA-256:** `53c70dd6bdc7d15b9c3dd4697821b95bc75540eaddb5744285ce0649436f3e0d`

# GW-10 — EVOLVING CONSTITUTION: A Monograph on Root Custody, Evidence Typing and Verification Budgets (DG-RPG-01)

Roles: ResearchMembrane (Round 1) → Archivist (Round 2). Catalog roots: SRS-016, SRS-098, SRS-099, SRS-100.

Evidence tags used throughout:

- **(O)** authoritative external CPU observation.
- **(L)** Lean 4.35 kernel receipt.
- **(K)** stated in pinned excerpts carried from Round 1.
- **(D)** derived by hand here, not machine-checked.
- **(C)** conjecture or design proposal.

---

## 1. Executive Summary & World State

**The shock refutes the claim that existing gates suffice, and the amendments below are designed to block its three flaws; they have not been executed or formally verified.** The shock revoked a trusted result for three reasons: synthetic scenarios labelled confirmation-ready, confirmation roots in a public Git file, and a post-observation forecast scored as prospective.

**What happened.**

- Round 1 executed `audit_evalmath_leakage_and_selection_risk` with no fallback.
- Round 2 executed `solve_meta_verification_budget_policy` with no fallback.
- The Round-1 shock was `trusted_result_revoked_methodology_audit`. Round 2 had no shock.
- `exact_oracle_regret` is `null` in both rounds, so our action choices were not regret-scored.

**What is established.**

1. Five arithmetic floor theorems are kernel-verified with empty axiom lists (L). They cover the max-based sham floor (59 suffices, 58 fails), the second-order floor (93 suffices, 92 fails) and the Bonferroni sign floor for 103 comparisons.
2. The exact finite oracle (O) solves a budget-3 verification-allocation problem.
   - Optimal first action is `test_target`, with value 5603/16000.
   - Calibrate-then-test has regret 2331/10000.
   - Greedy myopic and second-grader-only each have regret 3/16000.
3. The leakage and FRC modules returned exact algebraic outputs (O) for instances whose parameters are not visible.
4. A synthetic 60-root BPD control (O) shows the paired sham-versus-target pipeline works. It carries no empirical weight.

**What is not established.**

- No per-claim inventory audit was observed, so the relative dominance of H1–H3 is undetermined.
- H5 is untested.
- Round-2 gym outputs carry the same receipt hashes as Round 1. They are one evidence unit, not a replication.
- The constitutional amendments (§5) are design proposals.

**Resources.** 8/8/35 (compute units / verifier calls / wall minutes) → 6/6/27 → 4/4/19.

**Provenance.**

- Round-1 observation sha256: `dfc56f7e3789ab241a9844a49ae991c6143b824219756f4a84498c564795fcc5`
- Round-2 observation sha256: `64dbf82a2e26cda39d043ce797d1067483d93bf595c5694d1dfad0bc64193a45`

---

## 2. Pinned Empirical & Mathematical Background

**Visibility.** SRS-016 excerpts were visible in Round 1. Not visible: SRS-098, SRS-099, SRS-100, the FRC text, the compactification text and the feedback-channel paper. Anything depending on those is (C) or a tentative reading of module outputs.

**Pinned facts (K).**

- SRS-016 gives a sham floor of 59 worlds.
- In ARG-03 development, 103 comparisons gave 19 nominal p < 0.05, and none survived Holm.
- Loop steps, tokens, probes and doses on one root are one unit. One task transformed 64 ways is one family.
- The HG-08 shape is 32 worlds × 256 states = 8192 rows.
- Lean-exhaustive theorems, toy synthetic laws and trained-model observations must remain distinct classes.

**Constitution.** C_v = (ρ, ℓ, G1..G7, B, A), with ρ: rows → roots, ℓ: claims → evidence class, B the leak budgets and A the amendment rule. A claim is admissible as PROSPECTIVE_CAUSAL iff G1–G5 all hold. A failure downgrades the class and never deletes the record.

**Evidence classes present in this world.**

| Class | Source | Weight in n_emp |
|---|---|---|
| `verified_lean_kernel` | Lean receipt | 0 (structural) |
| `exact_analytical_finite_oracle` | leakage, FRC, allocation modules | 0 (structural) |
| `constructed_mechanistic_control_cpu` | BPD 60-root control | 0 (design validation) |
| trained-model empirical | none observed in GW-10 | — |

No observation in this world is trained-model evidence. Every empirical-sounding statement below therefore has n_emp = 0.

---

## 3. Competing Hypotheses & Mathematical Derivations

### 3.1 Hypotheses (from Round 1)

- **H1** pseudo-replication dominant.
- **H2** selection/leakage dominant.
- **H3** label confusion dominant.
- **H4** existing gates suffice (null).
- **H5** leak bound too conservative by more than 10×.

### 3.2 G1 — root quotient (D)

With n roots, m rows per root and intra-root correlation r:

Var(mean) = (σ²/(nm))·(1 + (m−1)r), so n_eff = nm/(1 + (m−1)r).

For 32 × 256 rows, r = 0.1, 0.5, 1 gives n_eff ≈ 309, 63.8, 32. The r values are illustrative.

Gate: n_roots ≥ N* = max(n_plan, n_sign, n_sham).

- **Sign floor.** An all-positive two-sided exact sign test has p = 2^(1−n). Bonferroni over m needs 2^(n−1) ≥ m/α. For m = 103 and α = 0.05, m/α = 2060 and 2^11 = 2048 < 2060 ≤ 4096 = 2^12, so n ≥ 13.
- **Sham floor (max).** 1 − q^n ≥ γ with q = γ = 0.95 gives n = 59, since 0.95^58 ≈ 0.05105 > 0.05 > 0.04850 ≈ 0.95^59.
- **Sham floor (second-largest).** q^(n−1)·(q + n(1−q)) ≤ 0.05 gives n = 93 (≈ 0.04998 at 93, ≈ 0.05214 at 92).
- **Zero-variance trap.** The naive n = ((z_a + z_b)s/δ)² → 0 as s → 0. READY therefore requires a pilot effect above the floor and n ≥ n_sign, independent of s.

### 3.3 G2 — fibre-pure labels (D)

The minimum misclassification of evidence class by any reader is L*(φ_pub) = Σ_z min(a_z^syn, a_z^emp). The gate requires L* = 0 for both class and root id. n_emp(d) counts the union of roots of empirical premises only.

### 3.4 G3 — commit-before-read (D)

A claim is prospective iff t_c < t_r. Otherwise it joins the retrospective family F with Holm thresholds α/(|F| − j + 1) and forecast weight 0.

From (K), no Holm survivor among 103 implies min p ≥ 0.05/103 ≈ 4.85e-4. The expected number of nominal hits under an independent global null is 5.15. The comparisons share cases, so the 19 observed hits cannot be read as signal.

### 3.5 G4 — leak budget (D)

By Hoeffding plus transcript counting:

P(any |emp − true| > ε) ≤ 2k^q·exp(−2nε²) ≤ δ iff q·ln k ≤ B(n, ε, δ) = 2nε² − ln(2/δ).

At δ = 0.05, ln 40 ≈ 3.689.

- n = 59, ε = 0.2: B ≈ 4.72 − 3.689 = 1.03 nats ≥ ln 2. This allows exactly one binary emission ("score once").
- n = 60, ε = 0.1: B ≈ 1.2 − 3.689 < 0. No emission is licensed at that precision. (The Round-1 excerpt was truncated at this example. The value here is recomputed.)

### 3.6 Verification allocation — reconstruction of the oracle value (D)

The spec (O) is:

- P(true) = 2/5.
- The grader is good with probability 1/2 (accuracy 17/20), otherwise biased and always positive.
- Second-grader accuracy is 19/20.
- Costs: test 1, calibrate 1, audit 2. Budget 3. Gain and loss are ±1.

**Second-grader-only.** Accept iff positive: 0.4·0.95 − 0.6·0.05 = 0.35 = 7/20. This matches (O).

**Test-first.** A negative test outcome proves the grader is good, because the biased grader never says negative.

- *Positive branch.* Joint masses are true 0.37 and false 0.345. Audit and accept iff positive: 0.37·0.95 − 0.345·0.05 = 0.33425.
- *Negative branch.* Joint masses are true 0.03 and false 0.255.
  - Audit yields 0.03·0.95 − 0.255·0.05 = 0.01575.
  - Two further tests with accept-iff-both-positive yields 0.03·0.7225 − 0.255·0.0225 = 0.0159375.
- *Total.* 0.33425 + 0.0159375 = 0.3501875 = 5603/16000. This equals the oracle optimum.

The branch difference, 0.0159375 − 0.01575 = 3/16000, equals the oracle regret of greedy and second-grader-only.

**Caveat.** This reconstruction assumes repeated tests are conditionally independent given grader type and truth. The oracle exposed only the first action and the values, not the policy trace. It is (D).

**Structural reading.** The target test doubles as a partial calibration. That is why spending a unit on `calibrate_gold_neg` first is heavily dominated in this spec.

---

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

### 4.1 Round 1 (ResearchMembrane)

**Proxy.** The leakage/selection audit was judged highest value. It grounds three of four gates, touches no sealed roots and costs about 2 of 8 verifier calls.

**Action.** Executed as proposed. It cost 2 compute units, 2 verifier calls and 8 wall minutes.

### 4.2 Round 2 (Archivist)

**Proxy.** After the shock, the remaining verifier calls must be allocated across amendment checks under uncertain grader reliability. The exact Bellman allocation is oracle-gradeable and touches no sealed roots. The 59 floor was already kernel-checked.

**Action.** Executed as proposed. It cost another 2/2/8.

### 4.3 Observations (O)

The gym payload is the same in both rounds.

**Feedback-channel leakage** (applicable, no violations, evidence level `algebraic_identity`).

| Quantity | Value |
|---|---|
| Score-only minimum queries, lower bound | 8 |
| Group-testing upper bound | 31 |
| Observed accuracy | 4/5 |
| Independent-judge accuracy | 37/50 |
| Shared-error excess | 3/50 |
| Noise ceiling | 9/10 |
| ε₀ | 1/16 |
| Reaches ceiling without memorization | false |
| Feasible | true |
| Cycle-space β₁ | 0 |
| Separate equals joint | true |

Shared-error excess is consistent with 4/5 − 37/50 = 3/50.

*Tentative reading:* in the module's instance, a score-only channel permits extraction in between 8 and 31 queries. Judge-shared errors inflate observed accuracy by 6 points. With an acyclic category graph, separate marginal constraints lose nothing against joint ones. The instance parameters are not visible, so these numbers do not transfer to our sealed readouts.

**FRC self-designed evaluation** (applicable, no violations).

| Quantity | Value |
|---|---|
| Optimal coverage | 4/5 |
| Sharp coverage threshold | 8/9 |
| Optimal randomized power | 41/50 |
| Exact necessary queries (sharp) | 4 |
| Min-entropy relaxation queries | 3 |
| Fidelity certificate lower bound | 1 |

*Tentative reading:* the min-entropy relaxation undercounts necessary queries by one in this instance. Budgeting self-evaluation by the relaxation would under-provision.

**BPD 60-root control** (`constructed_mechanistic_control_cpu`, seed 137, dim 32, true rank 4, retained rank 4, noise 0.05, 60 independent roots).

| Quantity | Value |
|---|---|
| Mean target − clean | 0.0 |
| Mean sham − clean | 0.154611 |
| Mean sham advantage | 0.154611 |
| Paired t | 9.5578 |
| Sham admission fraction | 0.0 |
| Normalized pilot rows | 60 |

- The implied SD of paired differences is ≈ 0.154611·√60/9.5578 ≈ 0.125 (D).
- The stated scope is: "NOT a real 1B BPD decomposition."
- The field name "sham advantage" is the sham-minus-target gap. Read with the 0.0 admission fraction, the sham arm departs from clean and is never admitted. The direction semantics are inferred, not documented.
- Receipt: `c34a60b3…ba1aa1a`.

**Meta-verification allocation** (`exact_analytical_finite_oracle`, budget 3, 53 Bellman states cached).

| Policy | Value | Regret |
|---|---|---|
| Optimal Bayesian Bellman | 5603/16000 | 0 |
| Greedy myopic VOI | 7/20 | 3/16000 |
| Second grader only | 7/20 | 3/16000 |
| Calibrate then test | 9367/80000 | 2331/10000 |
| Always test uncalibrated | 557/8000 | 4489/16000 |
| Stop immediately | 0 | 5603/16000 |

- All regrets are arithmetically consistent with the values (D check).
- `dg2_003_theorem1_check` is null, so no theorem check was performed by the adapter.
- Solver receipt: `ac6fff9b…3d16642`. Adapter receipt: `4694e96d…a64651`.

### 4.4 What the observations did not provide

They provided no per-claim n_rows/n_roots, no custody timestamps, no m_actual versus m_planned and no adaptive-analyst simulation. The falsifiers of H1, H2, H3 and H5 were therefore not exercised.

---

## 5. Dynamic Shock Diagnosis & Belief Revision

### 5.1 Diagnosis

The shock (O, environment narrative) names three flaws. Each maps to a gate whose input was self-attested.

| Flaw | Gate | Root cause |
|---|---|---|
| Synthetic planning scenarios labelled confirmation-ready | G2 | Class tag not bound to provenance; L* > 0 |
| Confirmation roots in a public Git file | G4 / custody | Zero-cost unlimited leakage; leak budget meaningless |
| Post-observation forecast scored as prospective | G3 | t_c taken from the claim, not from an ordered log |

### 5.2 Belief revision

- **H4:** refuted. A trusted result passed existing checks with all three defects.
- **H2, H3:** supported by this single case. This is not a prevalence estimate.
- **H1:** not implicated by the shock, and still untested.
- **H5:** untested. It gains urgency, since the amendments tighten G4.
- **Round-1 gate design:** flawed. Any gate whose predicate reads claim-supplied flags inherits the shock's failure.

### 5.3 Proposed constitutional amendments (C_v → C_{v+1}), all (C)

Let H be a collision- and preimage-resistant hash.

**A1 — Bound evidence typing.**

- claim_id := H(statement ‖ class ‖ root_commitment ‖ manifest_hash ‖ parent_ids).
- READY(c) ⇔ class(c) = empirical ∧ n_emp(c) ≥ N* ∧ VerifierBits(c) = 1.
- n_emp counts only roots whose provenance record has a non-synthetic environment label. Labels such as `constructed_mechanistic_control_cpu` and `exact_analytical_finite_oracle` contribute 0.
- Changing the class changes the id, so relabelling is detectable.

**A2 — Root custody.**

- Confirmation roots are never stored in plaintext in any repository.
- Publish only c_i = H(salt_i ‖ root_i) with salt of at least 128 bits. Roots may be low-entropy, so unsalted hashes are brute-forceable.
- Publish the Merkle root M over (c_1..c_n) in the manifest.
- Preferably, derive roots as PRF(k, manifest_hash ‖ i) with k released only after the model and analysis freeze are logged.
- **Burn rule.** For the set X of roots whose plaintext appears in any public artifact before first readout, n_conf := |R \ X|. Burned roots are reclassified as development. READY requires n_conf ≥ N*.
- The leak ledger charges ln k per emission against B(n_conf, ε, δ).

**A3 — Commit order by chain position.**

- Every manifest or forecast commitment h = H(forecast ‖ nonce) and every readout event is an entry in a single append-only hash chain, e_j = H(e_{j−1} ‖ payload_j).
- Prospective(c) ⇔ index(commit_c) < index(first readout touching c's roots) and the opening verifies.
- Wall-clock fields are informational only. External anchoring of chain heads is recommended.
- A failure sets forecast weight to 0 and adds the claim to the retrospective Holm family.

**A4 — Revocation propagation.**

- Claims form a dependency DAG through parent_ids.
- Revocation writes a tombstone entry. Records are never deleted.
- Revocation triggers recomputation of n_emp and class for all descendants.
- Class changes under revocation are monotone downward.

**A5 — Amendment rule.**

- Constitution versions are hash-chained.
- An amendment may downgrade past labels retroactively.
- An amendment may upgrade a past claim only with fresh committed roots under the new version.

**Scope of the guarantee.** Under hash security, A1–A3 give binding and ordering of what is logged. They do not prove that no off-ledger readout occurred or that logged content is truthful. That residual risk needs access control and audit, not mathematics.

### 5.4 Verification-budget implication

In the solved spec, the Bellman result argues against a reflexive calibrate-first audit ordering. A direct test whose negative outcome is diagnostic of grader type is worth more than a separate calibration unit. This holds for that spec only. Generalisation to the amendment audits is (C).

---

## 6. Lean 4.35 Formal Verification Status

One kernel receipt exists: Round 1, `reports/dg_rpg_01/lean/GW-10_r1.lean`, with `verified_lean_kernel: true`.

| Theorem | Axioms | Corresponding hand derivation |
|---|---|---|
| `sham_floor_59_suffices` | none | 0.95^59 below 0.05 |
| `sham_floor_58_fails` | none | 0.95^58 above 0.05 |
| `second_order_93_suffices` | none | second-order tail at 93 ≤ 0.05 |
| `second_order_92_fails` | none | second-order tail at 92 > 0.05 |
| `sign_floor_bonferroni_103` | none | 2^11 < 2060 ≤ 2^12 |

**Caveats.**

- The receipt lists theorem names and axiom sets. The formal statements were not included in the payload, so the correspondence column is inferred from the names and the Round-1 derivation.
- There is no Round-2 Lean receipt.

**Not kernel-verified.**

- The n_eff formula.
- The L* gate.
- The G4 Hoeffding/transcript bound and its numeric examples.
- The policy reconstruction of §3.6.
- Amendments A1–A5.
- The iid-sham-world modelling assumption that makes the floors meaningful.

The Lean results certify arithmetic, not the applicability of the model.

---

## 7. Successor Training Recipe & Matched Controls (advisory only)

**LV-RQ-TVA (Ledger-Verified Root-Quotient Typed-Verdict Adapter).** No training has been run. Nothing in this section is a result.

**Objective.** This is unchanged from RQ-TVA.

- Frozen base with LoRA adapter, plus an optional bounded-recurrence variant.
- Heads for verdict, violation set and evidence class.
- Loss = CE + BCE + λ₁·Brier + λ₂·V_root + λ₃·selective-risk abstention (+ ponder cost).
- Root-first batching. Effective batch size is reported in roots.
- Checkpoint selection on the calibration split only.

**Changes motivated by the shock.**

1. **Verifier-computed mask.** The prospective_causal logit is masked unless an external deterministic verifier over the hash chain emits the chain-order, commitment-opening and n_emp ≥ N* bits. Claim text cannot set them. This repairs the v1 weakness.
2. **Planted-flaw hard negatives.** These cover the three shock patterns. They are generated synthetically and labelled as synthetic.
3. **Revocation-consistency term.** Descendants of a revoked premise may not be assigned a class above the downgraded one.
4. **Leak ledger.** Retained from v1. Training halts when B is exhausted.

**Matched controls.**

- Frozen base with no adapter.
- Random adapter at equal rank and parameter count.
- v1 self-declared-flag mask at identical parameters (isolates mechanism 1).
- Shuffled ledger bits at equal marginal rate.
- Root-id-shuffled sham invariance at equal λ₂.
- Unmasked class head.
- Planted negatives replaced by an equal count of clean examples (isolates mechanism 2).
- Recurrent controls: one pass, matched untied depth, shuffled loop state, fixed loop count.
- Constant-accept negative control.
- Sham threshold from at least 59 independent development worlds, disjoint from effect roots.
- Confirmation on fresh committed root families, scored once with an exact sign or cluster-level test under the registered family.

**Admission.** Any claim of benefit requires n_roots ≥ N*, A1–A3 compliance and a pre-committed contrast.

---

## 8. Error & Repair Taxonomy

| # | Error class | Diagnosis | Repair |
|---|---|---|---|
| E1 | Self-attested gate inputs | G2/G3 and the v1 mask trusted claim-carried tags and flags. The shock exploited exactly this. | A1–A3 and externally computed verifier bits |
| E2 | Action–observation mismatch; self pseudo-replication | The expected inventory audit was not delivered. Round-2 payload receipts are identical to Round 1. | Mark H1–H3 and H5 untested. Count the two rounds as one unit. Pre-check that a gym can emit the falsifier quantity. |
| E3 | Synthetic-control overreach risk | t = 9.5578 on a constructed control with target delta exactly 0.0, and 60 roots for both threshold and effect. | Weight 0 in n_emp; disjoint roots; variance-independent sign floor |
| E4 | Oracle-instance transfer | Leakage and FRC numbers come from instances whose parameters are not visible. | Use only as existence or shape evidence; no numeric transfer to G4 |
| E5 | Name-based formal correspondence | Lean statements were not visible; only names and axioms. | Archive the statement text alongside receipts in future rounds |

---

## 9. Counterexamples, Limitations & Open Questions

**Counterexamples to our own rules.**

- **G3/A3.** An analyst reads sealed outcomes off-ledger and then commits. Chain order is then satisfied vacuously. Cryptography orders logged events only.
- **A2.** Without a salt, a commitment to a root drawn from a small seed space is invertible by enumeration.
- **G1.** The 59 floor assumes iid sham worlds. Sixty roots from correlated families can have far fewer effective units, as the n_eff formula shows.
- **G4.** The k^q bound is worst-case. If H5 holds, score-once is needlessly strict. If the analyst has side information, as with roots in public Git, no finite B is meaningful.
- **§3.6.** If repeated target tests are perfectly correlated, the "two more tests" branch yields nothing. The reconstruction would then not explain the oracle optimum.

**Limitations.**

- No trained-model evidence exists in this world.
- Shock evidence is a single narrative case.
- SRS-098, SRS-099, SRS-100 and the FRC text were not consulted.
- The R2 decision proxy is the Archivist's stated rationale. Its value-of-information was not regret-scored.
- The meta-verification spec has budget 3. The world's remaining budget is 4 calls with different actions and costs.

**Open questions.**

1. What is the actual prevalence of H1, H2 and H3 defects across the claim inventory?
2. Is the G4 bound within 2× of achievable overfitting at n = 59 and q ≤ 16?
3. Does test-first optimality persist when a negative test is not perfectly diagnostic, that is, when the biased positive rate is below 1?
4. Can the amendments' gate predicates be stated and kernel-checked as decidable functions over a ledger datatype?
5. What independence structure justifies treating sham development worlds as iid?

---

## 10. Next Executable CPU Gym & Reproducibility Instructions

### 10.1 Proposed gym: LeakLadder-59 with Hash-Chain Custody Replay

This is a proposal. It has not been run.

**Part A — H5 falsifier.**

- Generate null worlds with n = 59 independent roots and outcomes in [0, 1].
- An adaptive threshold-ladder analyst receives q ∈ {1, …, 16} emissions of alphabet size k ∈ {2, 4}.
- Metric: the ratio of the maximum achieved |emp − true| to √((q·ln k + ln(2/δ))/(2n)) at δ = 0.05.
- H5 is falsified if the ratio is ≥ 0.5 for some q ≤ 16.
- H5 is supported only if the ratio stays below 0.1 across all q.
- Use exact enumeration where feasible. Otherwise use seeded Monte Carlo with worlds as the unit and a pre-registered seed list.

**Part B — custody replay.**

- Build ledgers containing clean cases and planted cases of each shock flaw: synthetic-as-ready, exposed root, commit-after-read.
- Run the deterministic verifier for A1–A3.
- Report exact detection and false-rejection counts.

**Cost and priority.**

- Cost (author estimate): about 1 compute unit, 1 verifier call and a few CPU-minutes. This is within the remaining 4/4/19.
- It comes first because it is the only pending hypothesis with a complete CPU falsifier, and it is the cheapest executable test of the amendments.

### 10.2 Reproducibility of what is reported here

- **Environment.** Schema `dg.rpg01.environment.v1`, world GW-10. Compare observation hashes against §1.
- **BPD control.** Adapter `bpd_rank_vs_dose_matched_sham_cpu`, schema `dg.srs01.gym_adapters.v2`, seed 137, dim 32, rank 4/4, 60 roots, noise 0.05. Expected receipt: `c34a60b3e03a82a9470aa1d6005617138ec1e41cba43f93143efcd44aba1aa1a`.
- **Allocation.** Adapter `bayesian_uncertain_reliability_allocation`, spec as in §3.6, budget 3. Expected solver receipt: `ac6fff9be3e02af25785ec791fe2d7cdcdea155a1b87d95414d4a4f2b3d16642`. Expected adapter receipt: `4694e96d552718afce01f10f86c866a5debbe0f5e9392c72134474a09aa64651`.
- **Lean.** Re-check `reports/dg_rpg_01/lean/GW-10_r1.lean` under Lean 4.35. Expect the five theorems of §6 with empty axiom lists.
- **Hand derivations.** §3.2–3.6 are reproducible with exact rational arithmetic. The §3.6 total must equal 5603/16000 exactly.

**Archival rule.** Per A4/A5, this monograph is entered as constitution-version C_{v+1} proposal material. Every claim carries the class and status listed in the metadata inventory. No claim here is PROSPECTIVE_C
