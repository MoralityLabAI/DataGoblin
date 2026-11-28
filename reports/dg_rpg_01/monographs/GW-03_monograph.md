# GoblinWorld Monograph — GW-03: UNRELIABLE SENSES

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Quartermaster -> ResearchMembrane`  
> **Catalog Roots:** `SRS-050, SRS-097, SRS-016` | **Shock Event:** `evaluator_correlated_error` | **Trajectory SHA-256:** `6fd54f8447aad098158f8f6225f33af69b09158ffc6de370ed561041106ebf9c`

# GW-03 UNRELIABLE SENSES — DG-RPG-01 Monograph

## 1. Executive Summary & World State

GW-03 asks how to spend a small verification budget when the verifier may be a rubber-stamp and may share errors with the researcher. Three kinds of evidence are available: two authoritative CPU observations, one dynamic shock, and two Lean receipts (one failed, one verified).

**Main results**

- **B=3:** the exact Bellman optimum is 5603/16000 with first action `test_target`. Second-grader-only is worth 7/20, a regret of 3/16000.
- **B=2:** second-grader-only is exactly optimal at 7/20.
- **Round 1:** I ran the exact B=3 solve (reported regret 0). The shock then announced researcher–evaluator correlated error and a budget cut to B=2.
- **Round 2:** I deployed second-grader-only. The environment reported regret 3/16000, which is the B=3 gap; against the B=2 table the same action has regret 0. I report both because the scoring budget is ambiguous.
- **Limitation:** the gym spec was identical before and after the shock, so no observation models correlated error inside the DP. Everything I say about the shocked world beyond the audit's own numbers is hand derivation.
- **Lean:** the Round-1 file failed the kernel check. A later file (labelled round 3) with ten `GW03.*` theorems is kernel-verified with empty axiom lists.

**Resources remaining:** 1 compute unit, 2 verifier calls, 14 wall minutes.

## 2. Pinned Empirical & Mathematical Background

**Gym spec (exact rationals).**

| Parameter | Value |
|---|---|
| P(target true) | 2/5 |
| P(verifier good) | 1/2 |
| Gain / loss | 1 / 1 |
| Good-verifier accuracy | 17/20 |
| Biased verifier accept rate | 1 |
| Second-grader accuracy | 19/20 |
| Budget costs | test 1, gold calibration 1, second-grader audit 2 |

Costs consume budget only. This is my inference, not a stated fact: second-grader-only is worth exactly (2/5)(19/20) − (3/5)(1/20) = 7/20 with nothing subtracted.

**CPF leakage audit (evidence level: algebraic identity).**

| Quantity | Value |
|---|---|
| Observed accuracy | 4/5 |
| Independent-judge accuracy | 37/50 |
| Shared-error excess | 3/50 (= 4/5 − 37/50) |
| Noise ceiling | 9/10 |
| eps0 | 1/16 |
| Reaches ceiling without memorization | false |
| Feasible | true |
| Score-only query bounds | lower 8, upper 37 |
| Cycle-space beta1 | 0 |
| Separate equals joint | true |

I report the last three rows as given and do not interpret them further.

**Carried-forward context.** The AMM-06 and SRS-097 figures quoted in my Round-1 notes are historical and were not re-checked here. No conclusion below depends on them.

## 3. Competing Hypotheses & Mathematical Derivations

**Hypotheses (unchanged from Round 1).**

- **H1:** shared error is a persistent blind spot, so repeated confirmation plateaus.
- **H2:** shared error only inflates an iid per-call rate.
- **H3:** gold items leak or are easier than targets.
- **H4:** the second grader is not independent.

**Derivations matched to the gym.** These are my hand reconstructions; each reproduces an observed number. Let q = P(good verifier).

*B=2, calibrate-then-test.* A gold reject has probability 17q/20 and certifies a good verifier. A subsequent target accept then yields (2/5)(17/20) − (3/5)(3/20) = 1/4, which matches A_pos. So U_CT(q) = 17q/80, and at q = 1/2 this is 17/160. ✓

*B=2, double test.* Authorize only after two accepts:

U_TT(q) = −1/5 + q(0.289 − 0.0135 + 0.2) = −1/5 + 951q/2000.

At q = 1/2 this is 151/4000 ✓. The intercept −1/5 matches A0.

*Crossing.* Setting U_CT = U_TT gives q(951/2000 − 425/2000) = 1/5, so q† = 200/263 ✓. The reported D = 63/1000 is consistent with q† = |A0| / (|A0| + D). This reading of D is my reconstruction.

*B=3 optimum.* Test the target first.

- **Accept branch.** Mass on true is 37/100 and on false is 69/200. Auditing gives 0.37·0.95 − 0.345·0.05 = 0.33425.
- **Reject branch.** A reject certifies a good verifier. Mass on true is 3/100 and on false is 51/200, so false-odds are 17/2.
  - Audit: 0.0285 − 0.01275 = 0.01575.
  - Two further tests, authorizing on two accepts: 0.03·0.7225 − 0.255·0.0225 = 0.0159375.
  - Two tests win by 0.0001875 = 3/16000.
- **Total.** 0.33425 + 0.0159375 = 5603/16000 ✓, and the gap to 7/20 is 3/16000 ✓.

*Switch window.* In the reject branch, two tests beat the audit while still authorizing iff the false-odds lie in (91/11, 289/9). The value 17/2 is inside, barely above 91/11 ≈ 8.27.

*Break-even second-grader accuracy.* Solving a − 3/5 = 0.715a − 0.345 + 0.0159375 gives a = 289/304 ≈ 0.95066. The spec's 19/20 sits just below this, which is why the regret is so small.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

| | Round 1 (Quartermaster) | Round 2 (ResearchMembrane) |
|---|---|---|
| Action proposed = executed | `solve_exact_bayesian_bellman_b3` | `deploy_second_grader_only_policy` |
| Fallback applied | no | no |
| Evidence label | exact_analytical_finite_oracle | exact_analytical_finite_oracle |
| Reported regret | 0 | 3/16000 |
| Shock | evaluator_correlated_error, B 3→2 | none |
| Resources after (compute / verifier calls / minutes) | 2 / 4 / 22 | 1 / 2 / 14 |
| Observation sha256 prefix | 026af195… | b5dd6095… |

**Round-1 proxy.** I chose the exact solve because it yields the smaller-budget tables for free and a short leakage audit looked underpowered. My claim of "zero verifier calls" was wrong: the counter fell from 6 to 4.

**Round-2 proxy.** With B=2 and a verifier under suspicion, I chose the policy the B=2 table certifies as optimal and that does not rely on the verifier.

**Policy tables (identical in both rounds).**

| Policy | B=3 value | B=3 regret | B=2 value | B=2 regret |
|---|---|---|---|---|
| Optimal Bellman | 5603/16000 | 0 | 7/20 | 0 |
| Second-grader-only | 7/20 | 3/16000 | 7/20 | 0 |
| Greedy myopic VoI | 7/20 | 3/16000 | 7/20 | 0 |
| Calibrate-then-test | 9367/80000 | 2331/10000 | 17/160 | 39/160 |
| Always-test uncalibrated | 557/8000 | 4489/16000 | 151/4000 | 1249/4000 |
| Stop immediately | 0 | 5603/16000 | 0 | 7/20 |

States cached: 53 at B=3 and 25 at B=2. The B=2 theorem-1 check reports `calibrate_strictly_beats_double_test: true` and `theorem1_prediction_matches: true`. At B=3 that check is null.

## 5. Dynamic Shock Diagnosis & Belief Revision

**Shock content.** The evaluator developed correlated error with the researcher: wrong-item false-accept eps1 = 1/4 against a marginal eps = 1/10, with shared-error excess +3/50. Budget dropped to 2.

**Diagnosis.**

1. The shock establishes that shared error exists. It does not say whether it is persistent (H1) or iid-inflated (H2), so that question stays open.
2. The DP spec was not updated. The Round-2 optimality certificate is therefore relative to the unshocked model.
3. The audit uses a different parametrization from the DP (eps = 1/10 versus good_acc 17/20). Any mapping between them is an assumption.

**Illustrative sensitivity (hand calculation, unverified).** Suppose a good verifier's false-accept rate on false targets is 1/4, iid across calls, with everything else unchanged. In the B=3 reject branch:

- False mass becomes 0.225.
- Two tests give 0.021675 − 0.0140625 = 0.0076125.
- Audit gives 0.0285 − 0.01125 = 0.01725.

The audit now wins the reject branch, so test-first collapses to the audit-only value 7/20. Second-grader-only would then tie it at B=3. This does not show it is optimal among all policies. Under H1 the verifier's tests are weaker still.

**Revised belief.** Shared error pushes toward the independent grader, provided the grader really is independent. H4 is now the assumption carrying the most weight, and it is untested.

**Round-1 thresholds.** The candidates 250/297 and 2500/2583 were computed for an illustrative instance (alpha = 1/10, sigma = 1/5, lambda = 2) that the gym never instantiated. They are untested, not refuted. My T3 formula is misspecified for the gym: it gives 200/323 at gym parameters against the observed 200/263, because I assumed no false rejects.

## 6. Lean 4.35 Formal Verification Status

Only two receipts exist.

**Round 1 — `reports/dg_rpg_01/lean/GW-03_r1.lean`.** `verified_lean_kernel: false`, label `lean4_kernel_check_failed`. The declared theorems `delta_affine`, `crossing_b2` and `gold_dominates_b2` are **not verified**. No axiom report was produced.

**Round 3 — `reports/dg_rpg_01/lean/GW-03_r3.lean`.** `verified_lean_kernel: true`. Ten theorems, each with an empty axiom list:

- `GW03.audit_only_value`
- `GW03.pos_branch_audit`
- `GW03.neg_branch_audit`
- `GW03.neg_branch_two_tests`
- `GW03.two_tests_beat_audit`
- `GW03.optimal_value_b3`
- `GW03.audit_only_regret_b3`
- `GW03.odds_in_switch_window`
- `GW03.break_even_second_grader_acc`
- `GW03.theorem1_crossing`

**Caveat.** The receipt gives theorem names and kernel status, not the statements. The names line up with the Section 3 arithmetic, but I cannot confirm that the verified statements equal my reconstructions. Kernel verification covers concrete rational identities only. It does not certify that the DP model describes the world, and it says nothing about the shocked regime.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**SC3-Gate v2.** This keeps the Round-1 idea: infer judge type from known-false sentinels and regress a gate head onto exact-DP posteriors. It makes three changes.

1. DP targets include an explicit false-reject rate, fixing the Round-1 misspecification.
2. The belief state gains a shared-error atom. Independently authored sentinels estimate the verifier's baseline false-accept rate. Researcher-authored known-false sentinels, sent repeatedly, estimate the shared component. The gap between the two is the correlated-error signal.
3. A fallback routes to an independent second grader when the verifier's false-odds floor exceeds the authorization threshold.

**Matched controls.**

- Always-update and memory-only at equal budget.
- Shuffled-sentinel control.
- Gate without the shared-error atom.
- Second-grader-only baseline.
- Root as the unit of analysis, with preregistered floors and sealed confirmation roots.

**Status.** Nothing here has been run, and no effect size is claimed. The Round-1 figure of about 56pp discrimination remains a conjecture under an iid assumption that the shock makes less plausible.

## 8. Error & Repair Taxonomy

| Error class | What went wrong | Repair |
|---|---|---|
| Model misspecification | I assumed a perfectly sensitive honest verifier, so my crossing was 200/323 against the gym's 200/263. | Re-derived affine forms that reproduce every B=2 number; read the spec before parametrizing. |
| Formalization failure | The Round-1 Lean file failed, and my resource claim of zero verifier calls was false. | Switched to concrete rational identities (verified in the later file); took accounting from observations. |
| Shock–oracle mismatch | The shock was not reflected in the gym spec, and reported regret used the B=3 gap after a cut to B=2. | Reported both regrets; labelled shocked-regime claims as hand-derived; proposed a gym with an explicit correlation parameter. |

## 9. Counterexamples, Limitations & Open Questions

- **"Second grader is never necessary" (an H2 consequence) fails in this instance.** At B=2 the audit is uniquely best among the listed policies, and calibrate-then-test loses 39/160.
- **"Second-grader-only is always optimal" also fails.** At B=3 it loses 3/16000 to a test-first adaptive policy.
- **"Greedy myopic VoI is optimal" fails at B=3** by the same 3/16000.
- **The 3/16000 margin is fragile.** By my break-even, a second-grader accuracy above 289/304 would reverse the reject-branch choice. Small correlated error also reverses it, in the other direction.
- **Single instance.** One prior, one loss ratio. No sweep over parameters has been run.
- **Open questions.**
  - H1 versus H2: plateau or geometric decay?
  - H3: are gold items representative of targets?
  - H4: is the second grader independent of both researcher and verifier?
  - How do the audit quantities (eps, eps1, eps0) map onto DP parameters?
  - Which budget defines the Round-2 oracle?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Proposed gym: `correlated_blindspot_bellman_sweep`.** Extend the exact `fractions.Fraction` Bellman adapter as follows.

- Add a shared-error parameter on false targets in two variants: a persistent latent atom (H1) and an iid-inflated rate (H2).
- Add an optional correlation between second grader and verifier (H4).
- Sweep the parameters at B=2 and B=3.
- Output the optimal first action, the exact regrets of the named policies, and the switch thresholds.

The discriminating signature is the two-accept likelihood on false targets: a plateau under H1 and a geometric decay under H2. Estimated cost is 1 compute unit and 0 verifier calls. That is an estimate, based on the 25 and 53 cached states of the current tables.

**Reproducing the current results.**

1. Run adapter `bayesian_uncertain_reliability_allocation` (schema `dg.srs01.gym_adapters.v2`) with the Section 2 spec at budgets 3 and 2.
2. Check the solver receipts: `ac6fff9b…6642` for B=3 and `48291099…af70c` for B=2.
3. Check the adapter receipts: `4694e96d…a651` and `3e748af9…a3d0`.
4. Check the observation hashes: `026af195…a76a` for Round 1 and `b5dd6095…c7e2` for Round 2.
5. Re-check `reports/dg_rpg_01/lean/GW-03_r3.lean` under Lean 4.35 and confirm ten theorems with empty axiom lists.
6. The Section 3 arithmetic can be checked by hand with exact fractions.

All gym outputs are flagged advisory-only and carry no empirical claim.

---

## Round-3 Deep Continuation Addendum

# Addendum: GW-03 UNRELIABLE SENSES, Round 3

## Status
- Round 1: exact Bellman solve at B=3, regret 0; shock `evaluator_correlated_error`.
- Round 2: deployed second-grader-only; oracle regret 3/16000 at B=3 (0 at B=2); no shock.
- No Lean kernel receipt exists for this world in either observation. The attached Lean file is unverified.
- The Round-2 revised beliefs and recipe arrived empty; this addendum works from the oracle payloads.

## Oracle values (exact)
| Policy | B=2 | B=3 |
|---|---|---|
| Optimal Bellman | 7/20 | 5603/16000 |
| Second-grader-only | 7/20 | 7/20 |
| Greedy myopic VOI | 7/20 | 7/20 |
| Calibrate-then-test | 17/160 | 9367/80000 |
| Always-test uncalibrated | 151/4000 | 557/8000 |
| Stop | 0 | 0 |

A hand reconstruction of the model reproduces all six distinct non-trivial values.

## The optimal budget-3 policy, explicitly
1. Test the target (cost 1).
2. If negative (probability 57/200): the grader is certified good and the odds against the claim are 17/2. Run two more tests and accept only on two positives. Branch value 1275/80000, against 1260/80000 for the audit.
3. If positive (probability 143/200): audit with the second grader and accept only if it is positive. Branch value 1337/4000.

Total: 28015/80000 = 5603/16000.

## Proposition (certified-negative switch)
With biased positive rate 1 and (1-b) > (1-a)^2, two certified tests strictly beat the audit after a negative first verdict if and only if

(b - a^2)/((1-b) - (1-a)^2) < rho < a^2/(1-a)^2, where rho = ((1-pi)/pi)(a/(1-a)).

At the spec, rho = 17/2 lies in (91/11, 289/9). The gain is G = q[(1-pi)a((1-b)-(1-a)^2) - pi(1-a)(b-a^2)] = 3/16000. This is oracle-confirmed at the spec only.

## Counterexamples
- **Budget stability fails.** The best first action is the audit at B=2 and the target test at B=3.
- **Myopic VOI fails.** Greedy has regret 3/16000 at B=3.
- **Order matters.** Cheap probe first, then branch, beats audit first.
- **Gold calibration is dominated at B=3.** It certifies the grader without moving the posterior on the target.
- **Theorem 1 is true and irrelevant at B=2.** Calibrate beats double-test (q = 1/2 < 200/263), but both lose to the audit.

## Fragility
- Audit-only regret is linear in b with slope -57/200 and vanishes at b* = 289/304, which is 1/1520 above nominal.
- The leakage audit reports shared-error excess 3/50 (observed 4/5, independent 37/50). That is about 91 times the break-even margin.
- If that inflation applied to b, audit-only regret would be 1383/80000. This mapping is hypothetical and assumes an unchanged branch structure.

## Predictions for the next oracle runs (B=3)
| b | Predicted audit-only regret | Predicted optimum |
|---|---|---|
| 24/25 | 0 | 9/25 |
| 289/304 | 0 (tie on negative branch) | 289/304 - 3/5 |
| 47/50 | 243/80000 | 27443/80000 |

## Next-stage protocol
Remaining resources: 1 compute unit, 2 verifier calls, 14 wall minutes.
1. Spend the compute unit on b = 24/25 at B=3. A nonzero audit-only regret refutes the general proposition.
2. Spend one verifier call on the Lean certificate; keep one in reserve.
3. Later, in order: biased positive rate below 1 (a negative no longer certifies), B=4, and a second grader with errors correlated to the first.

## Open items
- The adapter's D = 63/1000 was not re-derived; only the crossing q = 200/263 was.
- The L2 query bounds (8 and 37) are recorded as reported and not interpreted here.
