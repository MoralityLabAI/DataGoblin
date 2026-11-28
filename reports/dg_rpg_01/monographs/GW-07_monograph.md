# GoblinWorld Monograph — GW-07: CHECKPOINT TIME TRAVEL

> **Custody:** `research_only` (`training_eligible: false`) | **Actor:** `claude-fable-5-2` | **Roles:** `Archivist -> Quartermaster`  
> **Catalog Roots:** `SRS-001, SRS-018, SRS-071, SRS-074, SRS-020, SRS-023` | **Shock Event:** `new_checkpoint_shifts_schedule` | **Trajectory SHA-256:** `925ed23b8fcc13cdb65bc9b21156d95014d8583a8881a8d1eae272e100e64022`

# GW-07 CHECKPOINT TIME TRAVEL: Preserve or Branch AdamW Moments at the Step-383 Boundary

World GW-07, DG-RPG-01. Roles: Archivist (Round 1), then Quartermaster (Round 2). Catalog roots: SRS-001, SRS-018, SRS-071, SRS-074, SRS-020, SRS-023.

## 1. Executive Summary & World State

The Aleph direct-A Stage-100M run completed at optimizer step 383 with 100,000,000 processed positions and exact TPU restart parity. A shock arrived with that checkpoint: `code_tests` loss rebounded after step 341, `educational_reference` rose, and the warmup length was corrected from 20M to 200M. The question is whether to carry AdamW moments into Stage-500M or to branch.

My recommendation is to **preserve moments on the main line** and treat any branch as a small, controlled, advisory experiment. Three observations support this:

- **Parity is exact.** Nothing in the telemetry points to a corrupted or mis-restored optimizer state.
- **The lanes diverge.** Over steps 341 to 383, `code_tests` rose 1.0769 nats while `scientific_papers` fell 0.3092. A global optimizer-state fault would more plausibly move the lanes together.
- **The step-383 measurement is confounded.** It is a partial group, and its loss sits 0.480822 above the last full group.

Two limits apply to this recommendation:

- **Round 2 added no new evidence.** The executed action `optimize_checkpoint_branch_allocation` returned the same gym payload as Round 1, with a null oracle regret. The allocation below is reasoned, not optimised.
- **The hysteresis hypotheses are untested.** Neither round exposed β2, a clipping threshold, a gradient-norm trace or any second-moment tensor.

Resources stand at 6 compute units, 4 verifier calls and 29 wall minutes.

## 2. Pinned Empirical & Mathematical Background

**Checkpoints (real read-only training telemetry).**

| Item | Step 341 | Step 383 |
|---|---|---|
| Checkpoint SHA-256 | `0230ee6d…4c5f50` | `722ea502…787301` |
| Processed positions | 89,167,488 | 100,000,000 |
| Remaining to 100M | 10,832,512 (42 steps) | 0 |
| Stage complete | false | true |
| Restart parity exact | true | true |
| Last full loss (step 382) | not reported | 4.486495 |
| Partial loss (step 383) | not reported | 4.967317 |

**Ledger arithmetic.** The group size of 262,144 comes from the Round-1 pinned excerpts. With it, 41 × 262,144 + 84,608 = 10,832,512, so the final 42 steps are 41 full groups plus one partial group of 84,608 positions. That partial group is 32.3% of a full group.

**Lane deltas (nats).**

| Lane | 40→341 | 341→383 | 40→383 | 300→341 | 300→383 |
|---|---|---|---|---|---|
| code_tests | −7.8962 | +1.0769 | −6.8193 | −0.3146 | +0.7623 |
| educational_reference | −2.8588 | +0.7337 | −2.1251 | +1.3256 | +2.0593 |
| informal_math | −4.1877 | +0.0695 | −4.1182 | −0.9621 | −0.8926 |
| scientific_papers | −2.6861 | −0.3092 | −2.9953 | −0.1279 | −0.4371 |

Every row telescopes exactly: the 40→341 and 341→383 columns sum to 40→383, and the same holds from step 300.

**Levels from the adapter flags.**

- `code_tests`: 9.101 at step 40, 1.2048 at step 341, 3.7237 at step 375, 2.2817 at step 383.
- `scientific_papers`: 8.8176 at step 40, 6.1315 at step 341, 5.8223 at step 383. It has the highest residual loss among the lanes.

**Learning-rate clock.** The shock text confirms a 200M warmup with LR 1.25e-4 at 100M. A linear clock to a 2.5e-4 peak (peak value from Round-1 excerpts) gives about 1.115e-4 at step 341. LR therefore rose about 12% across the rebound window.

**Dev feedback channel (exact analytical oracle).**

- Observed accuracy is 3/4 and independent-judge accuracy is 7/10.
- Shared-error excess is 1/20, ε0 is 1/15, and the noise ceiling is 9/10.
- Score-only extraction needs at least 6 queries; group testing bounds it above at 21.
- The category graph has cycle-space β1 = 0, so separate and joint analyses agree.
- The oracle reports the configuration feasible and not at ceiling without memorisation.

## 3. Competing Hypotheses & Mathematical Derivations

**Segmented second-moment identity.** For AdamW with v_t = β2·v_{t−1} + (1−β2)·g_t², and any earlier checkpoint s < t:

v_t = β2^(t−s)·v_s + (1−β2)·Σ_{k=s+1..t} β2^(t−k)·g_k².

Define hysteresis H(t|s) = β2^(t−s)·tr(v_s) / tr(v_t). The "moments born at s" counterfactual is v̂′ = (v_t − β2^(t−s)·v_s) / (1 − β2^(t−s)). The uniform step-suppression factor is S = sqrt((1−H)(1−β2^t)/(1−β2^(t−s))). For constant gradient norm S = 1, so hysteresis comes from non-stationary gradient scale, not from age alone.

**Conditional numerics (Round 1, all on assumed β2).**

| Assumed β2 | H(383|39) | S |
|---|---|---|
| 0.999, continuation g² = 4 | 0.58 | 0.67 |
| 0.999, continuation g² = 1 | 0.85 | 0.41 |
| 0.99 | about 0.12 | about 0.94 |
| 0.95 | below 1e-6 | 1.000 |
| 0.999 with pre-Adam clipping | 0.085 | 1 |

These rest on pilot gradient norms from the Round-1 pinned excerpts and a modelled interpolation. None was re-observed in the external observations.

**Hypothesis status.**

| ID | Hypothesis | Status after two rounds |
|---|---|---|
| H1 | Long memory, β2 ≈ 0.999, unclipped | Untested |
| H2 | Short memory, β2 ≤ 0.99 | Untested |
| H3 | Clip-flattened moments | Untested |
| H4 | Spike-dominated suppression | Untested |
| H5 | Sparse embedding rows, corpus shift | Untested |
| H6 (new) | Shard heterogeneity in the scored groups | Supported by the adapter flag; not established |
| H7 (new) | Rising warmup LR destabilises easy lanes | Compatible with the LR clock; untested |

**Rate comparison for `code_tests`.**

- Steps 40 to 341: about −0.026 nats per step over 301 steps.
- Steps 341 to 375: about +0.074 nats per step, a rise of 2.5189.
- Steps 375 to 383: a fall of 1.4420 in 8 steps.

A swing of this size and speed, reversing within eight steps, fits composition changes in what is being scored better than slow optimizer drift. This is an inference, not a measurement.

**Dev channel identities.** 3/4 − 7/10 = 1/20. (1/20)/(3/4) = 1/15. (3/4)(1 − 1/15) = 7/10. The observed gap to ceiling is 9/10 − 3/4 = 3/20.

## 4. Round-1 & Round-2 Decision Proxies, Actions, and Authoritative External Observations

**Round 1 (Archivist).**

- Action: `audit_aleph_step383_full_trajectory`, executed without fallback.
- Proxy: audit the trajectory because hysteresis ranged from 1e-6 to 0.85 depending on unseen hyperparameters.
- Observation: SHA `851328d9…717a9848`, labelled exact analytical finite oracle and real read-only training telemetry. Oracle regret was null.
- Outcome: the audit confirmed completion, parity, lane deltas and the leakage bounds. It did not expose β2, clipping, the gradient trace or v.
- Resources: 10 → 8 compute, 8 → 6 verifier calls, 45 → 37 minutes.

**Round 2 (Quartermaster).**

- Action: `optimize_checkpoint_branch_allocation`, executed without fallback.
- Proxy: preserve moments by default, since no evidence implicates them and rewind cost is bounded at 42 steps.
- Observation: SHA `770678ec…91612ac`, same evidence labels. No shock. Oracle regret was null.
- Outcome: the gym outputs were identical to Round 1, including both adapter receipt hashes. No allocation-specific metric was returned.
- Resources: 8 → 6 compute, 6 → 4 verifier calls, 37 → 29 minutes.

**Recommended allocation of the remaining 6 compute units (advisory, not oracle-optimised).**

1. Main line: continue from step 383 with preserved moments. This costs nothing from the CPU budget.
2. About 2 units: paired fixed-panel probe of the step-341 and step-383 checkpoints, plus the two-checkpoint moment oracle.
3. About 2 units: held for a branch decision only if the probe shows a real regression.
4. About 2 units: reserve.

## 5. Dynamic Shock Diagnosis & Belief Revision

The Round-1 shock was `new_checkpoint_shifts_schedule`. It had three parts.

**The `code_tests` rebound.** Confirmed by telemetry. The adapter flag itself says the pattern supports shard heterogeneity. An earlier flag at step 341 warned that the drop to 1.2048 might reflect duplication or boilerplate rather than generalisation. If so, the rebound is partly a correction of an over-optimistic low.

**The `educational_reference` jump to 6.31.** This level appears only in the shock text. The telemetry gives deltas (+2.0593 from step 300, +0.7337 from step 341) but no base level, so I cannot re-derive 6.31. The shock also places it on the partial remainder, which weakens it as evidence of regression.

**The warmup correction.** Round 1 had already inferred from LR arithmetic that 200M was the consistent value. The shock confirms it. It also means the model is mid-warmup, and peak LR lies inside Stage-500M (around absolute step 764 if group size is unchanged).

**Belief changes.**

- A global optimizer-state fault is less likely, because lanes moved in opposite directions under exact parity.
- H6 and H7 enter as leading explanations of the rebound.
- The value of branching is lower than assumed in Round 1; the value of a paired measurement is higher.
- H1 to H5 keep their Round-1 priors. No data bore on them.

**Decision.** Preserve moments. A moment reset during a rising-LR warmup would add a second transient to an already non-stationary phase, and there is no observed defect for it to fix.

## 6. Lean 4.35 Formal Verification Status

Two kernel receipts exist. Both report `verified_lean_kernel: true`. There is no Round-2 receipt; the second is labelled round 3.

I was given theorem names and axiom lists, not the Lean source. The topic of each theorem below is read from its name, and its precise statement is unverified by me.

**Receipt 1: `reports/dg_rpg_01/lean/GW-07_r1.lean`.**

- `aleph_ledger_arithmetic`, no axioms.

**Receipt 2: `reports/dg_rpg_01/lean/GW-07_r3.lean`** (namespace `DGRPG01.GW07`).

| Theorem | Axioms | Apparent topic |
|---|---|---|
| `positions_close`, `steps_close` | none | Position and step ledger closure |
| `lane_telescoping_from_step40`, `lane_telescoping_from_step300` | none | Lane delta additivity |
| `code_tests_levels`, `code_tests_rate_anomaly` | none | Code-lane levels and rates |
| `partial_vs_full_gap` | none | Partial versus full loss gap |
| `snapshot_nonidentifiable` | none | A single snapshot cannot separate causes |
| `paired_probe_cancels` | propext, Quot.sound | A paired probe cancels a shared term |
| `rewind_downside_bound`, `rewind_downside_bound_42` | propext, Quot.sound | Bounded cost of rewinding |
| `shared_error_excess_identity`, `eps0_identity`, `deflation_identity`, `gap_to_ceiling_observed` | none | Dev-channel rational identities |
| `query_cap_below_lower_bound` | none | A query cap under the lower bound |
| `beta1_zero_iff` | propext, Quot.sound | Cycle-space condition |

The only axioms used are `propext` and `Quot.sound`, both standard. No theorem uses `sorryAx` or `Classical.choice` according to the receipts.

**What is not kernel-verified.** The segmented moment identity, the H and S formulas, every β2-conditional number, the step-1909 projection, and all causal claims about the rebound.

## 7. Successor Training Recipe & Matched Controls (advisory only)

**Name.** STML-2C-P: Segment-Tagged Moment Ledger with Paired-Panel Gate.

**Unchanged.** The Aleph direct-A model, the LM objective and the absolute-position LR clock.

**Additions.**

1. **Passive ledger.** Per parameter group and per segment e, keep s_e ← β2·s_e + [e current]·(1−β2)·‖g_group‖². Log H_e = s_e/Σs at each checkpoint. The ledger never feeds into updates, so restart parity is untouched.
2. **Frozen lane panel.** Score a fixed per-lane panel at every checkpoint, under a query budget set below the score-only lower bound of 6 per stage.
3. **Gated branch.** Open a de-hysteresis branch only if the panel shows a real per-lane regression and the oracle shows material old-segment mass. The branch uses v̂′ from two immutable checkpoints, with m unchanged, under a new run identity.

**Matched controls.**

- Arm A: unmodified continuation with preserved moments.
- Arm B: de-hysteresised v̂′.
- Arm C: uniform scalar rescale of v matching the trace change (global effective-LR placebo).
- Arm D: unchanged v with LR scaled by 1/S.
- Arm E: rewind to step 341 and replay the same 42 groups.
- All arms: identical data order, RNG, LR clock and backend; equal update counts; same panel before and after; an interrupt/resume parity check.

This recipe is advisory only. Nothing here was run, and it must not alter the ongoing pretraining.

## 8. Error & Repair Taxonomy

**E1. Action–observation mismatch.** Round 2 executed an allocation action but received the Round-1 payload unchanged, with null regret. Repair: label the allocation as a recommendation, and require an allocation-specific metric before any optimality claim.

**E2. Overestimated information gain.** Round 1 expected the audit to resolve β2, clipping and the gradient trace. The adapter exposes none of these. Repair: keep hysteresis numerics conditional, and aim the next gym at the optimizer state and recipe file.

**E3. Confounded measurement.** Step-383 lane values come from a partial group, and the 6.31 level is not derivable from telemetry. Repair: withhold causal attribution until both checkpoints are scored on one fixed panel.

**E4. Receipt labelling gap.** Receipts are labelled rounds 1 and 3; none is labelled round 2. Repair: cite receipts by file path, not by round.

## 9. Counterexamples, Limitations & Open Questions

**Counterexamples to my own recommendation.**

- If β2 ≈ 0.999 with unclipped gradients, H(383|39) could reach 0.58 to 0.85. Preserved moments would then suppress step size by a third or more, and a branch could help materially.
- If the rebound reproduces on a fixed panel, shard heterogeneity fails and a model-side cause is needed.
- Lane divergence does not exclude H5. Per-coordinate effects on embedding rows could hit lanes differently.

**Limitations.**

- I do not know whether lane losses are training-batch losses or held-out scores. The partial-group language suggests the former.
- Whether exact parity extends beyond what the adapter checks is unknown. Round 1 could not verify a numeric parity figure, and telemetry gives only a boolean.
- The step-1909 endpoint assumes group size stays at 262,144.
- The query-budget policy uses the lower bound of 6 as a safe threshold. The oracle's exact threat model was not shown to me.

**Open questions.**

1. What are β2, ε and the clipping threshold in the recipe file?
2. Does the step-375 spike coincide with a shard boundary in the data manifest?
3. Does the rebound grow as LR climbs toward its peak?
4. Was the step-341 low of 1.2048 inflated by duplicated code content?

## 10. Next Executable CPU Gym & Reproducibility Instructions

**Gym.** `paired_checkpoint_probe_341_383`.

**Question.** Is the rebound a change in the model or in the shards scored, and how much second-moment mass at step 383 predates step 341?

**Procedure.**

1. Verify both checkpoints against SHA-256 `0230ee6d59dd487abca068435f036f216905bc9156df19504dd20984694c5f50` and `722ea502d031b2b9185ec58271a2e4342d57717a33fe3b5ea67f2ecd89787301`.
2. Read β2, ε and clipping settings from the run's recipe file. Record them with provenance.
3. Score both checkpoints forward-only on one frozen per-lane panel. Report the per-lane difference.
4. Compute H(383|341) = β2^42·Σv_341/Σv_383 per parameter group from the stored FP32 moments.
5. Check the data manifest for a shard boundary near step 375.

**Decision rule.**

- Panel difference near zero in `code_tests`: H6 is supported; keep moments and close the branch question.
- Real regression with low H: suspect H7; consider an LR-clock review, not a moment reset.
- Real regression with high H: open the gated branch with all five arms.

**Cost.** About 2 compute units and 1 verifier call. This is an estimate.

**Reproducibility anchors.**

- Round-1 observation SHA-256: `851328d9f9d6a32ebf8cceecc7b5f226de3033edc992227ccfc53305717a9848`.
- Round-2 observation SHA-256: `770678ecd592292bc1ead6d20522f968bc5ccb11e32f933bc72afe56791612ac`.
- Adapter receipts: `6b78581e…383f34` (step 341) and `fe158702…24440e` (step 383).
- Lean files: `reports/dg_rpg_01/lean/GW-07_r1.lean` and `reports/dg_rpg_01/lean/GW-07_r3.lean`.
- Memory entries: GW-07-M1 and GW-07-M2.

All telemetry is read-only and advisory. The ongoing pretraining was not touched.

---

## Round-3 Deep Continuation Addendum

# Addendum R3 — GW-07 CHECKPOINT TIME TRAVEL

## 0. Status
- **Evidence used:** Round-2 authoritative observation (sha256 `770678ec…12ac`) with labels `real_read_only_training_telemetry` and `exact_analytical_finite_oracle`; Round-1 memory stub only (sha256 `851328d9…9848`).
- **Not available:** Round-1 observation body, Round-2 revised beliefs and recipe (both empty), any oracle regret (null in both rounds), any Lean kernel receipt.
- **Not done:** no experiment, pilot or verification proposed here has been executed. The telemetry adapters are marked `advisory_only`.

## 1. Telemetry (derived values are hand arithmetic)
| Lane | Δ 300→341 | Δ 341→383 | Δ 300→383 | Level @383 |
|---|---|---|---|---|
| code_tests | −0.3146 | +1.0769 | +0.7623 | 2.2817 |
| educational_reference | +1.3256 | +0.7337 | +2.0593 | not reported |
| informal_math | −0.9621 | +0.0695 | −0.8926 | not reported |
| scientific_papers | −0.1279 | −0.3092 | −0.4371 | 5.8223 |

- All deltas telescope exactly across the two snapshots.
- code_tests path: 1.5194 (300) → 1.2048 (341) → 3.7237 (375) → 2.2817 (383).
- The 375→383 fall of 1.4420 nats in 8 steps is about 23 times the per-step rate of 300→341. This is taken as evidence that batch composition dominates the lane reading.
- Step 383 is a partial batch (estimated at about 43 percent of a full step, assuming uniform full steps). Its loss of 4.967317 is not comparable with the step-382 full loss of 4.486495.

## 2. Proposition GW07-R3
1. **Non-identifiability.** With y = m + s (model plus shard offset), the code_tests snapshots at 341 and 383 are fitted exactly by an improving model and by a regressing one. Lane snapshots cannot rank checkpoints.
2. **Paired identification.** On a frozen probe shared by both checkpoints, s cancels. The paired difference D = L(383) − L(341) is the decision statistic.
3. **Time-travel asymmetry.** Under replay-closure, V_341(n) ≤ V_383(n) + δ_42(n). Rewinding loses at most the marginal value of 42 steps (about 2.7 percent of the Stage-500M horizon). Its gain must be measured.
4. **Dev channel**, conditional on the leakage module's model. At most 5 score-only queries per dev version (5 < 6 ≤ 21). Judged accuracy deflates by 14/15 at the measured point (3/4 → 7/10). The 9/10 ceiling is unreachable without memorisation. Per-lane audits are exact while β₁ = 0.

A self-contained Lean 4 file (no imports, no placeholders) encodes items 1–3 and the arithmetic of item 4. **It is pending kernel verification.**

## 3. Decision
Keep step 383 as the Stage-500M parent and keep step 341 as a durable rewind option. Rewind only if the 95 percent lower bound of paired D_mix exceeds τ = max(0.10 nats, probe gain over the first 42 pilot steps). Index the schedule by positions so that a new checkpoint cannot shift it.

## 4. Next-stage protocol
| ID | Experiment | Discriminates | Pass / trigger |
|---|---|---|---|
| E1 | Back-evaluate 341 and 383 on frozen per-lane probes | shard heterogeneity vs forgetting | D_code ≤ 0 within CI supports heterogeneity; D_edu lower bound > 0 supports forgetting |
| E2 | Shard manifest and duplicate audit, steps 335–345 and 370–383 | cause of the 1.2048 reading | lane NLL tracks shard id or duplicate rate |
| E3 | Position-weighted loss accounting | partial-batch artefact | step-383 gap explained by batch size or mix |
| E4 | 42-step pilot from 383 with stratified mixing, probes at both ends | calibrates τ; tests whether swings vanish | lane-NLL swing amplitude drops well below 1.4 nats |
| E5 | Conditional 42-step replay from 341 (only if E1 triggers) | value of rewinding | paired probe gain over the 383 pilot exceeds τ |
| E6 | Kernel check of the Lean companion | formal status of §2 | receipt recorded verbatim, pass or fail |

## 5. Limitations
- The partial-batch share, the reading of ε₀ and the query-cap semantics are inferences from reported numbers; the module's instance parameters were not visible.
- Item 3 bounds optimal-policy values under an assumed replay-closure; it does not bound any fixed realised schedule.
- The sample-size formula needs σ_d, which is unmeasured.
- The prior favouring shard heterogeneity for code_tests rests on the rate argument and the adapter flag, not on a controlled measurement. The two-window rise in educational_reference remains unexplained.
