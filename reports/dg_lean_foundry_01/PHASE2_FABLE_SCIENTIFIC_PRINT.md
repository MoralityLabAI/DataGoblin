# DG-LEAN-01 Phase 2: Coprime-Depth Recurrence for Lean 4 Proof Transformers (pre-registration print)

Status: design and frozen forecast only. No model in this print has been trained. Every number below is a cited prior observation, an arithmetic consequence of the corpus inventory, a design estimate, or a forecast, and is labelled as such. Custody: research_only; this print is not training data.

## Abstract

Prior local evidence gives no reason to presuppose that recurrence helps. Flat-S matched or beat two-clock HRM-S on test_mirror (65.3 ± 18.3 vs 46.3 ± 17.5 at b1, three seeds), the sign of HRM minus flat flipped with model size, and every learned model saturated the original depth, family and dependency holdouts through local structural cues. RLT feedback has no established benefit over direct or damped feedback. The one untested positive lead is the GW-01 corollary that training at coprime mixed depths identifies the one-step operator without step labels.

I select the registered arm `coprime` as primary. It differs from the registered arm `reread` in exactly one field (mixed: true vs false), so the contrast is a single-factor test. I argue below that the GW-01 alias algebra applies only when the target depends on the loop index. Lean tactic ranking has a loop-invariant label, so mixed depth there trains a readout-stable absorbing set rather than disambiguating roots of unity. The two readings make different predictions for the fixed-depth control at K = 8, and the experiment separates them.

I expect a small effect relative to the roughly 18-point seed standard deviation and say so in the frozen numbers. All forecasts are for offline tactic ranking unless marked as kernel-verified closure. Pool misses are scored separately from ranking errors.

## Mathematical Foundations & Equations

**Recurrent cell.** With immutable packet encoding c, typed slots z_k and reread operator Read:

- u_{k+1} = F_θ(z_k, Read(c, z_k))
- z_{k+1} = z_k + η_k (u_{k+1} − z_k)
- Direct feedback: η_k = 1. RLT: η_k = 1/(K − k), zero-based, so η_{K−1} = 1. An RLT trajectory must be recomputed for each K and is never a prefix of a longer one.

**Scoring.** For candidate pool C(x) with candidate encodings c_a and readout g:

- s_a = c_a^T B g(z_K), p(a | x) = exp(s_a) / Σ_{a' ∈ C(x)} exp(s_{a'})

**Regime A: loop-indexed targets (GW-01).** If the target at depth K is R^K z and a tied linear W is trained only at depth T, then W^T = R^T gives W = R·Rot(2πj/T), j ∈ {0, …, T−1}. Alias j is detected at test depth K iff T ∤ jK, and all aliases are detected iff gcd(K, T) = 1. Training at T1, T2 with gcd(T1, T2) = 1 forces j = 0. This is a hand derivation, not kernel-verified, and it is untested on any neural model.

**Regime B: loop-invariant targets (this pilot).** A Lean tactic label y(x) does not depend on K. Mixed-depth training demands, with readout π:

- π(F^{T1}(z_0(x))) = π(F^{T2}(z_0(x))) = y(x)

This is not the GW-06 D1 obstruction. D1 needs F = M and F∘F = M on the state, which forces M² = M. Here the constraint is on π∘F^T, and it is satisfiable whenever there is a set A_y ⊆ π^{-1}(y) with F(A_y) ⊆ A_y that is reachable in min(T1, T2) loops. Mixed depth therefore selects for absorbing, readout-stable dynamics. It is an anytime-convergence regulariser, not an alias filter.

**Radius constraint (AF-17).** Let r(x) be the dependency radius of the decision and h the hops per loop (nominally h ≤ B = 2 blocks per visit). A correct readout at loop T needs T ≥ ⌈r(x)/h⌉. If a fraction p_short of mixed-depth draws falls below this bound, the loss has a floor:

- L ≥ p_short · H(y | information reachable in T loops)

This is the Regime-B analogue of the GW-06 D3 cross-entropy floor. With T ∈ {3, 4} and h = 2, the nominal reach is 6 and 8 hops. The scaling report describes training proofs of depth 2 to 6, so T = 3 sits exactly at the boundary.

**Forward error and gradient coherence (GW-01, unverified).**

- e_k ≤ ε (1 − L^k)/(1 − L); all-depth correctness needs L < 1 on the code tangent space.
- κ = ‖Σ_t g_t‖² / Σ_t ‖g_t‖² ∈ [0, K]; tying accelerates descent iff κ > 1. κ has never been measured and is logged in this pilot.

**Pool miss versus ranking error.** Let W(x) be the set of kernel-accepted progress tactics at state x.

- Coverage: κ_pool = P(W(x) ∩ C(x) ≠ ∅). This is model-independent and measurable before training.
- Conditional rank accuracy: ρ = P(argmax_a s_a ∈ W(x) | covered).
- Per-state success q = κ_pool · ρ. Greedy closure of a d-step proof under independence is about q^d, so q = 0.95 gives 0.66 at d = 8. This is why mirror_deep is sensitive and shallow splits are not.
- Offline top-1 against one reference tactic undercounts ρ when several tactics are valid, and says nothing about closure.

Prior evidence shows pool misses can dominate. In the PR #4 replay of 588 certified goals, automation@8 closed 307, and the archived menu held witnesses for only 20 of the 281 misses (ceiling 327/588 = 55.6%). So 261 of 281 misses (92.9%) were unreachable by any ranker. That archive is evaluation-only and is not used here.

**Continuation-sufficient memory (GW-04).** A memory φ is value-sufficient iff φ(h) = φ(h') implies equal Q* rows (Theorem A), and its regret is the Jensen gap Reg(φ) = E[max_a Q*] − E_{z,c}[max_a E[Q* | z, c]] (Theorem C). For proof search this means slots must be keyed by which hypotheses a partial derivation depends on, not only by a belief that the goal is closable. Mirror decoys are exactly the case where two histories share a posterior and differ in provenance.

## Proposed Novel Architectures & Parameter Accounting

**Primary: `coprime`** (arch slot, direct feedback, loops 4, mixed depth, reread, tied, aux 0).

Assumption to verify before launch: the gym config exposes only mixed: true, not the depth set. The arm is only meaningful if the sampled set contains a coprime pair with max 4, which means {3, 4}. If the gym samples {2, 4}, the arm name is wrong and I withdraw the forecast.

**Proposed pilot instantiation (my design estimate; the gym must report its own measured counts).** Width d = 192, 4 heads, FFN 4d, vocabulary 8,192, context L = 512 lexical positions, S = 16 typed slots, 12 role IDs, B = 2 shared recurrent blocks, 2 lexical encoder blocks executed once. L = 512 is chosen because mean tokens per row are 387 (lcgrt_v1), 530 (lcgrt_mirror), 400 (mathlib) and 1,324 (bpd_lg02). Truncation rate per source must be reported, since truncating mirror rows would delete the decoy structure.

| Component | Formula | Parameters |
|---|---|---:|
| Token embedding | 8,192 × 192 | 1,572,864 |
| Positional embedding | 512 × 192 | 98,304 |
| Slot + role embeddings | (16 + 12) × 192 | 5,376 |
| Lexical encoder, 2 blocks | 2 × (4d² + 4d + 8d² + 5d + 4d) | 889,728 |
| Recurrent blocks, 2 shared | 2 × 593,472 | 1,186,944 |
| Bilinear scorer + final norm | d² + d + 2d | 37,440 |
| **Total, `coprime` / `reread` / `tied` / `flat`** | | **3,790,656** |
| Value head (aux arms only) | d² + d + d + 1 | +37,249 |
| `untied` (8 unique recurrent blocks) | +6 × 593,472 | 7,351,488 |

One recurrent block is self-attention (148,224), cross-attention to context (148,224), FFN (295,872) and three layer norms (1,152), totalling 593,472.

**Executed block visits and estimated compute per decision** (multiply-accumulates, MAC; FLOPs ≈ 2 × MAC; forward pass; candidate pool assumed 16 × 16 tokens):

| Quantity | MAC |
|---|---:|
| Lexical read, 512 positions × 2 blocks | 654,311,424 |
| Candidate encoding | 229,638,144 |
| Context key/value projection, cached once per tied block | 75,497,472 |
| Each additional loop (2 block visits × 16 slots) | 23,003,136 |

| Arm / loops | Recurrent block visits | Total MAC | ≈ GFLOP |
|---|---:|---:|---:|
| K = 1 (`flat`) | 2 | 982.4 M | 1.96 |
| K = 4 (`reread`, `coprime` at T = 4) | 8 | 1,051.5 M | 2.10 |
| K = 8 (inference sweep) | 16 | 1,143.5 M | 2.29 |
| `untied`, K = 4 (no key/value cache) | 8 | 1,277.9 M | 2.56 |

Three consequences follow.

1. Recurrence is about 8.8% of forward compute at K = 4. Loops are nearly free relative to the lexical read, so flat versus looped is close to FLOP-matched by construction (7% apart).
2. `coprime` at mean T = 3.5 executes 7 block visits per example against 8 for `reread`. The example schedule is matched but block visits are not. Both must be reported.
3. `untied` costs about 22% more FLOPs and 1.94 times the unique parameters. It is a capacity control, not a matched one.

**RAM and wall time (estimates, to be replaced by measurements).** Parameters plus Adam state are about 45 MB. Peak training RAM at batch 64 is estimated under 3 GB. Training costs roughly 6.3 GFLOP per example. At 2,000 steps × batch 64 = 128,000 examples I estimate 2 to 8 CPU-hours per arm-seed. Seven arms × 3 seeds is 21 runs. 0 GB GPU VRAM.

**Secondary architectures.**

- `value_aux` against `shuffled_aux`: same arch, same aux weight 0.25, same mixed and reread settings. This separates auxiliary label content from auxiliary loss mass (GW-06 H2), with `coprime` as the aux = 0 point.
- `cont_sufficient`: tests the GW-04 claim that provenance-keyed memory is required on mirror decoys.
- `typed_workspace`: tests whether PPT role-masked slots add anything over untyped slots at equal loops.

I deprioritise `answer_rlt`, `dual_clock_hrm`, `hier_trm_ldt`, `plastic_memory`, `learned_halt` and `adaptive_alloc`. The first three have prior null or mixed evidence. The last three change more than one memory object or clock at once and cannot be interpreted before the single-clock baseline is characterised.

## Learning Objectives & Loss Compatibility

**Primary objective.** L = E_x E_{T ~ U{3,4}} [ −log p_T(y(x) | x) ], on covered states only. Uncovered states are counted in κ_pool and excluded from the ranking loss rather than trained toward a wrong in-pool tactic.

**Rules adopted from the reviewed evidence.**

- Never apply the final label at intermediate visits of one trajectory. Repeated-terminal supervision collapsed in the GW-06 toy (ID accuracy 0.0859 at weight 1.5). Mixed depth is different: each example gets one terminal loss at its sampled T.
- Auxiliary targets must be content-bearing and controlled by a shuffled twin. In the toy, exact step labels were harmless and shuffled ones destructive at equal weight.
- Loop count T is sampled independently of proof depth and never fed as an input, to prevent clock leakage (GW-01 H3).
- Verdicts, reference tactics and certificate receipts stay outside predecision features.
- Censored outcomes (timeout, server failure, out of budget) are never negative labels.

**What the toy results do not license.** Terminal-only supervision reached 1.0 in the 2D rotation toy, so step labels were not necessary there. The adapter's stated scope is gradient directionality in a synthetic linear system. Nothing about transformers on Lean follows from it.

## Custom Lean Curriculum for Reusable Algorithms

**Inventory arithmetic.** 396,896 rows across 70,857 roots (5.6 rows per root), 336,848 in train (84.9%). 170.06 M example tokens against 20.37 M unique statement tokens gives 8.35-fold reuse of statements. Synthetic sources are 92.2% of rows and 92.5% of tokens; Mathlib is 7.7% of rows. Zero alpha-structural cross-split train roots. A source × split table was not supplied; I need it before fixing mixture weights.

**What each source can teach.**

| Source | Rows | Reusable algorithm | Abstraction it should induce | Known shortcut |
|---|---:|---|---|---|
| lcgrt_v1 | 256,271 | Iterative frontier propagation over Horn chains: frontier ← frontier ∪ {q : p → q, p ∈ frontier} | A loop invariant held in slots and advanced by one application of F | Local structural cues solve depth 7 to 12 with 8 hops |
| lcgrt_mirror | 109,571 | Backward liveness check: reject chains with dead leaves | Provenance of each derived fact (GW-04 Theorem B) | None known; the only split where methods differed |
| mathlib_full_v419 | 30,670 | Premise selection and rewriting in natural proofs | Type-class and lemma-name regularities | Lexical memorisation of lemma names |
| bpd_lg02_v1 | 384 | Same dependency chain under exact, rw, rcases, induction | Tactic-surface invariance; refutation by countermodel | A BFS or union-find oracle scores 100% |

**Stages (identical schedule for every arm).**

1. **Operator stage, steps 0 to 400.** lcgrt_v1 depth 2 to 3 only. Goal: learn one frontier step. Binder alpha-renaming augmentation, since the structural digest ignores names.
2. **Composition stage, steps 400 to 1,000.** lcgrt_v1 depth 2 to 6. The same F must now be reused across loops.
3. **Liveness stage, steps 1,000 to 1,600.** Interleave train-split mirror rows. Forward propagation alone now fails; the model must ground leaves.
4. **Naturalisation stage, steps 1,600 to 2,000.** Square-root-tempered mixture p_s ∝ n_s^0.5: lcgrt_v1 50.0%, lcgrt_mirror 32.7%, mathlib 17.3%.

bpd_lg02 is excluded from training. Its 256 train rows would be repeated about nine times at any useful weight. It serves as a fourth-family-held-out diagnostic with host labels kept private.

**How to tell an algorithm from a shortcut.** If the model propagates a frontier, accuracy on proofs of depth d should rise once K ≥ d/h and not before. I call this the radius-tracking index: the correlation, across (d, K) cells, between accuracy and the indicator K ≥ ⌈d/2⌉. A cue-driven model shows accuracy that is flat in K at every d. A linear probe for the hop-k frontier set from slots at visit k gives a second, independent check.

## Expected Learning Dynamics & Failure Modes

- **Early plateau at cue level.** I expect fast gains on lcgrt_v1 from local cues within stage 1 and a visible drop when mirror rows enter at stage 3.
- **Boundary floor.** Depth-6 examples sampled at T = 3 sit at the nominal reach limit. If h < 2 in practice, `coprime` trains with an irreducible loss on those draws and may underperform `reread` at K = 4.
- **Over-iteration drift.** HRM-S lost 9.7 points on test_mirror going from T = 8 to T = 16. Without contraction onto an absorbing set, extra loops convert correct answers to wrong ones. Mixed depth should reduce this; it is the main mechanism by which `coprime` could win.
- **Seed dominance.** Seed standard deviation near 18 points can swamp any arm effect at three seeds.
- **Pool-limited ceiling on Mathlib.** If coverage is low, ranking improvements are invisible in closure.
- **Truncation artefacts** on mirror and bpd rows at L = 512.

## Experimental Design & Falsifiable Hypotheses

**Competing hypotheses.**

- **H-A, alias identification.** GW-01 Regime A transfers. The fixed-depth control shows a comb: correct at K ∈ {4, 8}, degraded at K ∈ {1, 3, 5}, intermediate at K ∈ {2, 6}. `coprime` removes the comb.
- **H-B, absorbing-set regularisation.** Regime B holds. No comb. `coprime` degrades more slowly for K > 4 and has fewer correct-to-wrong transitions.
- **H-C, cue dominance.** Loop count beyond 2 does not matter on original holdouts for any arm; `mlp_bag` is competitive there.
- **H-D, capacity dominance.** `untied` wins at trained depth on mirror splits.
- **H-E, null.** `coprime` and `reread` are indistinguishable within seed noise everywhere.

My prior: H-B 0.40, H-E 0.35, H-C true as a side fact 0.75, H-D 0.35, H-A 0.10. H-C and H-D are not exclusive of the others.

**Protocol.** Three paired seeds (17, 29, 43), identical initialisation and example order within seed, final checkpoint only, no selection on any test split. Development is the only split used for curves. Inference loop sweep K ∈ {1, 2, 3, 4, 5, 6, 8} on every arm. Report theorem-level paired bootstrap within seed and across-seed mean and standard deviation separately.

**Power.** If the paired-difference standard deviation is 12 points, three seeds give a t-statistic near 1.4 for a 10-point effect. This pilot is directional. A confirmatory claim needs at least five seeds.

**Metric separation.** Offline: κ_pool, ρ, top-1 against reference, by split and K. Live: kernel-verified closure at b1 and b2 with axiom audit, on a fixed subsample, reported in its own table. Offline numbers are never relabelled as closure.