# DG-LEAN-01 Phase 5: Revised Monograph After Independent Results

Scope: every number below comes from the supplied receipts (36/36 training cells, 18 arms x 2 seeds; 3-seed aggregates for 10 arms; Lean 4.19.0 kernel receipts on 12 roots x 3 splits, budget 48, lean_exe_sha256 f59b0c51...). I claim no theorem and no metric beyond them. Anything I derive rather than read is marked (derived) or (inferred).

## Executive Diagnosis

1. **The pilot is a null result for every architectural hypothesis I registered.** All 18 arms score 69.9-71.8% dev top-1 at depth 4. On test_mirror_deep at K=4 the ten 3-seed arms span 71.4-73.7%. Per-seed paired contrasts are multiples of 1/128, so each evaluation appears to use about 128 states per seed (inferred). Every contrast is a difference of 0-5 examples.
2. **Mixed (coprime) depth showed no benefit.** Coprime minus reread on mirror_deep averages -0.44 points over K in {5,6,8}. My frozen falsifier (mean at or below 0) is triggered.
3. **Both of my mechanistic stories failed.** H-B (absorbing-set drift) predicted reread correct-to-wrong of 18% from K=4 to K=8; observed 1.04%, identical to coprime. H-A (alias comb) is also unsupported: reread comb is +0.52 points.
4. **Recurrence is not an active ingredient here.** flat and mlp_bag both score 72.40% on mirror_deep against coprime 72.92%. mlp_bag matches or beats the recurrent arms on dev (71.48%) with about 574x fewer estimated training FLOPs than coprime (1.92e8 vs 1.10e11) and 2.94 s vs 27.52 s wall.
5. **The mirror splits did not remove cue shortcuts.** A bag model reaches recurrent-arm accuracy on mirror_id and mirror_deep. I predicted flat at 28% on mirror_deep; it scored 72.4%.
6. **Kernel-verified search: neural rankers are dominated by symbolic Horn BFS.** symbolic_horn_bfs closes 12/12 on all three receipted splits with zero failed tactics. Neural arms close 11/12 on development, 11-11.5/12 on mirror_id and 8.5-9.5/12 on test_depth. The lexical baseline beats every neural arm on development and mirror_id (12/12) and trails only on test_depth (8/12). Every closed proof was kernel-certified (mean_closed equals mean_lean419_kernel_certified in every row).
7. **My own void clause is triggered under the plain reading.** The only pool-coverage figure supplied is 93.16% (dev, depth 4, identical across arms), below my 95% threshold. If that is the lcgrt pool coverage, the forecast is formally void and the audit below is a calibration exercise, not a confirmatory test.
8. **Calibration.** My intervals were wide enough that many 'confirmed' rows are vacuous. Point forecasts carried a structured prior (rise to K=4, then decay; low K=1 accuracy) that the data flatly contradict.

## Prediction vs Actual Observation Audit

Units are percent. Observed values are 3-seed means unless marked 2s. One metric caveat: I forecast top-1 on covered states, while the receipts report top1_all. On dev, top1_given_pos = top1_all / 0.9316; I do not know per-split coverage, so I audit against top1_all as supplied.

| # | Frozen prediction | Observed | Verdict |
|---|---|---|---|
| 1 | coprime mirror_deep by K: 30/50/62/64/62/60/56 (rise then decay) | 72.9/72.7/72.7/72.9/72.9/73.2/73.4 (flat) | falsified: K=1,2 outside intervals, shape wrong |
| 2 | coprime mirror_deep K=4: 64 [45,82] | 72.92 | confirmed (point 9 low) |
| 3 | reread mirror_deep by K: 25/42/55/65/58/54/48 | 72.7/72.7/72.9/73.7/73.2/73.7/74.0 | falsified: K=1,2 outside, no decay |
| 4 | coprime-reread K3/4/5/6/8: +7/-1/+4/+6/+8 | -0.26/-0.78/-0.26/-0.53/-0.52 | partially confirmed: inside intervals, sign wrong at 4 of 5 |
| 5 | P(mean diff over K5,6,8 > 0) = 0.60 | -0.44 | falsified; mixed-depth falsifier triggered |
| 6 | P(diff exceeds seed sd) = 0.25 | did not | confirmed |
| 7 | reread comb -8 [-22,3] | +0.52 | partially confirmed: inside, but no drift |
| 8 | reread c2w(4 to 8) 18 [6,35] | 1.04 | falsified |
| 9 | coprime c2w(4 to 8) 9 [3,20] | 1.04 | falsified |
| 10 | w2c(4 to 8) 2 [0.5,7], both arms | 1.56 coprime, 1.30 reread | confirmed |
| 11 | P(coprime c2w < reread c2w) = 0.68 | equal, reduction 0.0 | falsified; H-B falsifier triggered |
| 12 | coprime test_depth K=4: 93 [80,99] | 76.30 | falsified |
| 13 | test_depth change K4 to K8: -1 [-6,3] | +0.52 | confirmed |
| 14 | coprime-reread test_depth K=4: 0 [-3,3] | +0.78 | confirmed |
| 15 | radius-tracking index 0.15 [-0.05,0.45] | -0.0566 | falsified (marginal); all 10 arms negative |
| 16 | test_dep K=4: 88 [72,96] | 84.38 | confirmed |
| 17 | test_family K=4: 92 [78,99] | 71.36 | falsified |
| 18 | test_id - test_family gap 1.5 [-1,6] | 9.77 (2s) | falsified |
| 19 | gradient coherence kappa 1.6 | not reported | inconclusive |
| 20 | live closure on mirror_deep: 30 [8,60] | not run on mirror_deep; mirror_id coprime 11.0/12 | inconclusive |
| 21 | across-seed sd 12 [5,20] | 5.5-6.7 | confirmed (low end) |
| 22 | coprime mirror_id K=4: 72 [55,88] | 77.08 | confirmed |
| 23 | flat mirror_deep 28 [12,48] | 72.40 | falsified |
| 24 | mlp_bag mirror_deep 4 [0,12] above random | 72.40 absolute; random baseline not supplied | inconclusive literally; intent falsified |
| 25 | mlp_bag test_depth 65 [35,92] | 77.34 | confirmed |
| 26 | untied-coprime 0 [-12,12] | -0.26 | confirmed |
| 27 | cont_sufficient-coprime +3 [-8,15] | -1.56 | partially confirmed |
| 28 | shuffled_aux-coprime -3 [-12,4] | 0.00 | partially confirmed |
| 29 | typed_workspace-coprime +1 [-9,11] | +0.52 | confirmed |
| 30 | value_aux-shuffled_aux +4 [-5,14] | +0.26 (per seed +1.57/-2.35/+1.56) | partially confirmed; aux-content falsifier triggered on the mean |
| 31 | lcgrt pool coverage 99 [95,100] | 93.16 (dev d4) | falsified if same quantity; void clause |
| 32 | Mathlib coverage 60 [35,85] | not reported; test_file top1_all 23-26 | inconclusive |
| 33 | assumed mixed set {3,4} | actual {3,4,5} | falsified assumption |
| 34 | effect smaller than 18-point seed noise | effect -0.8, noise about 6 | partially confirmed |

**Registered falsifiers that fired:** mixed-depth benefit; H-B; recurrence as active ingredient (flat within 5 points of coprime); auxiliary content (on the mean reading); the pool-coverage void clause (plain reading).

**Did not fire:** the cue-solvability claim (mlp_bag is 77.3% on test_depth and 71.9% on test_family, far above 40%); the sd > 20 uninformative clause.

**Could not be evaluated:** per-seed comb for H-A (only means supplied; the mean of +0.52 is consistent with falsification); the truncation rate; kappa.

## Root-Cause Analysis of Unexpected Outcomes & Failed Hypotheses

**R1. Data starvation and memorisation.** mean_visit_examples is 960 for single-pass arms and 3840 for 4-loop arms, which suggests about 960 training states (inferred). With about 654k parameters, final policy loss is 0.21-0.23 while dev top-1 on covered states is only 75-77%. All arms converge to the same memorised cue-level predictor, so architectural inductive bias has nothing to act on.

**R2. Statistical power.** With n of about 128 per seed and p near 0.73, the binomial standard error is 3.9 points per seed and 2.3 points pooled (derived). The unpaired minimum detectable effect at 80% power is about 9 points (derived). No observed contrast exceeds 1.6 points. The pilot could not have detected the 4-8 point effects I forecast.

**R3. Recurrence is a near-identity map after step 1.** K-sweeps move by at most 2.1 points (tied +2.1 from K=1 to K=8; cont_sufficient -3.4). Step-level flip rates are about 0.8-1.4% in both directions and roughly balanced. learned_halt flips 0.02% / 0.00%. Depth transfer d8 minus d4 lies within +/-0.6 points for all arms. There is no absorbing-set drift to prevent and no alias structure to identify, so H-A and H-B were both hypotheses about a dynamical regime the trained models never entered. cont_sufficient is the only arm with a drift-like signature (c2w 2.08 > w2c 1.30, comb -1.17), and it is within noise.

**R4. The mirror splits are cue-solvable.** mlp_bag has no order or binding mechanism, yet it scores 76.56% on mirror_id and 72.40% on mirror_deep. Either the misleading premise is lexically distinguishable from the useful one, or most mirror states do not hinge on the mirrored premise. My K=1 forecasts (25-30%) assumed the mirror construction forced multi-step reasoning. It does not.

**R5. Over-forecast of test_depth and test_family.** I assumed local cues would nearly solve these splits (93, 92). They plateau at 76 and 71. The test_id to test_family gap (about 8-10 points) is uniform across arms, including mlp_bag (7.4), so it is a data-distribution effect, not an architectural one. Contributing ceilings are pool coverage (93.16% on dev caps top1_all) and multi-valid-tactic label ambiguity (dev conditional regret 0.45-0.49 for all arms).

**R6. Offline top-1 is decoupled from kernel closure.** Arms with 76-80% top-1 need 30-32 actions per root on test_depth for proofs averaging about 17 steps, against 14.67 for the oracle. On development the lexical ranker makes 55 failed tactics against 80-109 for neural arms. Single-label cross-entropy on a memorised set does not minimise failed Lean calls.

**R7. Symbolic dominance.** The receipted roots lie in a fragment where Horn BFS is complete and optimal (12/12, zero failures, proof length equal to the oracle). A learned ranker cannot add value inside that fragment. Its only possible role is outside it, and the pilot did not test that with kernel receipts.

**R8. Unexplained anomaly in the 'test' column.** Values range from 0.32 (cont_sufficient) to 0.99 (dual_clock_hrm). Four arms sit at exactly 0.5000 (mlp_bag, bpd_aux, value_aux, shuffled_aux). No other split shows arm separation above 3 points. The split is not identified in the packet. Exact 0.5 on four arms suggests a degenerate or two-way task with constant predictions. I draw no conclusion in favour of dual_clock_hrm from it; it needs per-seed and label-distribution forensics.

**R9. Instrumentation gaps.** max_peak_rss_mb is 0.0 for every arm, which is a null reading rather than a measurement. Kappa, the truncation rate, per-split coverage, per-seed combs, the random baseline on mirror splits and inference latency were not reported.

**R10. My forecasting errors.**
- I carried a strong shape prior from the looped-transformer literature into a regime with 960 training states.
- I under-weighted the cheapest explanation, that everything equals the bag model, even though I had registered mlp_bag as a control.
- My 80% intervals were often 35-45 points wide, so they earn little credit when they contain the truth.
- I assumed {3,4} for the mixed set without checking the code.

## Revised Mathematical Objectives & Equations

Notation: s is a proof state, C(s) the candidate pool, A+(s) the set of tactics in C(s) the Lean kernel accepts and that reduce distance-to-closure, F(s) the logged kernel-rejected tactics, f(s,a) the score, p(a|s) = softmax of f over C(s), and d*(s) the shortest remaining proof length from symbolic BFS (available wherever BFS closes).

1. **Set-valued listwise loss** (replaces single-label CE; targets the 0.45-0.49 conditional regret):
   L_set = - log sum_{a in A+(s)} p(a|s)
2. **Kernel-failure negatives** (uses the 80-250 failed tactics per arm per split already in the receipts):
   L_neg = mean_{a- in F(s)} softplus( m + f(s,a-) - max_{a+ in A+(s)} f(s,a+) )
3. **Distance-to-closure advantage ranking** (aligns ranking with search cost):
   Adv(s,a) = d*(s) - 1 - d*(s'), with s' the state after applying a
   L_adv = sum over pairs with Adv(s,a) > Adv(s,b) of softplus( f(s,b) - f(s,a) )
   L_d = ( dhat(s) - d*(s) )^2, used only with a shuffled-d* control
4. **Mirror-pair contrast** (forces binding rather than cues): for a mirror pair (s, s~) with matched token bags and different correct actions a, a~:
   L_mir = softplus( m - [f(s,a) - f(s,a~)] ) + softplus( m - [f(s~,a~) - f(s~,a)] )
   Split-validity constraint: the bag model must satisfy acc_bag(mirror) <= random + 5 points before the split is used for any claim.
5. **Search-level objective** (the quantity the receipts actually measure):
   J = E_root[ N_failed_tactics + lambda * 1{not closed within budget B} ]
   Optimise by imitation of the shortest oracle plus DAgger-style relabelling on states the ranker actually visits.
6. **Recurrence-must-pay criterion** (replaces all anytime and absorbing regularisers, which targeted a drift that was not observed): keep K > 1 only if
   Delta_K = acc(K) - acc(1) >= 3 * SE_paired, and failed tactics per closed root fall, at matched FLOPs against a wider single-pass model.
7. **Power requirement** (pre-registration gate): with paired discordance rate q,
   n >= (z_{alpha/2} + z_beta)^2 * q / delta^2
   Using q of about 0.026 as a proxy (observed c2w + w2c), about 2,040 paired states are needed for delta = 1 point and about 510 for delta = 2 points (derived). The pilot had 384.

Total: L = L_set + a1*L_neg + a2*L_adv + a3*L_mir (+ a4*L_d). Each term is ablated against a shuffled-target control.

## Successor Architecture Specification

**Name: HORN-GATE (symbolic-first, kernel-gated set ranker).** A cascade, not a looped transformer.

- **Stage 0, symbolic closure.** Horn / forward-chaining BFS over the hypothesis context. If it closes, emit the proof (receipts: 12/12 on three splits, zero failures). No neural call.
- **Stage 1, single-pass set ranker.** Used only on states where Stage 0 fails or exceeds its node budget. A permutation-invariant encoder over premise and goal token sets with explicit premise-goal cross features (shared-symbol indicators, head-symbol match), which a pure bag lacks and which L_mir requires. A bilinear scorer runs over the candidate pool, with lexical score as an input feature, because lexical beat neural on 2 of 3 receipted splits.
- **Stage 2, optional refinement cell.** A tied recurrent update over the pooled state, off by default. It is enabled only if the recurrence-must-pay criterion is met on a bag-proof mirror split.
- **Stage 3, kernel gate.** Every emitted tactic is checked by Lean 4.19.0. Failures are logged as negatives for L_neg. Nothing unverified is surfaced.

**Parameter budget** (design targets, matched to the 653,506 of the coprime arm; not measured):

| Component | Parameters |
|---|---|
| token embeddings | about 262k |
| set encoder + cross features | about 180k |
| bilinear action scorer | about 70k |
| distance head | about 20k |
| optional refinement cell | about 120k |
| **Total** | **about 652k (about 532k with Stage 2 disabled)** |

**Matched controls:** mlp_bag (same parameters), lexical, symbolic_horn_bfs alone, shortest_oracle, HORN-GATE without Stage 0, HORN-GATE with shuffled A+ and shuffled d* targets, the reread and flat arms retrained on the same data, and a single-pass model widened to match Stage-2 FLOPs.

## Integration Feasibility for Aleph & Pocket Goblin

The packet does not define the Aleph or Pocket Goblin interfaces. I assume Aleph is the larger host reasoner that can call a tool and Pocket Goblin is the small on-device system.

**Parameters and weights (derived from receipted counts).**
- 653,506 parameters is 2.61 MB in fp32, 1.31 MB in fp16 and 0.65 MB in int8.
- The largest arm (untied, 804,226) is 3.2 MB in fp32.
- Weights are negligible for either host.

**RAM.**
- The only verified figure is process RSS 198.72 MB; the arm and phase are unspecified.
- Weights account for under 2% of that, so the footprint is presumably runtime-dominated (inferred, not verified).
- Per-arm peak RSS was not measured (reported 0.0).
- A runtime-free export should be far smaller, but that is unmeasured, and I make no Pocket Goblin RAM claim beyond 'weights under 3 MB'.

**Latency.** No inference latency was measured. The bounds below are derived from training wall time divided by visit count; they include the backward pass and overhead and assume at most one pass over the visits.

| Arm | Bound per visit |
|---|---|
| coprime | <= 7.2 ms (so <= 29 ms for a K=4 call) |
| flat | <= 8.2 ms |
| tied | <= 2.3 ms |
| mlp_bag | <= 3.1 ms |
| dual_clock_hrm | <= 20.3 ms |

End-to-end proof latency is dominated by Lean calls: about 13-17 actions per root on shallow splits and about 31 on test_depth, against 5.3-14.7 for symbolic BFS. Lean per-call latency is not in the packet.

**Verdict.** No trained arm from this pilot is ready to be a specialised Lean reasoning module.
- Inside the receipted fragment, the correct module for both hosts is the symbolic Horn prover plus kernel gate, with zero neural parameters.
- A neural stage is justified only if follow-up experiment 2 shows kernel-certified gains on roots that symbolic BFS cannot close.
- If it does, the Stage-1 ranker fits Pocket Goblin trivially on weights. Aleph should treat HORN-GATE as a verified tool that returns kernel-checked tactics, not as a merged sub-network.
- training_eligible is false and custody is research_only; nothing here should be promoted.

## Ranked Follow-Up Experiments for Larger Models

1. **Powered re-run with fixed instrumentation.** At least 2,000 paired states per split, at least 50k training states, 3-5 seeds; arms mlp_bag, flat, reread, coprime; log RSS, latency, kappa, truncation, per-split coverage and the random baseline.
2. **Beyond-Horn kernel benchmark.** Roots where symbolic_horn_bfs fails; this is the only place a neural module can earn its keep.
3. **Bag-proof mirror split.** Regenerate until mlp_bag is at or below random + 5; only then test recurrence.
4. **Objective ablation.** L_set + L_neg + L_adv against CE at matched parameters, judged on kernel-certified failed tactics per closed root.
5. **Forensics on the 'test' column anomaly.** Cheap; may reveal a real effect or a bug.
6. **Coverage and retrieval.** Raise pool coverage from 93.16% to at least 99%; attack the 23-26% test_file ceiling with premise retrieval.
7. **Recurrence-must-pay scaling at 5M and 25M parameters.** Run only if experiment 3 yields a valid split.

Details, falsifiers and costs are in the structured field.