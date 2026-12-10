# Synthetic-token value: research priors

These rankings are hypotheses carried forward from the review, not measured coefficients. Target: research-oriented, roughly 1B-parameter recurrent language model. Re-rank after each checkpoint and separately for general language, math, proof, planning, and research taste. Correctness gates precede ranking.

## Reasoning-token ranking

| Rank | Type | Rationale |
| ---: | --- | --- |
| 1 | Verified derivation or decision | Valid inference changes state or establishes a claim. |
| 2 | Error diagnosis and repair | Localizes a plausible failure and demonstrates a checked fix. |
| 3 | Alternative approach comparison | Explicit costs, constraints and expected information. |
| 4 | Grounded state transition | Observable consequence of an action. |
| 5 | Correct final answer in defined context | Concentrated target, cheap per root. |
| 6 | Unfiltered full reasoning trace | Potentially useful long-horizon supervision mixed with errors or redundancy. |
| 7 | Generic explanatory filler | Often repeats already learned material. |

Full trajectories remain in a provenance-controlled archive when rights permit. Compare endpoint, concise, full and compact representations of the same independently checked source episodes. Long traces may be valuable at early checkpoints lacking implicit knowledge.

## Evaluation signal priorities

| Evaluation type | Prior | Qualification |
| --- | --- | --- |
| Multiple choice | Moderate | Distractor quality, calibration and shortcut controls matter. |
| Exact mathematics | High | Endpoint correctness does not certify process. |
| Executable code | High | Include hidden and adversarial inputs. |
| Formal proof | Very high | Kernel replay and assumptions audit. |
| Game engine | High | Independently owned transitions and rewards. |
| Counterfactual evaluation | Very high | Use paired initial states and actual simulator/oracle checks. |
| Mechanistic intervention | Very high for specialized research | Causal claims need matched shams, held-out roots and interventions. |
| Research-budget decisions | Potentially very high | Requires verified outcomes and metered costs. |
| Subjective LLM judge | Variable | Calibrate and cross-check against external evidence. |
| Self-reported confidence | Conditional | Pair with correctness and proper scoring rules. |

## Hypothesized transfer matrix

Ordinal scale 1–5; columns are capabilities. No numerical precision or empirical ranking is implied.

| Data family | Language | Math | Proof | World | Plan | Taste | Repair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human text | 5 | 3 | 1 | 3 | 2 | 3 | 1 |
| Synthetic textbooks | 5 | 4 | 2 | 2 | 2 | 3 | 2 |
| Verified mathematics | 2 | 5 | 4 | 2 | 3 | 3 | 3 |
| Lean proofs | 1 | 5 | 5 | 2 | 4 | 3 | 4 |
| Raw gameplay | 2 | 1 | 1 | 5 | 4 | 2 | 2 |
| Annotated gameplay | 3 | 2 | 2 | 5 | 5 | 4 | 4 |
| Procedural logic | 1 | 4 | 4 | 4 | 4 | 2 | 3 |
| Full teacher traces | 4 | 4 | 3 | 3 | 4 | 4 | 4 |
| Verified decision traces | 3 | 4 | 4 | 4 | 5 | 5 | 5 |
| Research rollouts | 3 | 4 | 3 | 3 | 5 | 5 | 5 |
| Error/repair pairs | 2 | 4 | 5 | 4 | 4 | 5 | 5 |

## Provisional 20M custom research-token recipe

| Lane | Tokens | Share | Source/verification |
| --- | ---: | ---: | --- |
| Research decision traces | 5M | 25% | Research Verifiers, GoblinBench, curated teacher responses; validate decisions, evidence and cost separately. |
| Lean and executable mathematics | 4M | 20% | MathCan, approved dependencies, kernel replay and assumption checks. |
| Games and counterfactual worlds | 3M | 15% | Owned game engines and Storyworlds; replay transitions and branch outcomes. |
| Procedural computation | 3M | 15% | Logic, modular arithmetic, brackets, search and graph tasks; generator-family holdouts. |
| Failure diagnosis and repair | 3M | 15% | Verifier feedback, actual failures, independently checked repairs. |
| Structured literature | 2M | 10% | Rights-cleared sources transformed into self-contained tutorials, FAQs, comparisons and problems. |
| Total | 20M | 100% | Deduplicate by underlying problem/source and report tokenizer counts. |

This is a research supplement, not a replacement for the active broad pretraining mixture. Count each actual training token once even if its source serves several skills. Spend expensive Fable/Astra calls on difficult research decisions, novel derivations and repair; use cheaper local generation for grounded formatting where terms permit. No paid requests or active run changes authorized by this document.

## Representation expansion

For formal proofs, derive theorem→proof, proof→theorem, proof state→tactic, failed tactic→diagnosis, failed proof→repair, assumptions→counterexample, proof pair→cost comparison, theorem→generalization proposal, informal→formal proof, research question→lemma retrieval. Kernel verification only promotes valid proof claims; a proposed generalization needs its own check.

For games, preserve observation, legal action set, chosen action, state transition, reward, optional alternative and verified counterfactual, information acquired and cost. Separate observable state from privileged simulator state so a policy is never trained to depend on unavailable inputs.

[Evidence ledger](BIBLIOGRAPHY.md) · [Experiment protocol](SYNVAL.md)

## Update: SYNVAL-01/02 (2026-11-29)

[Measured CPU continuation study](../../training/synval/SELECTION.md) (288 public development trials). This does not establish a language-model token ranking. It supports conditional priorities for the small shared recurrent proxy:

| Student regime | Equal context/visits | Equal supervised targets |
| --- | --- | --- |
| Cold | Full verified labels | Random intermediate plus endpoint |
| Partly full-trace-trained | Full verified labels; hardest/random are competitive compact choices | Endpoint (benefits from additional exposure) |
| Saturated | Verified arms near ceiling; prefer new families | Verified arms near ceiling; prefer new families |
| Endpoint-trained with weak extrapolation | Endpoint continues familiar-task gains; verified full traces help state accuracy | Endpoint wins familiar length, while full traces improve state prediction; neither solves extrapolation |

Treat random verified intermediate selection as a cheap baseline before paying for loss-based ranking. Condition any future data-value estimator on checkpoint history and held-out shift diagnostics. The old numerical priors remain hypotheses; do not promote these proxy results to a Baby Goblin data-admission ranking.

## SYNVAL-02b: curriculum order is part of the value estimate (2026-11-29)

[Measured repair campaign](../../training/synval/REPAIR.md), 176 public CPU continuation trials. At exactly matched input and target budgets, early full traces followed by endpoint supervision achieved 96.34% L8 accuracy after 240 endpoint warmup batches; reversing their order achieved 17.09%. At 480 batches, a decreasing trace ramp beat an increasing ramp on all eight discovery/replication seeds (discovery 30.89% vs 15.26%, replication 29.86% vs 15.52%). At 960 batches, none of the tested schedules recovered reliable L8 extrapolation. These findings justify an early-supervision/taper hypothesis, not a universal LM curriculum rule. Same-batch mean loss changes target weights across the schedules; control that effect next. Condition token rankings on exposure history, local-state diagnostics and extrapolation, and budget repair separately for already brittle students.

## SYNVAL-02c: recovery debt and recurrent-cell intervention (2026-11-29)

[Measured entrenchment campaign](../../training/synval/ENTRENCHMENT.md): 100 audited measurement rows, four paired public-development seeds. After 960 endpoint warmup batches, matched full-label repair for 1280 batches yielded L8 accuracy 31.92% with preserved weights/fresh optimizer, 38.15% carrying the optimizer, 56.95% resetting the head, 93.40% resetting the GRU cell and 98.89% restarting all parameters. Uniform mixed warmup from initialization reached 99.16% L8 at 960 batches (full 98.95%, endpoint 16.57%). The earlier trace-order effect persists under a fixed target-loss denominator but shrinks from +15.63 to +3.83 pp; same public discovery seeds. Add censored recovery debt to the proposed checkpoint-conditioned valuation metric. Retain these numbers as proxy-specific evidence, avoid checkpoint resets in production, and verify transfer across architectures, rule families and general-language objectives.

## SYNVAL-02d: task family conditions the repair-debt prior (2026-11-29)

[Count-matched two-family experiment](../../training/synval/LOCALIZATION.md), 184 audited public-development measurements. Affine endpoint warmup yielded 90.68% L4 / 16.57% L8. After 640 matched full-trace repair batches, restoring 1600 GRU candidate-state parameters gave 81.25% L8 vs 52.26% for an equally sized random cell reset (+28.99 pp, all four seeds); preserving all weights gave 20.13%. In a separately trained nonlinear permutation family, the same endpoint-only warmup already gave 98.14% L8. Endpoint continuation reached 99.77%, preserving weights with full traces reached 99.65%, and candidate-gate reset reduced the periodic L12 diagnostic to 82.98% vs 96.82% when retaining weights. This is a boundary condition: rank trace density and repair according to per-family compositional competence and checkpoint history; do not assume that endpoint data necessarily creates debt or that reset interventions generalize. The next test must evaluate a predeclared broad family suite, with a held-out family validation of any screening policy.

## SYNVAL-03: route trace supervision by cheap per-family diagnostics (2026-11-29)

[16-family screening campaign](../../training/synval/FAMILY_SCREEN.md), 192 audited CPU continuation rows. On eight assessment specifications, full traces on four families selected by either largest L4−L8 gap or lowest pilot L8 accuracy, and endpoints on the remaining four, achieved 73.98% L8 mean vs 64.51% uniform within-family mixture and 62.67% expected random allocation at the same labels/context/visits. The selected set matches the retrospective oracle in this small public suite; ridge calibrated on eight other specifications gives 63.86%. Full-all reaches 69.94% using 60% more labels than the routed policy; dihedral continuation shows negative trace gain. Diagnostic L8 correlates -0.750 with gain and gap correlates +0.702 with fixed-budget restart advantage on eight specifications. Treat low-L8/gap as provisional screening baselines, not validated production ranking. The study uses separate family-specific models, related calibration/assessment algebraic classes and common pilot costs, and does not establish joint LM corpus transfer. Include end-to-end pilot cost, fresh algebraic groups and actual tokenization in the next test.

## SYNVAL-04: joint-corpus allocation changes the prior (2026-11-29)

[Shared-model experiment](../../training/synval/JOINT.md), 54 audited continuation rows on 16 families, two causal symbolic-prefix architectures. With matched context and target counts, standard shared GRU L8: gap 32.05%, uniform 31.43%, random 29.83%, low-L8 28.12%; full 30.92% (more targets), endpoint 29.70% (fewer targets). Gap also beats uniform on all three conv seeds, yet conv endpoint-only leads at 17.73%. At fourfold shared-GRU budget, uniform 37.97% exceeds gap 37.50%; full 36.81%, random 34.95%, low-L8 32.93%, endpoint 32.94%. Thus the independent-family oracle match is insufficient justification for hard routing in one shared model. Use uniform as default comparator and test soft allocation with a uniform floor and direct transfer estimates. These are public, undertrained symbolic readout models with modest absolute scores; larger-budget extension exploratory. Actual next-token LM and real-data transfer remain untested.

## SYNVAL-05: soft routing and directional cross-family transfer (2026-11-29)

[Budget-neutral 16×16 transfer matrix](../../training/synval/TRANSFER.md), 107 audited measurement rows. Fit 16 fixed-budget recipient probes plus uniform on three calibration seeds; test fixed allocation on four fresh seeds and disjoint screen/test skeleton sets of the same public family suite. At 640 continuation batches, transfer-soft 37.618% L8 vs uniform 36.649% (+.969 pp, 3/4 seeds); self-soft 37.416%, soft gap 37.128% (4/4 wins vs uniform), hard gap 36.716%, random-soft 35.690%, low-accuracy-soft 34.602%. Soft quotas preserve 25% trace coverage in every family. Matrix entries are directional reallocation contrasts and are very unstable across seeds (flattened correlation .007–.182), so there is no established benefit from estimating the whole matrix beyond own-family gains. Calibration costs 6.912M symbolic input tokens including pilots; no end-to-end savings shown. Keep uniform as comparator and low-cost soft-gap screening as experimental candidate, then evaluate cheaper transfer estimates and actual autoregressive tokens with independent families. Do not promote these proxy rankings directly to Baby Goblin.

## SYNVAL-06: local gradient alignment fails the finite-budget prediction test (2026-11-29)

[Gradient valuation campaign](../../training/synval/GRADIENT.md), 115 audited public-development measurement rows (plus 33 smoke rows). Budget-neutral dot alignment uses the recipient prefix gradient minus the average donor gradient, and the positive dot with screen CE gradient predicts improvement in negative CE under a small gradient-descent step. Numerical finite-difference check confirms sign and derivative. Across three calibration seeds, the averaged dot matrix correlates -.2145 with measured 60-step accuracy gain and -.2972 with negative CE gain. Four fresh assessment seeds, 480 pilot +320 continuation batches: soft gap 31.8438% L8, gradient norm 31.7784%, random 31.5892%, uniform 31.4131%, gradient macro 31.2744%, finite 31.2544%, gradient self 31.1925%, cosine 30.8332%. Gap and norm each win on all four seeds; norm worsens CE at 320. Gradient scoring costs 53,248 input symbols and 32 backwards per checkpoint vs 783,360 symbols and 1,020 training steps for the finite probe matrix, excluding evaluation/pilot. The cheap local approximation is not validated for finite-horizon selection; uniform and gap remain the main comparators. Test optimizer-aware short-horizon estimates and new families before considering Baby Goblin deployment.

## SYNVAL-07: optimizer-aware prediction has a short observed horizon (2026-11-29)

[Predictive-horizon study](../../training/synval/HORIZON.md), 680 audited measurements across four new seeds and fresh/carried AdamW states. At 1/5/15/30/60 steps, carried AdamW first-step displacement projection correlates .993/.620/-.097/.251/-.135 with measured negative CE improvement on the same screen sample; independent test CE correlations .342/.322/.036/.089/-.060. Test accuracy correlations remain weak. Retrospective projection of actual 60-step displacement correlates .784 on screen and .474 on test; it needs the completed trajectory. Raw or optimizer-aware frozen estimates are not validated finite-budget allocators. Test refreshed short-horizon probes and amortized cost; no optimal refresh cadence established. Uniform and inexpensive gap routing remain primary comparators. Use actual LM representations and held-out domains before production ranking.

## SYNVAL-08: charging dynamic valuation changes the ranking (2026-11-29)

[Dynamic valuation study](../../training/synval/DYNAMIC.md), 48 continuation trajectories, 88 audited marks and 22 smoke rows. Four fresh model seeds on the shared public symbolic suite, carried AdamW, common 480-batch pilot, 12 policies. At 320 training updates frozen gradient norm gives 31.9083% L8 vs uniform 31.0111% (+.8972 pp); gap refreshed every 32 gives 31.4287%. At a cap of 245,760 training-plus-scoring input symbols, frozen norm 32.0574% (+1.0463 pp, 4/4 seeds), frozen gap 31.4540% (best CE), uniform 31.0111%, refreshed norm 31.1166%, macro alignment every 8/32/128 steps 28.7345%/30.2377%/30.7286%; Adam diagonal macro refresh 30.3964%. Frequent scoring consumes training exposure without a reliable net gain. Charging symbols does not equal exact FLOPs or wall time; frozen norm's measured time is slightly greater than uniform even at the charged cap. Keep uniform, frozen norm and frozen gap as experimental comparators, not production prescriptions. Same families and tiny fixed screening samples limit external validity; move to an autoregressive token-format experiment with new families and no-pilot control before real-data recommendations.

## SYNVAL-09: true next-token training fails the competence gate (2026-11-29)

[Autoregressive and length-format experiments](../../training/synval/AUTOREGRESSIVE.md), 32 training trajectories, 48 audited rows and 12 smoke rows. A 46,543-parameter symbolic GRU LM trains on full shifted-token targets and generates free-running completions across 16 public procedural families. At ~655k input/target tokens, L8 direct accuracy: endpoint 17.35%, compact 14.24%, full 18.14%, mixed 15.46%, shuffled trace 16.67%; train-only family+last-operation frequency baseline 23.77%. L8 full-trace formatting is 0% after L4-only training. Alternating L4/L8 training at the same cap restores 76.25% L8 full-trace format validity but only .28% strict complete trace correctness; direct L8 endpoint 20.11%, compact 20.89%, full 19.86%, all below the corresponding 21.25% frequency baseline. No validated trace-value ranking in an actual LM objective yet. Earlier state-supervision findings do not establish language-model transfer. Advance only after a competence gate on a tractable autoregressive task, then assess matched budgets, verified free-running computation, and independent tasks. No change to production token allocation.

## SYNVAL-10: competence gate passes for endpoints, continuation ranking fails fresh-seed replication (2026-11-29)

[Competence-first next-token study](../../training/synval/COMPETENCE.md), 120 audited measurements (including repeated budget marks) and 12 smoke rows. Single public S3 composition task, GRU LM width 32/64. At 786k processed tokens width64 endpoint achieves dev L6 100%, L8 91.58% (3/3 pass), half-full-trace mixture L8 33.77% (0/3). At 3.15M tokens endpoint L8 98.78%, full mixture 63.54% (1/3 passes); joint gate still fails. Three further seeds at fixed 786k width64 all pass endpoint gate (94.79% L8), all fail full gate. Exploratory continuation from the six qualified endpoint checkpoints compares five formats at matched processed or completion caps. Initial L12 processed mean mixed 89.84% vs endpoint 71.88%; fresh-seed replication mixed 55.64% vs endpoint 77.52%. Completion-cap mixed L12 91.58% vs 63.02% initially, 58.07% vs 76.22% on fresh seeds. No stable marginal trace ranking. Format change, direct exposure, optimizer state, task structure and checkpoint history matter. Next use format-neutral shared checkpoints, length/termination control, interleaved or prefix-query representations, independent families and retention safeguards. No production allocation change.

## SYNVAL-11: format-neutral prefix queries and primitive retention (2026-11-29)

[Prefix-query and composition study](../../training/synval/PREFIX.md), 12 qualified checkpoints across public S3 and new D5 permutation tasks, 60 audited continuations and 10 smoke rows. All use one DIRECT serialization, including verified shorter prefixes. At ~262k additional processed tokens, reused S3 L12: uniform 74.70%, long-only 81.03%, linked prefixes 74.13%, independent matched prefixes 80.12%; fresh S3: 56.25%, 69.88%, 65.10%, 60.07%; D5: 59.38%, 51.98%, 60.21%, 61.93%. The linked/independent ordering reverses on fresh S3 seeds, so no established premium for correlated trajectories. Long-only improves direct S3 accuracy yet reduces pooled iterative L12 accuracy to 77.92%, versus 100% for uniform and verified-prefix arms. All 12 starting checkpoints have 100% L12 accuracy when externally composing one-operation queries, using their own predicted intermediate states; two chunks are near-perfect at 20 versus 16 recurrent input positions for direct. Test elementary-query retention and inference cost separately from direct performance. These are two small independently trained public task families and an externally specified decomposition, not evidence of an autonomous planner or a Baby Goblin data allocation rule.

## SYNVAL-12: calibrated decomposition and stopping budgets (2026-11-29)

[Budgeted inference study](../../training/synval/DECOMPOSITION.md), nine fresh competent S3/D5/D7 checkpoints, 612 audited policy rows. At L24 direct 54.02% (28 model positions); balanced 2/3/4 chunks 67.05%/92.68%/99.31% (32/36/40 positions); learned feature DP at k2 70.30%, +3.24 pp on 8/9 seeds at the same model positions and generated tokens, but with calibration/routing overhead. At k4 length-only DP 99.54% and feature DP 99.02%. Pre-query risk routing 98.39% at 38.67 positions vs balanced 99.31% at 40; post-query confidence fallback 99.02% at 64.96. Calibration requires 1.259M model positions across nine models; model-position charges omit controller work. Public related permutation families, independent model training, L8 gate overlap, no production LM or autonomous planner. Preserve primitive competence and compare end-to-end costs before changing data allocation.

## SYNVAL-13: primitive-query curriculum on non-group transition systems (2026-11-29)

[Four-family machine study](../../training/synval/MACHINES.md), 24 from-scratch autoregressive trajectories, 48 training marks, 1728 audited policy rows. Register overwrite, bounded stack, conditional pointer and open-loop inventory game. At ~786k processed tokens, primitive-enriched length schedule yields mean L24 direct 88.73% vs uniform 71.03% (+17.70 pp, 10/12 wins); at ~1.57M, 79.38% vs 74.15% (+5.23 pp, 8/12 wins and one tie). Shorter queries receive ~10.7% more completion targets/updates at matched processed budget, so semantic content and supervision density are confounded. All 24 models learn the exhaustive primitive table and achieve 100% iterative L24; balanced three chunks yield 96.10% vs 92.20% and four chunks 99.61% vs 99.35%. State-conditioned DP modestly improves two-chunk accuracy but is inconsistent at higher budgets. Stack direct final-cap results fall below a strong suffix shortcut, and target-class imbalance affects raw accuracy. These are separate tiny symbolic LMs, not actual game planning, Lean kernel verification or shared-domain training. Retain primitive queries and compositional diagnostics as candidates; compare completion-matched exposure and independently verified game/proof interfaces before production use.

## SYNVAL-14: realized reward and strategic-decision supervision (2026-11-29)

[Branching resource-game study](../../training/synval/STRATEGY.md), 50 autoregressive training trajectories, 100 audited marks, two related public resource games and five curricula. Bellman values independently checked by exhaustive action enumeration; all evaluate closed-loop direct decisions. At ~786k initial seeds L6 realized reward (percent optimum) decision 75.26, trajectory 72.64, counterfactual 75.76, state value 72.10, forced-mistake recovery 69.44; greedy 76.61. Fresh seeds at same cap decision 79.30, counterfactual 75.01; at ~1.57M decision 86.29, trajectory 79.04, counterfactual 80.24, value 78.30, repair 73.03, all four fresh pairs favor decision over each auxiliary. Depth2/3 nonlearned controls 87.32/93.34. Always skip achieves 73.96% first-action accuracy but zero reward. Direct-action exposure differs substantially across formats, so no intrinsic auxiliary-token ranking. Next establish format-neutral shared checkpoints, matched direct exposure and actual learner-recovery/control policies on new world families. No production admission.

## SYNVAL-15: aggressive student-mistake replay fails matched-format control (2026-11-29)

[Student-error replay study](../../training/synval/MISTAKES.md), six qualified new pilots, 42 continuations and 84 audited marks. All arms have identical direct-action serialization, token counts, step counts and completion targets; 50% uniform base and 50% selected replay. At 262144 additional processed tokens, fresh L6 reward (% optimum): uniform 83.10, hard oracle-selected 83.90, visited 81.25, recovery 80.14, counterfactual 79.99, actual mistake 76.04, regret-weighted 75.21. Mistake loses all six paired seeds at both L6/L8 and both budgets. Mean unique selected contexts 580 for mistake vs 5733 uniform, so concentration is a plausible confound rather than established mechanism. Counterfactual raises paired-flip accuracy at L8 (15.625 vs 6.25) with comparable reward. Depth2/3 controls remain stronger. Collection incurs 110297 model queries and 1.103M input positions. Test lower doses, diversity-matched random subsets and novel verified analogues before extrapolating. No production token allocation change.

## SYNVAL-16: error-conditioned replay dose and diversity (2026-11-29)

[Dose and diversity study](../../training/synval/DIVERSITY.md), six new qualified pilots, 78 continuations, 156 audited marks. All selectors match training tokens, updates, direct serialization and completion counts. Mistake and random-control tails have identical per-length rank histograms, target-action/affordability strata, and zero observed-error overlap in all full runs. At 262k continuation cap fresh L6 reward: pilot 87.859%, uniform 84.878%; nominal 6.25% mistake 86.272% vs matched 85.751%; 50% mistake 80.323%, matched 85.445%, expanded verified errors 78.417%. At 50%, mistake loses to matched on all six pairs at L6 and L8. Expanded distinct selected support 1349 vs 450; L2 repetition remains unchanged. Repetition alone cannot explain the matched-control difference; local error-conditioned distribution and retention matter. Low-dose benefit is mostly recharge and all L6 continuation means remain below the pilot. Collection/filtering costs 119399 model queries and 1.219M positions in addition to training. No intrinsic ranking or production allocation change. Next test retention-constrained replay and optimization step size with no-update comparators, development-selected stopping and new families.

## SYNVAL-17: optimizer step size and retention-constrained replay (2026-11-29)

[Retention study](../../training/synval/RETENTION.md), six qualified new pilots, 108 continuations, 324 continuation marks plus six unchanged controls, 126 distinct final assessments. Factorial fresh/carried AdamW, LR .003/.001/.0003, nominal replay dose 0/6.25/50%. At 262144 added processed positions, pilot L6/L8 reward 86.43/79.51%; fresh .0003 low dose 88.22/82.06% (5/6 and 6/6 wins vs pilot), carry .0003 low dose 88.32/82.14%. Matched tuned uniform at .0003 gives 87.74/81.46 fresh and 87.97/81.58 carry: marginal repair advantage small. High-dose L6 below pilot under all six optimizer/LR settings. Frozen dev selection of LR/state/dose/stopping mark reaches 88.70/83.16% on separate L6/L8 tests; one-point L4 retention constraint is nonbinding in all six cases. Uniform-only dev search 88.55/82.38. Grid search costs 4.719M continuation positions per pilot plus evaluation/collection; selected branch mean 101717 positions is not actual search cost. No proof of end-to-end savings or general-family transfer. Next test a preregistered low-cost sequential policy versus tuned uniform/no-update on independent families, with retention and full-cost accounting.

## SYNVAL-18: budgeted sequential valuation and rollback (2026-11-29)

[Sequential controller study](../../training/synval/SEQUENTIAL.md), six qualified new pilots, 36 audited policy rows and 12 smoke rows. Predefined carried AdamW lr .0003, uniform or nominal 6.25% error replay; charge 32-step probes, 64-step extensions, discarded work, small error collection and development screens. Under a cap of 262144 model input-position units, dual policy spends mean 133606 units, retains mean 26.67 updates, accepts low-dose replay on 3/6 and returns pilot on 3/6. New L6/L8 reward (% optimum): unchanged 85.46/81.00, full-cap uniform 84.66/79.60, fixed repair 84.56/78.83, dual 85.89/81.09, uniform at dual actual cost 84.34/78.87. Dual beats the cost-matched uniform on 6/6 L6 and 5/6 L8 but its net gain over no-update is only +.425/+ .089 pp. Main benefit is avoiding degraded continuations; depth-two planner still leads. Position accounting omits actual backward/forward FLOP differences and separate verifier work. Small screens, same two public family grammars, no independent-family transfer. Preserve no-update comparator and test uncertainty-aware stopping on new verified proof/game domains before production use.

## SYNVAL-19: cross-domain synthetic-token economics (2026-11-29)

[Shared-model allocation study](../../training/synval/CROSS_DOMAIN.md), four paired seeds, 36 policy rows and 16 dedicated-domain marks. One 20,853-parameter autoregressive GRU across checked modular equations, register computations, resource-game play, and a synthetic experiment-prerequisite checker. Equal fixed continuation costs 360448 positions, identical example and completion counts. Equal-weight macro gains over pilot (pp per million processed positions): uniform 3.7629, math enriched 4.2855, register 5.2339, game 4.7013, repair 4.3566; register and game beat uniform 4/4. These are whole-mixture reallocation effects, not per-domain intrinsic token prices. Math is at chance even with dedicated full-budget training; repair nearly saturated, game below exact depth-two planner. Dedicated register reaches 98.54% vs joint 63.33% register-enriched. Adaptive 68.747% macro at mean 299860 positions loses to cost-matched uniform 69.008%; headroom selects incompetent math on every seed. Explicit per-lane retention and generation/check counts; positions not FLOPs, cash or actual subword tokens. No real Lean/research-repair evaluation, new hidden family, or production weighting change. Competence qualification and matched exposure are necessary before economic valuation.

## SYNVAL-20: competence-conditioned prices and atomic inverse-operation qualification (2026-11-30)

[Competence and encoding study](../../training/synval/COMPETENCE_PRICE.md), 88 CPU trajectories, 176 measured marks. Shared math/register pilot endpoint vs interleaved ladder: late math d3 20.16/20.92%, register d3 98.63/75.78%, register d2 51.95/78.71%. Math direct gate 0/16, register 2/16. Matched 196608-position reallocation price depends on pilot; gate always selects primitive math, which wins no group mean. Dedicated matched-capacity encoding control on related restricted mod-5 affine tasks: at 1.57M initial four seeds raw pair primitive/d3/iterative d3 22/19.92/19.88%, atomic 77.5/24.76/61.24%. Fresh four seeds at 3.15M: pair 88.5/27.96/78.16%, atomic 100/99.36/100%; direct gate 0/4 vs 4/4. Same semantic roots, matched lengths/steps/parameters; atomic token changes symbol entropy and representation. A learnability/qualification finding, not an intrinsic math token price. Rebuild qualified checkpoints and compare prospective continuation policies on disjoint new lengths/families, raw-encoding transfer and verified real proof transitions. No production weights or allocations changed.

## SYNVAL-21: mathematical compactification and raw primitive transfer (2026-11-30)

[Representation bridge study](../../training/synval/BRIDGE.md), four exactly reproduced qualified atomic pilots, 28 continuations, 56 audited continuation marks. Same .001 carried AdamW and 12-position record format. At 196608 added positions, half raw primitive/half atomic rehearsal reaches 99.5% raw one-step and 96.445% raw iterative d8; at 786432 all four reach 100% on both while atomic direct d3 retains 99.92%. Mixed-depth raw/atomic reaches 82.5% raw one-step/41.25% iterative d8; raw-only destroys atomic d3 (24.92%). Raw direct d3 remains around chance. Exact deterministic affine quotient already solves restricted long words via qualified atomic queries, d8 requiring 12 rather than 96 recurrent positions plus eight symbolic updates; no learned compactification claim. Expanded multiplier replay reaches 62% new primitive but ~20% new direct/iterative accuracy. Old atomic compiler covers 51.5625% of expanded d8 words after exact quotient, with 100% supported accuracy and abstention elsewhere. No direct long-query, new theorem-family, Lean or production LM claim. Next qualify expanded primitives and test independently verified learned canonicalization versus exact compilation, with cost and retention.

## SYNVAL-22: learned canonicalization via binary composition (2026-11-30)

[Canonicalization study](../../training/synval/CANONICAL.md), 20 CPU trajectories, 40 audited marks. Whole-word compiler at 1.573M positions achieves d3/d12 exact map 89/16.02% restricted and 41.99/7.81% full; direct-only learns exhaustive state primitives and 100% iterative d12 in both groups. Exploratory fresh-seed binary-composition curriculum (1.442M positions; full pair table training, no length>=3 training) yields 100% restricted and 98.24% full d12 exact maps; full unverified state answers 98.59%, verified exact fallback 100%. Two seeds per family; related finite groups, externally supplied fold and fresh interface rather than retention of previous weights. For 12 operations and five starts, learned binary merge uses 91 recurrent input positions vs 300 iterative, plus all-state verifier work; exact compiler uses 25 positions plus 12 symbolic updates. No demonstrated advantage over exact compiler, autonomous decomposition, Lean or production LM claim. Test a non-enumerable canonicalization task with independent cheaper certificates before assigning practical savings.
