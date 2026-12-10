# SYNVAL-13: primitive-query valuation beyond permutation groups

29 November 2026. Public CPU development study, 4 deterministic transition families, 3 paired initialization seeds per family (900–902), 2 training curricula, 24 model trajectories. 48 training-budget marks and 1,728 inference-policy measurement rows. Two independent accounting smoke runs give 288 additional policy rows and four training marks. All completed successfully. No external teacher calls, GPU, or production model changes.

## Design

Use the SYNVAL-11 format-neutral symbolic autoregressive GRU (embedding 24, hidden width 64, full-vocabulary shifted next-token CE). One separately trained model per family/seed/curriculum, not a shared multi-domain model. AdamW .003, batch 64, deterministic one-thread CPU. Paired weights at initialization; sampling streams share a seed but different length schedules mean the actual sampled examples differ. All records use the same direct-query format: BOS, encoded initial state, operation sequence, DIRECT marker, generated endpoint, EOS. Entire nonpadding shifted sequence receives loss, including prompt tokens. No special trace-format learning or prompt mask. State is passed as a discrete symbol, so this study tests small finite-state machines, not arbitrary data structures or natural-language proofs.

| Family | States | Operators |
| --- | --- | --- |
| register | 4, two binary registers A and B | set A=1, clear A=0, B←A XOR B, swap registers |
| stack | 8, all binary stacks of depth 0–2 plus fault | push 0, push 1, pop, reset; underflow/overflow enters fault until reset |
| pointer | 8, four nodes × one flag | traverse one of two fixed maps conditional on flag, traverse the other, flip flag, reset node conditional on flag |
| game | 8, three positions × key possession plus win/fail terminals | advance, retreat, acquire key in courtyard, unlock vault; terminals absorbing |

Each action table is specified explicitly and checked exhaustively against separately written structured reference transitions. Every trace is also checked by composing the table maps and comparing all prefixes to the reference. No checked states are provided during inference. Both implementations represent the same declared intended semantics; this is an independent implementation check, not independent evidence of game realism. The inventory game is an open-loop state prediction fixture: actions are specified in the query. There is no action selection, planning reward, real Agonist world or live teacher. The bounded stack is a finite fault/reset machine, not an unbounded pushdown automaton or a full Dyck grammar experiment. The pointer task is a fixed finite graph with a mutable flag, not arbitrary memory.

## Data and custody

Each family has four operation symbols. Length 1 and 2 training pools exhaust all words and all initial states. For lengths 3–6, deterministically sample up to 256 distinct words (all when fewer); split into 75% train, 12.5% calibration, 12.5% assessment, with disjoint whole words per length. For lengths 7–24, sample 128 distinct words per length, split 64/64 calibration/assessment. No words longer than six operations enter model training. Assessment at L6 and L8/12/16/24; primitive calibration reuses exhaustive L1/L2 train queries, explicitly. Evaluate all initial states except already-terminal starts in the game assessment; terminal outcomes remain possible. L24 assessment per model: 256 register, 512 stack, 512 pointer, 384 game examples. All splits public, same across paired seeds, and subwords and equivalent transformations may recur. No independent hidden-family claim.

For each seed compare from-scratch:
- uniform: repeated length schedule (1,2,3,4,5,6);
- primitive: repeated schedule (1,1,1,2,2,3,4,5,6).

Sample with replacement within the chosen training length. All labels verified. Both schedules train on every length 1–6; primitive has more short examples. Match processed/shifted tokens at caps 786432 and 1572864 using the largest complete batch prefix fitting the cap. Measure both marks along one trajectory. No additional pilot training.

| Curriculum | First cap: actual positions / updates / completion targets | Second cap: actual positions / updates / completion targets |
| --- | --- | --- |
| Uniform | 786240 / 1638 / 209664 | 1572800 / 3277 / 419456 |
| Primitive | 786432 / 1814 / 232192 | 1572672 / 3626 / 464128 |

Per length exposure at second cap:
uniform [35008,34944,34944,34944,34944,34944]; primitive [77376,51584,25792,25792,25792,25728].
The primitive curriculum receives approximately 10.7% more output targets and updates at the same input-position cap. Differences may reflect supervision density, optimization, shorter-query emphasis, or interactions. Equal processed positions do not imply equal FLOPs/time. Parameter counts: 18,259 register; 18,615 for the three eight-state families.

Primary inference comparison uses the final-cap models, but reports all early direct/gate diagnostics. No trials discarded for failing the long-query gate. Primitive gate: at least 98% strict correctness on exhaustive L1 primitive transition table (in-distribution train coverage). Long diagnostic gate on calibration L6 and L8: strict accuracy ≥ max(floor, min(.98, train-only suffix shortcut + .10)), floors .80 and .65. Shortcut conditions on initial state and last up to four operations, selecting longest available suffix; pooled training counts as in prefix.py. High shortcut performance in lossy machines makes this gate demanding. This is a prospective competence diagnostic, not a mathematical proof of generalization.

## Training valuation

Percent strict DIRECT accuracy on L24, averaging three seeds per family and equal family weighting. Test shortcut uses training records only.

| Family | Uniform 786k | Primitive 786k | Uniform 1.57M | Primitive 1.57M | Test suffix shortcut |
| --- | ---: | ---: | ---: | ---: | ---: |
| register | 77.214 | 87.109 | 78.776 | 84.115 | 49.609 |
| stack | 84.896 | 96.875 | 87.500 | 93.229 | 94.727 |
| pointer | 55.013 | 92.122 | 61.068 | 66.667 | 39.062 |
| game | 67.014 | 78.819 | 69.271 | 73.524 | 28.125 |
| Macro over families | 71.034 | 88.732 | 74.154 | 79.384 | 52.881 |

Paired primitive-minus-uniform differences (percentage points, seeds 900/901/902):

| Family | 786k | 1.57M |
| --- | --- | --- |
| register | +9.766,+18.750,+1.172 | +15.234,-10.547,+11.328 |
| stack | +31.250,+6.250,-1.562 | +6.250,+10.938,0 |
| pointer | +10.742,+57.812,+42.773 | -8.203,+19.531,+5.469 |
| game | +7.552,+32.812,-4.948 | +12.240,+11.458,-10.938 |

Mean difference +17.697 pp (10/12 wins) at 786k; +5.230 pp (8/12 wins, one tie) at 1.57M. The primitive arm's absolute mean L24 accuracy actually decreases between the two marks. No monotonic improvement assumed; the early effect is especially large in pointer and does not persist at the same magnitude. All 24 models learn the exhaustive primitive table perfectly at both marks. At 786k long diagnostic gate passes 11/12 uniform and 12/12 primitive. At 1.57M passes 10/12 uniform and 9/12 primitive; failures all stack (one of three uniform and zero of three primitive pass). Mean L6/L8 calibration strict: first mark uniform 99.674/95.622, primitive 100/99.561; second mark uniform 99.121/93.994, primitive 99.382/96.989. This gate is separate from L24 and is affected by the stack's strong suffix shortcut.

Final-target imbalance matters. Stack L24 counts by state are [160,32,56,24,0,16,8,216]; game [2,22,1,19,2,14,108,216]. Some states are rare or absent. Report mean recall over states present in each test set (macro), not an assertion of equal accuracy on every reachable state. At L24 the primitive arm's raw/macro means are 88.732/80.989 at 786k and 79.384/77.251 at 1.57M. Uniform gives 71.034/61.496 and 74.154/68.091. Final-cap game raw/macro: uniform 69.271/48.749, primitive 73.524/62.129. Even the stronger direct stack model at final cap is below the raw 94.727% suffix shortcut. This prevents interpreting raw accuracy alone as robust algorithmic learning.

## Free-running composition

Use the same inference API as SYNVAL-12. Each query produces predicted state and EOS; feed its own predicted state into the next independently initialized query. Require valid format for every query and correct final state. A partition of L operations into k nonempty consecutive chunks always charges L+4k recurrent input positions and 2k generated tokens per example; this includes the predicted state input used to produce EOS. All queries execute even if an earlier format is invalid. Evaluation never passes verified intermediate answers to the model.

Compare balanced cuts, seeded random cut positions, length-only DP, and state-conditioned DP at exactly k=2,3,4,6, plus direct and iterative one-operation controls. Length-only estimates smoothed strict correctness by query length from calibration. State-conditioned estimates success by length and current start state, shrunk toward the length mean by eight pseudo-observations; for future-state planning use average over possible states. Both maximize an approximate product of per-chunk correctness under a fixed query count, replan given the emitted state, and cannot access the oracle during execution. Calibration uses all states, with L1/L2 known training primitives, held-out length3–6 calibration words and separate long calibration words. This is a heuristic objective: errors may be repaired or erased by noninvertible maps, so product-of-correctness need not describe final success. No transition table used for routing itself.

Mean L24 strict / target-macro percent across twelve checkpoints per curriculum:

| Policy | Input positions / generated tokens | Uniform | Primitive |
| --- | ---: | ---: | ---: |
| Direct | 28 / 2 | 74.154 / 68.091 | 79.384 / 77.251 |
| Balanced 2 | 32 / 4 | 81.217 / 77.177 | 85.688 / 83.683 |
| Random 2 | 32 / 4 | 80.518 / 75.117 | 85.465 / 83.179 |
| Length DP 2 | 32 / 4 | 79.275 / 74.110 | 85.384 / 84.100 |
| State DP 2 | 32 / 4 | 83.040 / 77.593 | 86.724 / 86.322 |
| Balanced 3 | 36 / 6 | 92.198 / 89.606 | 96.099 / 96.284 |
| Random 3 | 36 / 6 | 85.004 / 79.875 | 90.473 / 87.618 |
| Length DP 3 | 36 / 6 | 89.665 / 88.272 | 91.900 / 92.058 |
| State DP 3 | 36 / 6 | 90.419 / 89.365 | 95.025 / 92.872 |
| Balanced 4 | 40 / 8 | 99.349 / 99.308 | 99.609 / 99.040 |
| Random 4 | 40 / 8 | 88.780 / 86.168 | 93.452 / 92.774 |
| Length DP 4 | 40 / 8 | 98.937 / 98.558 | 99.479 / 99.222 |
| State DP 4 | 40 / 8 | 98.741 / 98.462 | 99.674 / 99.503 |
| Balanced 6 | 48 / 12 | 99.609 / 99.655 | 100.000 / 100.000 |
| Random 6 | 48 / 12 | 94.032 / 90.818 | 96.918 / 95.900 |
| Length DP 6 | 48 / 12 | 99.609 / 99.655 | 100.000 / 100.000 |
| State DP 6 | 48 / 12 | 99.609 / 99.655 | 100.000 / 100.000 |
| Iterative 24 | 120 / 48 | 100.000 / 100.000 | 100.000 / 100.000 |

Balanced L24 by family (strict percentages):

| Family | Uniform k2/k3/k4/k6 | Primitive k2/k3/k4/k6 |
| --- | --- | --- |
| register | 84.766 / 95.182 / 99.479 / 98.958 | 84.766 / 99.089 / 99.479 / 100 |
| stack | 91.146 / 95.312 / 99.479 / 99.479 | 94.792 / 97.396 / 98.958 / 100 |
| pointer | 66.146 / 81.250 / 98.438 / 100 | 72.656 / 89.909 / 100 / 100 |
| game | 82.812 / 97.049 / 100 / 100 | 90.538 / 98.003 / 100 / 100 |

Primitive minus uniform balanced k2 +4.470 pp (8 wins, 1 tie), k3 +3.901 (10 wins, 1 tie), k4 +0.260, k6 +0.391. State DP improves k2 by +1.823 pp uniform and +1.036 pp primitive, each 6/12 wins and two ties; at k3 it is worse in both groups. No stable superiority over simple balanced splitting. At k6 length/state DP match balanced on this aggregate. Every model achieves strict 100% iterative composition on all four long assessment lengths. This is a direct consequence of a learned exhaustive primitive transition table and external chunk orchestration in a tiny finite system, not proof of an internal learned planner.

Across lengths, final-cap mean strict percentages:

| Curriculum | L8 direct / balanced2 | L12 direct / balanced2 | L16 direct / balanced3 | L24 direct / balanced4 |
| --- | --- | --- | --- | --- |
| Uniform | 92.882 / 99.870 | 84.261 / 99.034 | 78.076 / 99.870 | 74.154 / 99.349 |
| Primitive | 96.587 / 100.000 | 90.348 / 99.664 | 84.880 / 99.967 | 79.384 / 99.609 |

Calibration cost across 24 models: 214,368 model queries and 3,948,000 input positions (register 5,104 queries /94,000 positions per checkpoint; each other family 10,208/188,000). Balanced and random need no calibration. Local mean batched L24/k2 times across models: balanced .01674 s, length DP .01686 s, state DP .01854 s; at k4 .02046/.02195/.02347. These times exclude calibration and risk-table construction, and batch sizes differ by family. They are descriptive CPU batch measurements, not real-time latency or a proof of end-to-end cost parity. Input-position budgets exclude controller overhead. An exact table-based symbolic executor could solve every example without any LM; the experiment isolates acquired model primitive behavior and composition, not a competitive solver for these toy problems.

## Decisions and next external validity gates

The primitive curriculum improves direct and tight-query-budget extrapolation in these four public families, strongest at the smaller token cap. Treat this as a conditional curriculum result under matched processed positions, not an intrinsic value coefficient for elementary tokens. Compare completion-target-matched runs next and test whether the gain survives a larger vocabulary and shared training across these structurally different families. Preserve elementary transition tests alongside long-answer metrics.

For actual DataGoblin domains:
- Use the existing Agonist skill and offline environment-owned verifier before any live local teacher world generation; move from open-loop action replay to branching decisions with independent reward/legality checks, reserve worlds by generator family, and preserve counterfactual evidence. The toy inventory game is not that validation.
- Use the RLT rollout gym and formal-game catalog for source-pinned Lean proof states. Extract theorem/context/tactic/next-goal episodes, verify complete kernel replay and assumptions, split by theorem/dependency family, and compare independent subgoal queries versus full proof traces. No Lean executable was available in this run, so no formal proof claims or Lean data admitted.
- For a real autoregressive learner, keep original model snapshots untouched, operator resource caps, rights and contamination gates, actual subword counts, and general-language retention. Do not infer an allocation to the next 100M Baby Goblin tokens from these finite-state tasks alone.

## Reproduce and audit

```sh
for f in register stack pointer game; do
  for s in 900 901 902; do
    python training/synval/machine_campaign.py --family "$f" --seed "$s"
  done
done
python training/synval/machine_campaign.py --family register --seed 90 --caps 2048
python training/synval/machine_campaign.py --family game --seed 90 --caps 2048
```

All 12 family/seed jobs exited zero; 24 trajectories, 48 training marks and 1728/1728 policy rows checked. Two smoke tests returned 288/288 policy rows and four training marks. Python compilation passed. Budget assertions check cap maximality, exact shifted positions, example counts, output targets, per-length exposure, query count, generated tokens, chunk coverage and metric consistency. Local source hashes match staged Git blobs: machines.py cbd3281031d383be272025de01b85828ed81da27; machine_campaign.py b6bcb995aea345a392655830199db77e9c65d431; reused prefix.py 8f578e343965728ecb767eab9f8635c1c8657d80 and SYNVAL-12 controller sources. Local worker elapsed 21.99–26.27 s, four concurrent single-thread workers; 297.38 s summed worker elapsed (not measured total CPU utilization). The preceding SYNVAL-12 commit passed general hosted CI and dedicated smoke. Repository-wide pytest/Ruff not run locally; updated hosted checks pending. No raw generated outputs, checkpoints, private evaluation roots or production model changes committed.

Limitations: 4 finite public task families, 3 seeds each, no private holdout or cross-domain transfer measurement, deterministic replay rather than game strategy, equal input budget but different completion counts, calibration costs, noisy evaluation and rare target states. No statistical significance claim.
