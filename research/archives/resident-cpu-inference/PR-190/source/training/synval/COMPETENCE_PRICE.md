# SYNVAL-20: competence-conditioned prices and an encoding qualification result

30 November 2026. Offline CPU public development experiments. PyTorch 2.10.0+cpu, deterministic one-thread workers (four concurrent), no production checkpoint, paid model or external corpus. Stage A: four paired seeds, two shared-lane pilot curricula, two checkpoint marks and four continuation policies at two continuation marks. Stage B/C: matched-capacity dedicated mathematical encoding experiment, four initial and four fresh paired seeds. No real Lean kernel verification.

## Task and representation

The prior SYNVAL-19 modular equation learner failed even under dedicated training. This experiment changes the math representation and restricts the multiplier family to 1 or 4 modulo 5 at every affine stage; therefore its math difficulty is related to, but not identical to, the previous task. A word of d inverse operations takes the right-hand side g as the initial value and applies each (a,b) in execution order by x <- (x-b)*a^(-1) mod 5. Independent verification enumerates every possible initial solution and forward-composes the affine maps in reverse order, requiring a unique matching solution. All five right-hand sides occur for each coefficient word. Register operations are the earlier two binary register set, clear, XOR and swap maps, checked against an independently structured update at every prefix. Register depth d contains 2d elementary operations.

Each record has BOS, lane token, explicit depth, fixed prefix padding (a learned ordinary symbol, not masked), initial state, operation symbols, QUERY, answer, EOS. Always 12 shifted positions and two completion targets. Answer is generated greedily, fed back to predict EOS, and counted correct only if both the expected answer and EOS occur. All shifted positions receive next-token CE. No gold intermediate states at inference. The model can access the entire supplied equation word.

Root partition by whole operator word; all initial states grouped. New fixed public salt:

| Lane/depth | Train roots | Dev roots | Test roots | Variants per root |
| --- | ---: | ---: | ---: | ---: |
| Math 1 | 10 | 0 | 0 | 5 |
| Math 2 | 75 | 12 | 13 | 5 |
| Math 3 | 750 | 125 | 125 | 5 |
| Register 1 | 16 | 0 | 0 | 4 |
| Register 2 | 192 | 32 | 32 | 4 |
| Register 3 | 768 | 128 | 128 | 4 |

10,734 independently checked context records per build. Primitive tables are exhaustive in-distribution train support, not held-out primitive generalization; the endpoint-only pilot does not train on those depth-one/two formats. Larger depth splits are disjoint within each lane/depth, but shorter subwords and algebraically equivalent compositions may recur. Public partitions and two related finite-state task domains are not sealed real-world confirmation. A train-only initial-state/final-two-symbol frequency baseline (pooled available training lengths, even when the endpoint pilot does not see them) yields dev math depth2/depth3 13.333/11.040%, register 65.625/50.391%; test math 9.231/13.600%, register 52.344/46.875%. Uniform guessing on math has expected 20%; do not use the below-chance suffix heuristic as proof of learning.

Competence gate, fixed before the main sweep: exhaustive depth-one strict >=95%; dev depth-two >= max(80%, suffix baseline +10 pp); dev depth-three >= max(65%, suffix baseline +10 pp). This is an operational gate for the full direct interface, not a proof of algorithmic generalization. All failed gates retained.

## Stage A: shared model and conditional prices

Shared 20,950-parameter causal GRU LM, vocab 22, embedding 32, hidden 64. AdamW .003 pilot, batch 64, 32 examples from each lane, independent lane RNG streams. Paired initial weights and sample-stream prefixes. Endpoint pilot always uses depth three. Ladder pilot cycles depths 1/2/3 with equal step exposure (it is an interleaved prerequisite curriculum, not staged mastery training). Pilot marks 512 and 2048 steps (393216 and 1572864 processed positions). At late ladder mark examples per lane by depth [21856,21856,21824]; endpoint [0,0,65536].

At each mark score development and freeze gate-based choice before final scoring; fork the same pilot weights and AdamW moments with lr .0003. Branch quotas:
- uniform: 32/32 math/register, both depth 3;
- math: 48/16, both depth 3;
- register: 16/48, both depth 3;
- primitive_math: 48/16, math cycles 1/2/3, register depth 3.
All branches run 256 updates, scored at 64/256 (49152/196608 positions, 4096/16384 examples, 8192/32768 completion targets). No-op is the unchanged checkpoint. Quotas change both lane exposures, so finite effects are not isolated marginal per-lane token prices. The fixed gate heuristic selects primitive_math if math fails, else register if register fails, else uniform. It is a diagnostic selector, not a cost-matched policy: its one screen costs 1439 queries or 17268 positions, excluded from the branch training caps. The heuristic always selects primitive_math in this run.

Mean strict test accuracy (%; d1 exhaustive training support) across seeds 1700–1703:

| Pilot | Steps | Math d1 | Math d2 | Math d3 | Register d1 | Register d2 | Register d3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Endpoint | 512 | 19.50 | 17.69 | 20.00 | 39.06 | 44.92 | 47.31 |
| Endpoint | 2048 | 16.00 | 21.15 | 20.16 | 43.36 | 51.95 | 98.63 |
| Ladder | 512 | 21.00 | 19.62 | 20.16 | 42.58 | 40.04 | 43.55 |
| Ladder | 2048 | 24.50 | 23.46 | 20.92 | 92.97 | 78.71 | 75.78 |

Math direct gate passes 0/16 pilot marks; register 2/16, both at late ladder (seeds 1700,1703). Late ladder development means d1/d2/d3: math 24.50/22.50/21.60, register 92.969/89.258/75.684%. Endpoint late dev register d3 98.096% but fails shorter queries. The ladder trades some complete-problem accuracy for short-query competence. Math remains around chance despite reordered inverse maps and prerequisite examples. No qualified shared math checkpoint exists here.

Define long utility as equally weighted strict test math d3 and register d3, not a general competence score. Gains are mean paired differences over the same starting checkpoint, in percentage points. Divide by branch training positions in millions for finite utility gain per million positions; no intrinsic semantic price claimed. Retention loss is mean max(0,pilot accuracy-new accuracy) over all six depth/lane cells and seeds. Complete results (gain pp at 64 and 256 updates):

| Pilot | Mark | Uniform | Math | Register | Primitive math |
| --- | ---: | --- | --- | --- | --- |
| Endpoint | 512 | +1.0919 / +1.0319 | -.3156 / +.8568 | +.8724 / +1.4293 | +.1065 / +.3906 |
| Endpoint | 2048 | +.0530 / +.3306 | +.2418 / +.3306 | +.4418 / +.0395 | -.1777 / -.1203 |
| Ladder | 512 | +2.0284 / -.0647 | -.2662 / +1.0254 | +.2774 / +1.7134 | -.3286 / +.3418 |
| Ladder | 2048 | +1.5451 / +2.4131 | +1.1210 / +1.4851 | +1.3542 / +2.3220 | +.9966 / +1.6139 |

At 256 updates, finite gain pp per million training positions:

| Pilot/mark | Uniform | Math | Register | Primitive math |
| --- | ---: | ---: | ---: | ---: |
| Endpoint 512 | 5.2484 | 4.3581 | 7.2696 | 1.9868 |
| Endpoint 2048 | 1.6816 | 1.6816 | .2007 | -.6117 |
| Ladder 512 | -.3290 | 5.2154 | 8.7148 | 1.7385 |
| Ladder 2048 | 12.2738 | 7.5537 | 11.8101 | 8.2090 |

Mean retention loss pp at 256:
endpoint 512 .5709/.6488/.6929/1.2567; endpoint 2048 .8014/.4190/.8565/2.1763; ladder 512 .6879/.6878/.3120/1.3443; ladder 2048 .2543/.3562/.5811/.3893 (uniform/math/register/primitive_math). The primary math lane never qualifies, so this price cannot value competent math tokens. The changes in long utility mainly concern register performance. Gate-based prerequisite allocation does not win any of the four group means at final branch budget. Failures alone do not show what training allocation is learnable. No statistical significance claim. As the later gate diagnostic failed to select a better curriculum, do not deploy it.

## Stage B/C: dedicated mathematical representation control

Exploratory follow-up after Stage A's math gate failure. Same exact math roots, depths, output format and oracle. Dedicated 21,920-parameter LM with vocab 32 in both arms; same embedding/GRU/head dimensions and paired initialization, AdamW .003 throughout, batch 64 all math and cyclic depths 1/2/3, paired sampled examples. Two encodings:
- pair: raw two symbols (a,b) per inverse operation;
- atomic: one unique operation token 22+5*(a==4)+b and a fixed ordinary PAD symbol. Same total sequence length, no masked positions, same semantic operation and labels. The extra symbol is deterministic, and its loss is part of full CE. Vocabulary capacity is matched, but symbol entropy and token semantics change: this is a representation/curriculum intervention, not an isolated mechanism study.

Initial cohort seeds 1700–1703, marks 512 and 2048. Fresh seeds 1710–1713, fixed encoding comparison with marks 2048 and 4096. The doubled cap is exploratory, chosen after seeing initial primitive gains; fresh seeds do not constitute independent task-family confirmation. Measure direct queries and iterative math d2/d3: reset recurrent state at each one-step query, feed only model's previous predicted state; every step must emit a valid state and EOS. Invalid state substitutes a dummy clamped state solely to retain fixed accounting, with strict outcome already failed. Each iterative d-stage example costs 12*d processed inference positions and 2*d generated tokens, versus 12 positions and two generated tokens for direct. No oracle state fed to either inference method.

Means (% strict), four seeds per cohort:

| Cohort | Encoding | Positions | Primitive | Direct d2 | Direct d3 | Iterative d2 | Iterative d3 | Direct gate passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | Pair | 393216 | 20.00 | 20.00 | 20.04 | 20.00 | 20.00 | 0/4 |
| Initial | Atomic | 393216 | 21.00 | 19.62 | 20.00 | 20.38 | 20.00 | 0/4 |
| Initial | Pair | 1572864 | 22.00 | 20.77 | 19.92 | 20.00 | 19.88 | 0/4 |
| Initial | Atomic | 1572864 | 77.50 | 33.85 | 24.76 | 70.38 | 61.24 | 0/4 |
| Fresh | Pair | 1572864 | 26.00 | 20.38 | 19.64 | 24.23 | 22.20 | 0/4 |
| Fresh | Atomic | 1572864 | 65.00 | 20.38 | 20.68 | 53.08 | 46.56 | 0/4 |
| Fresh | Pair | 3145728 | 88.50 | 49.23 | 27.96 | 81.92 | 78.16 | 0/4 |
| Fresh | Atomic | 3145728 | 100.00 | 98.08 | 99.36 | 100.00 | 100.00 | 4/4 |

Fresh final individual seed strict d3 (direct/iterative, %):

| Seed | Pair | Atomic |
| --- | --- | --- |
| 1710 | 20.16/100.00 | 98.72/100.00 |
| 1711 | 50.72/100.00 | 100.00/100.00 |
| 1712 | 20.64/79.84 | 100.00/100.00 |
| 1713 | 20.32/32.80 | 98.72/100.00 |

Atomic final development primitive/d2/d3 100/97.083/99.20%; all clear gate. Pair final development 88.50/55.00/26.92%; none clear. For the fresh seeds, at 2048 updates both direct d3 modes remain near chance. At 4096, atomic direct d3 exceeds raw pair by 71.40 pp mean and wins all four pairs. Raw pair can learn individual maps (two seeds reach 100% iterative d3 despite weak direct), but the atomic encoding makes multistep direct composition far more successful under this budget. This is a robust within-task encoding qualification across fresh initialization seeds at the extended cap, not a general arithmetic theorem or an estimate of the marginal price of actual math/Lean data. No single-token encoding of an arbitrary Lean tactic is justified from this finite alphabet.

## Cost and audit

Main shared: 8 pilot trajectories (12582912 positions), 64 continuation trajectories (12582912 positions), 16 measured pilot marks and 128 branch marks. Dedicated initial: 8 trajectories (12582912 positions); fresh extension: 8 trajectories (25165824 positions), 32 encoding marks combined. Total 88 training trajectories, 176 measured marks and 62914560 processed training positions. Two local smoke tests: 8 branch rows plus two pilot marks, and two encoding rows. Physical screening and evaluation extra; Stage A development 16*17268 positions, test (16+128)*17328 positions. Stage B/C one dev/test mark including iterative diagnostics = 65700 positions, 32 marks. These symbolic position counts exclude exact verifier operations, full wall time and hardware FLOPs; input-position charges are not a common unit for real backward/forward cost or teacher-generated text.

All 12 full seed jobs exited successfully, no stderr. Independent aggregation audit recomputed expected mark coverage, token/example exposure, strict <= format, gate choice, and iterative query accounting. Local workers shared four CPU cores: main 40.37–53.66s each, initial encoding 18.87–25.88s, extension 43.56–54.35s; not aggregate CPU time. Python compile and both smoke tests passed. Local Git blobs competence_price.py ef626d1a627973aba0e3c0db18db89c4f55e96f0 and math_encoding.py f575d58b7762a8c4e9a8e642f11a9c714f3bfb99 match staged sources. Local SHA256 5312fd6f90eb68a72ee23ca5e06468f394003de921cf12d79df2846677cd49db and c069d5b1aaefa0831c63759ef93fae224b7311374c935247d4cb4274b9de764e. Prior SYNVAL-19 hosted pytest and CPU smoke passed, Ruff failed on import order in cross_competence.py; fix the exact reported import order here. No local full-repository pytest/Ruff, new hosted checks pending. No raw generated reports, weights or hidden seeds committed.

## Next gate

The representation control supplies a genuinely qualified dedicated mathematical starting point. Rebuild those atomic checkpoints and test continuations prospectively on new composition lengths and independently generated operation families, including the original raw coefficient interface; do not assume atomic skill transfers to the raw representation. Compare balanced direct, primitive, mixed, same-length shuffled control, and an encoding bridge with exact matched budgets and unchanged pilot. Test gate-qualified mixed math/register training before estimating cross-domain prices. For real proof states use pinned Lean environments, verified tactic/state/goal transitions, theorem-family custody and independent downstream utility/retention. An atomic representation for a small known operation alphabet is not an arbitrary proof tokenizer. No production allocation change.

## Reproduce

```sh
for s in 1700 1701 1702 1703; do
  python training/synval/competence_price.py --seed "$s"
  python training/synval/math_encoding.py --seed "$s"
done
for s in 1710 1711 1712 1713; do
  python training/synval/math_encoding.py --seed "$s" --marks 2048 4096
done
python training/synval/competence_price.py --seed 90 --marks 2 --doses 2
python training/synval/math_encoding.py --seed 90 --marks 2
```
