# SYNVAL-21: mathematical compactification and representation bridges

30 November 2026. Public deterministic CPU development study. Rebuild four qualified SYNVAL-20 atomic mathematical pilots (1710–1713), then compare seven continuations at two measured budgets. All four reproduce every original atomic development and test metric exactly. All four qualify. 28 continuation trajectories, 56 audited continuation marks, four rebuilt pilot marks, seven smoke marks. No production data, Lean kernel or paid teacher.

## Task, custody and encodings

Reuse the exact SYNVAL-20 math operation family over F5: inverse affine operation x <- (x-b)/a, a in {1,4}, b in {0,1,2,3,4}; input operation words of depth 1–3, complete word root splits and all five starting states grouped. Each record has 12 shifted positions and two completion tokens, state answer and EOS. Atomic encoding uses one of ten operation tokens plus a deterministic ordinary PAD symbol per operation; raw pair encoding uses the original coefficient tokens. Same sequence length and 21,920-parameter, 32-symbol causal GRU in all arms. All shifted positions get loss. The prior pilots only see atomic operation notation. The representation change is a learned symbol-interface change, not a change to the equation being solved.

New expansion uses multipliers 2/3 as well, sampling only words containing at least one such multiplier; the original restricted and expanded words are disjoint by construction. All ten new one-step maps are available for training and in-distribution primitive scoring. At depth 2 there are 300 expanded words, 225 train/75 test; depth 3 sample 1024 expanded words, 768 train/256 test. Each word has five state variants. All labels are independently checked by enumerating forward solutions through record(). The expanded primitive evaluation is an exhaustive train-table check, not held-out evidence. No new symbol rows are added to the existing atomic vocabulary; expanded training and direct inference use raw coefficient pairs.

Long assessment: 128 new deterministically sampled whole words at each depth 4/6/8 and for each restricted/expanded family (640 examples per cell). None of these whole words appear in any training pool. All include every initial state. Some shorter subwords and equivalent affine maps recur by mathematical necessity. Evaluate the independently checked vectorized inverse execution and reverse forward reconstruction; assert both agree. Public family/word seeds are not sealed external evidence.

## Continuation design

Exact rebuild: 4096 updates of atomic-only depth 1/2/3 cyclic training, batch64, AdamW .003, original seed and sample stream. Same gate as SYNVAL-20: exhaustive primitive >=95%, dev d2 >=80% and d3 >=65%, plus margins over suffix shortcuts. Score and record the gate, then branch. All four reproduce the previously reported scores and qualify; no seed exclusions. Smoke deliberately permits an undertrained pilot and reports gate failure.

Each continuation clones the exact same pilot weights and optimizer state within seed, changes LR to .001, uses paired independent atomic/raw sampling streams and resets the depth cycle. Train 1024 updates, evaluate after 256 and 1024. All arms use 64 examples/update and the same 768 shifted positions/update.

| Arm | Atomic half | Other half |
| --- | --- | --- |
| atomic | all 64, cyclic depths 1/2/3 | none |
| raw | none | all 64 raw restricted, cyclic |
| mixed | 32, cyclic | 32 raw restricted, cyclic |
| primitive | 32, cyclic | 32 raw restricted, only depth 1 |
| endpoint | 32, cyclic | 32 raw restricted, only depth 3 |
| sham | 32, cyclic | 32 raw restricted, cyclic, circularly rotate answer tokens within the batch |
| expand | 32, cyclic | 32 expanded raw, cyclic |

All depths in cyclic schedules use the same phase; identical matched budget, architecture and output targets. Sham preserves the distribution of raw answer tokens in each batch and raw prompt distribution while corrupting the prompt/answer association. It may preserve a correct label by coincidence. Sham is a disposable negative control, not admissible synthetic training data. The primitive and endpoint arms match raw exposure and atomic rehearsal; their difference is the raw task depth. All branches use full autoregressive CE rather than completion-only supervised loss. This is a finite replay reallocation, not isolated per-token causal value for natural-language mathematical data.

| Mark | Processed positions | Examples | Completion targets |
| --- | ---: | ---: | ---: |
| 256 | 196608 | 16384 | 32768 |
| 1024 | 786432 | 65536 | 131072 |

## Learned interface transfer

Mean strict accuracy across four paired seeds (%). A1/A2/A3 refer to original atomic queries, R1/R2/R3 to raw restricted queries, I3/I8 to raw iterative execution on the original d3 test and new restricted d8 words. Correct state and EOS required. All models assessed in both interfaces. Primitive scores are exhaustive in-distribution tables. No-update = rebuilt original checkpoint.

| Arm | Mark | A1 | A2 | A3 | R1 | R2 | R3 | I3 | I8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No update | 0 | 100 | 98.077 | 99.360 | 19.000 | 20.769 | 17.800 | 20.040 | 20.000 |
| atomic | 256 | 100 | 98.462 | 100 | 18.500 | 20.000 | 18.320 | 20.160 | 20.000 |
| raw | 256 | 45.000 | 33.846 | 25.720 | 37.500 | 19.615 | 19.760 | 24.640 | 20.430 |
| mixed | 256 | 100 | 96.923 | 98.960 | 36.000 | 20.000 | 19.520 | 22.560 | 20.508 |
| primitive | 256 | 100 | 98.077 | 99.640 | 99.500 | 20.385 | 16.480 | 98.640 | 96.445 |
| endpoint | 256 | 100 | 96.923 | 98.920 | 17.000 | 20.769 | 20.160 | 19.880 | 19.883 |
| sham | 256 | 100 | 98.077 | 99.120 | 18.000 | 18.462 | 19.480 | 19.800 | 20.078 |
| expand | 256 | 100 | 98.077 | 99.040 | 18.000 | 18.846 | 19.480 | 20.520 | 19.883 |
| atomic | 1024 | 100 | 98.462 | 100 | 19.000 | 20.385 | 18.080 | 19.960 | 20.000 |
| raw | 1024 | 42.000 | 31.538 | 24.920 | 77.000 | 25.385 | 20.960 | 59.120 | 44.609 |
| mixed | 1024 | 100 | 96.923 | 99.720 | 82.500 | 25.000 | 20.960 | 62.800 | 41.250 |
| primitive | 1024 | 100 | 98.462 | 99.920 | 100 | 18.846 | 17.320 | 100 | 100 |
| endpoint | 1024 | 100 | 98.462 | 99.920 | 15.000 | 19.615 | 19.880 | 19.560 | 20.039 |
| sham | 1024 | 100 | 98.846 | 99.840 | 15.000 | 20.769 | 19.440 | 19.880 | 19.922 |
| expand | 1024 | 100 | 99.231 | 99.920 | 14.000 | 18.846 | 19.880 | 20.920 | 19.805 |

Primitive bridge raw I8 per seed 1710/1711/1712/1713 at 256: 100/85.78125/100/100%. At 1024 all four score 100% on the raw primitive table and raw iterative d3 and d8. Their original atomic d3 scores are 100/100/100/99.68%. At the early mark the one imperfect primitive table has 98% accuracy; the remaining three are perfect. The full raw-only arm severely degrades the atomic interface. Mixed and endpoint arms preserve it, but fail to acquire the same raw primitive skill in this budget. Primitive supervision is more efficient for the particular learned interface and external compositional inference. Raw direct d2/d3 remain around chance even for primitive bridge. The result does not establish fluent direct multistep coefficient reasoning.

## Exact compactification and inference work

For each forward operation F_i(x)=a_i*x+b_i mod 5, an inverse execution word applies F_i^(-1) in supplied order. Its corresponding forward composite has coefficients A,B, obtained by reverse iteration A <- a_i*A; B <- a_i*B+b_i modulo 5. The resulting inverse query is x <- (g-B)/A. The verifier independently checks that the compact map and the uncompressed execution give identical targets on every assessed initial state. This is an exact algebraic quotient computed by a deterministic external routine, not a compression the neural model discovers. It performs O(depth) symbolic map updates before the model sees a one-operation prompt. An exact solver could also directly compute the answer without the LM. This is a sufficient-representation/interface diagnostic rather than a competitive numerical solver.

Compare:
- balanced chunks of at most three operations, querying the model sequentially with its own prior predicted state;
- one-operation queries, using every model-predicted intermediate state;
- exact quotient, one model query with the composed affine coefficients. Old restricted coefficients may be translated by the known deterministic compiler to their atomic symbol; this requires no learned raw parser. Unsupported expanded atomic maps abstain and count as failures in the unconditional accuracy.

Every query consumes 12 model input positions including the emitted answer fed back for EOS, and two generated tokens. If the model emits an invalid state, clamp a dummy state for accounting but strict success is false thereafter; no oracle answer feedback. For d8, three balanced queries cost 36 positions and six generated tokens, eight one-step queries cost 96 positions and 16 generated tokens, quotient costs 12 positions and two generated tokens when supported, plus eight affine updates. Symbolic work is not free and the counts are not measured FLOPs or latency.

Restricted long-word accuracy, means (%):

| Starting/continuation model | Depth | Atomic chunks | Atomic iterative | Atomic quotient | Raw chunks | Raw iterative | Raw quotient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot | 4 | 98.750 | 100 | 100 | 19.766 | 20.195 | 18.867 |
| Pilot | 6 | 98.203 | 100 | 100 | 16.367 | 20.078 | 20.078 |
| Pilot | 8 | 97.187 | 100 | 100 | 17.188 | 20.000 | 18.750 |
| Primitive, 256 | 8 | 98.594 | 100 | 100 | 14.648 | 96.445 | 99.648 |
| Primitive, 1024 | 4 | 98.945 | 100 | 100 | 20.313 | 100 | 100 |
| Primitive, 1024 | 6 | 99.570 | 100 | 100 | 16.250 | 100 | 100 |
| Primitive, 1024 | 8 | 99.375 | 100 | 100 | 15.938 | 100 | 100 |

The exact compiler is an already-perfect restricted-domain control at zero continuation cost. It remains the correct engineering default when a trusted algebraic compiler exists. The learned raw primitive bridge supplies a second interface and can be composed without compiling the entire word. The quotient can reduce recurrent positions for d8 by 8x relative to single-operation execution; this is a position-count reduction, not a measured total compute speedup or a generic compactification theorem for proofs.

At final mark all arms other than raw-only have 100% atomic quotient and atomic iterative d8 accuracy; raw-only falls to 41.875% quotient and 20.508% iterative. Its atomic chunk accuracy is 20.312%. Rehearsal preserves the learned interface.

## Expanded algebra and coverage

Mean expanded raw accuracy (%) at 1024 updates, d1 exhaustive new maps, d2/d3 held-out expanded words:

| Arm | New primitive | New direct d2 | New direct d3 | New d8 raw iterative | New d8 raw quotient |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 19.500 | 19.467 | 19.141 | 20.000 | 18.672 |
| atomic | 18.500 | 20.267 | 19.473 | 20.000 | 18.516 |
| raw | 21.000 | 20.600 | 19.805 | 19.961 | 51.016 |
| mixed | 21.500 | 20.067 | 20.254 | 19.961 | 53.359 |
| primitive | 18.000 | 19.400 | 18.867 | 19.570 | 60.234 |
| endpoint | 20.500 | 20.467 | 20.371 | 20.039 | 17.969 |
| sham | 23.500 | 21.133 | 20.215 | 19.844 | 18.906 |
| expand | 62.000 | 19.533 | 20.039 | 20.195 | 38.320 |

Expanded replay learns part of the new primitive table but leaves direct and iterative expanded composition around chance. New a=2/3 maps cannot in general be represented in the restricted ten-operation atomic alphabet. An expanded word may nevertheless compose to a restricted map. For expanded d4/d6/d8, coverage of the old atomic compiler is 42.1875/45.3125/51.5625%; the original model has exactly that unconditional accuracy and 100% conditional accuracy on supported examples. Unsupported words abstain rather than claiming correctness. At d8 this means 330 of 640 examples can use the old atomic alphabet, charging 3960 model positions and 660 generated tokens rather than 7680/1280 for all examples. Every example still requires eight symbolic updates. The primitive-bridge raw quotient scores 60.234% on expanded d8 (all maps queried), despite chance-like expanded primitive competence: a large subset collapses to known maps. That score cannot be treated as generalization to new multipliers.

## Cost, audit and limits

Rebuilt pilot training 4*4096*768 = 12,582,912 positions; 28 full continuations 28*1024*768 = 22,020,096; total 34,603,008 processed training positions, not including smoke or inference. All runs are one-thread CPU workers, four concurrent, elapsed 56.43–94.49 seconds per worker, not aggregate CPU utilization. All four worker jobs exit zero with empty stderr. All 56 continuation marks independently audited for unique arm/mark coverage, exact quota counts, query/generated-token accounting, valid score ranges and abstention coverage. All four original dev/atomic test scores compare exactly to prior locally saved SYNVAL-20 reports. Final source compile passed. Seven-row smoke passes accounting, intentionally fails pilot competence; exact non-timing smoke replay after import-order cleanup. Executed original Git blob d30e8a35ac971972339bf51f688244e0b4ed2f31; final source blob 139e32fe6c4c4d5c4f739d736f64883964457628 differs only by import order, SHA256 8c576953b569f0e914fefee3059d95d52c0f7244232257afd26603983845b529. Reused source blobs math_encoding.py f575d58b7762a8c4e9a8e642f11a9c714f3bfb99 and competence_price.py ef626d1a627973aba0e3c0db18db89c4f55e96f0 match master. Previous SYNVAL-20 general CI and dedicated CPU smoke both passed. Full repository pytest and Ruff not rerun locally; new hosted checks pending. No raw reports or weights committed.

These are four reused qualification seeds on one finite mathematical system, with new long words and a related expanded operation family, not independent theorem-family generalization. No direct d4+ full-length query is evaluated: the supported query format explicitly handles depths 1–3. The long result is externally orchestrated composition, not learned selection of a decomposition. No actual Lean proof-state or general-language retention result. No significance claim or production corpus allocation.

Next qualify the full 20-map affine alphabet via a new atomic encoding or explicit primitive expansion while preserving old competence; compare exact compilation, learned canonicalization with an independent verifier, and raw primitive bridges at matched costs. Introduce independently checked proof-state transitions beyond the finite affine group before drawing Lean or production conclusions. The useful principle is to compare a trusted sufficient representation, primitive competence, and direct reasoning as separate learning/inference tasks.

## Reproduce

```sh
for s in 1710 1711 1712 1713; do
  python training/synval/bridge.py --seed "$s"
done
python training/synval/bridge.py --seed 90 --pilot 2 --marks 2
```
