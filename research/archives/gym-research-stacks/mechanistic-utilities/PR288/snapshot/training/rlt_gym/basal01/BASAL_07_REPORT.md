# BASAL-07: heterogeneous primitive routing

Frozen [protocol](https://github.com/MoralityLabAI/DataGoblin/blob/cad0f9f81836e871458bd6b23b1ce152aa2c5a63/training/rlt_gym/basal01/BASAL_07_PROTOCOL.md). CPU V8 primary execution: 21 fits (seven arms x three fresh initialization seeds), 3,072 Adam updates each, 64,512 total. Sampled finite difference checks for all seven arms passed; worst absolute discrepancy 4.447e-11. No native transformer, GPU or paid inference.

## Scope and custody

Six scalar Boolean operations: XOR, AND, OR, COPY, NOT, CARRY (three-input majority). The independent exact bit interpreter generates all state targets. Train 384 distinct canonical programs of length 3..6, covering all 48 primitive truth entries; exclude ordered pairs XOR->CARRY, NOT->AND, COPY->XOR, OR->NOT. Four disjoint public eval strata of 128 roots each: allowed adjacency length 6, excluded adjacency length 6, excluded adjacency length 13, allowed adjacency length 13. All 896 input keys are unique, ignoring alias and polarity changes. A complete truth table identifies each operation; the episode alias lookup and polarity normalization are supplied by the interface. All models see the canonical descriptor and operands. The router learns to map six distinct descriptors to six operations; it does not infer arbitrary new primitive semantics or learn to decode the randomized codebook. No lane permutations in this scalar experiment.

Unified cell: 105 learned parameters. Router: 54 trained parameters plus 41 frozen XOR parameters (source terminal weights from BASAL-05, pinned via BASAL-06 source record); remaining five operations are explicit multilinear Boolean extensions. Thus the library is hybrid and has a strong supplied algorithmic bias. Training uses a differentiable soft mixture; hard argmax routing is the main evaluation. Oracle hard routing verifies all six library truth tables and gives 100% exact and whole-trace on every suite. No learning of the five analytic primitives.

Each state-supervised arm uses 13,960 step evaluations and 3,072 updates. Terminal/sparse arms use 3,072 scalar target exposures each; dense arms use 13,960. Route-label supervision uses 13,960 categorical target exposures and no recurrent state loss, so target types differ. Soft router training evaluates 83,760 primitive branches versus 13,960 unified cell calls; branch costs differ and actual FLOPs/runtime are unmeasured. Equal updates/labels are not equivalent to compute matching. Three paired seeds, shared eval roots, no dev selection or statistical significance claim.

## Registered results

Final accuracy (%) averaged over three fits, 384 root evaluations per stratum and arm. Each entry exact / whole trace.

| Arm | Allowed 6 | Excluded 6 | Excluded 13 | Allowed 13 |
| --- | ---: | ---: | ---: | ---: |
| Unified terminal | 89.06 / 71.35 | 88.80 / 64.58 | 91.93 / 52.08 | 92.97 / 55.21 |
| Unified sparse | 95.05 / 86.46 | 96.09 / 89.84 | 97.14 / 77.86 | 94.27 / 74.74 |
| Unified dense | 100 / 100 | 100 / 100 | 100 / 99.74 | 100 / 99.74 |
| Router terminal | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| Router sparse | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| Router dense | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| Router labels | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |

All 12 router fits attain perfect final, whole trace and routing accuracy on all four strata, both hard and soft rollout. Hard local truth counts 48/48 in all 12 fits. The absolute gate on the dense router passes; the registered 10 pp final advantage over dense unified fails at ceiling (gain zero). The sparse unified arm improves excluded length-13 final accuracy by 5.21 pp and whole-trace by 25.78 pp over the equal-label terminal arm. Dense unified achieves 48/48 local entries in every seed, but one of 384 length-13 excluded traces and one of 384 allowed traces have a prefix error; the final answer is still correct. Local truth checks at discrete states alone do not establish continuous-state correctness.

At update 64 on the excluded length-13 stratum:

| Arm | Final (%) | Whole trace (%) | Route (%) |
| --- | ---: | ---: | ---: |
| Unified terminal | 62.76 | 0.26 | n/a |
| Unified sparse | 60.42 | 0 | n/a |
| Unified dense | 64.58 | 0.52 | n/a |
| Router terminal | 77.60 | 18.49 | 44.41 |
| Router sparse | 75.52 | 15.63 | 44.55 |
| Router dense | 78.91 | 19.01 | 50.06 |
| Router labels | 85.16 | 32.55 | 66.63 |

Final accuracy substantially exceeds routing and whole-trace accuracy early in training. Operations such as COPY or constant-output AND/OR transitions can overwrite previous errors. Explicit route labels give faster routing in this pilot, at the cost of privileged categorical targets. This is a useful caution about scoring terminal performance as a mechanism metric.

## Declared-site interventions

The symbolic oracle selects the first site with an alternate operation that changes the immediate state and whose effect survives to the final state; a distinct same-output alternate must also exist. All 512 eval roots qualify. The selection deliberately conditions on endpoint-live sites, so the contrast is not an estimate of an average random intervention effect or typical robustness. The hard router is patched at exactly that instruction, with the target alternate, same-output sham, or actual route. All other execution is unchanged.

Across 12 router fits x 512 shared roots = 6,144 paired sites (512 distinct programs):
- Clean and actual-route forced runs: 6,144/6,144 correct.
- Contrast route: 6,144/6,144 immediate changes, 6,144/6,144 endpoint changes, zero correct endpoints.
- Same-output sham: zero immediate or endpoint changes, 6,144/6,144 correct endpoints.

These results validate causal semantics of the supplied execution interface and learned routing in this toy library. They are not matched-norm activation interventions, evidence of a discovered internal decomposition, or native BPD component attribution. Route truth and intermediate state are directly readable because the architecture exposes them.

## Interpretation and next stage

The library can be composed from terminal supervision because descriptors are distinct, gates share parameters, primitives already implement the operations, and training covers all local inputs. A final-only objective need not identify a computation in general: the unified model's endpoint accuracy hides substantial prefix errors. Sparse state targets improve mechanism accuracy without increasing scalar target exposures. The dense unified model nearly matches the hybrid library, so the data do not establish an ultimate capability advantage for library routing.

Proposed BASAL-08: remove the externally resolved descriptor lookup, expose a randomly permuted alias codebook only through bounded calibration examples, and measure the information needed to identify operations. First enumerate version spaces over all six-op permutations with exact Bayes/ambiguity bounds; then train a context-conditioned router and compare with symbolic inference and a direct classifier that sees the same support. Hold out entire codebook permutations, support-set structures, and composition pairs. Include observationally equivalent aliases, missing support, counterfactual route swaps, sparse versus dense supervision, and matched-information controls. Report wrong-but-terminal-correct trajectories and retention of old primitive skills after adding a new operation. For native RLT transfer, use BPD's visit-indexed writer/reader records only with genuine activation access; no native model intervention has been run in BASAL-07.

## Reproduce

    node training/rlt_gym/basal01/basal07.mjs --check > basal07.json

Receipt includes frozen source provenance, all program roots, gradient checks, checkpoint curves, final per-program paths and routes, local truth tables, weights and intervention rows. Hosted replay pending at writing.
