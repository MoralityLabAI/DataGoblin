# BASAL-04: protected anchor capacity

Frozen primary protocol: [5b89478](https://github.com/MoralityLabAI/DataGoblin/blob/5b894781c2b26a310ff1d6b4dd932f95e3f1b5bc/training/rlt_gym/basal01/BASAL_04_PROTOCOL.md). Core executed in CPU V8: 60 fits, 92,160 Adam updates, three paired initialization seeds. Two architectures, five anchor capacities, two training arms. 680 recurrent parameters and 2,658 direct parameters; nominal inference linear MACs 2,560 and 2,544 (0.625% difference relative to recurrent). Training FLOPs, nonlinearities and parameter counts differ. Sampled central difference maximum errors 4.82e-11 recurrent, 7.03e-12 direct. All scores are public development. No native transformer or BPD decomposition.

## Exact finite ceiling and controls

For a uniform finite target set, observation consisting of donor D and protected anchor A, maximum exact accuracy equals sum over observations of the largest joint label mass. Exhaustive conditional counts and deterministic lowest-label tie decoder agree for each of 30 capacity/channel/anchor-mode conditions. Each partial condition enumerates 1,024 pairs; full condition 4,096 pairs. All learned accuracies respect their corresponding finite bound.

| Anchor bits | Partial intact | Full intact | Partial erased or donor-derived | Full erased or donor-derived |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1/16 | 1/64 | 1/16 | 1/64 |
| 1 | 1/8 | 1/32 | 1/16 | 1/64 |
| 2 | 1/4 | 1/16 | 1/16 | 1/64 |
| 4 | 1 | 1/4 | 1/16 | 1/64 |
| 8 | 1 | 1 | 1/16 | 1/64 |

The partial channel leaves upper nibble H intact and replaces lower nibble L by a uniformly independent word. The first b anchor bits are bits of L XOR H. For b<=4, every (donor,anchor) has exactly 2^(4-b) equiprobable target labels. At b=4, decode L=A XOR H. For b=8 the anchor also supplies H, so the donor is dispensable. Full substitution is independent of Y over the 64-word evaluation prior; b<=4 identifies 2^b equally populated classes, and b=8 identifies Y. A full-state substitution into the recurrent continuation is exact by construction: prepatch hidden state is the donor's reachable state after two visits using its own anchor. There is no recipient-dependent side channel other than the postpatch anchor. The direct decoder receives explicit donor bits and anchor, and the ceiling is valid for either model. The eight-bit threshold is specific to the selected code, which does not encode upper nibble until capacity 8; it is not a minimum over every possible coding scheme or an assertion that six information bits could never suffice on this 64-label prior.

## Primary learned results

Each accuracy is averaged over three training seeds. Per fit, clean n=64, partial n=1024, full n=4096, including unchanged donors. Anchor-conditioned paired rows are dependent; n=3 at model-fit level.

| Architecture | b | Clean-only clean (%) | Clean-only partial intact (%) | Mixed clean (%) | Mixed partial intact (%) | Mixed full intact (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| recurrent | 0 | 38.54 | 3.19 | 5.73 | 4.92 | 1.23 |
| recurrent | 1 | 16.15 | 2.08 | 0 | 0.36 | 0.15 |
| recurrent | 2 | 8.33 | 1.43 | 0 | 0.68 | 0.20 |
| recurrent | 4 | 7.81 | 1.76 | 0 | 0.39 | 0.10 |
| recurrent | 8 | 13.54 | 1.95 | 1.04 | 2.08 | 0.87 |
| direct | 0 | 100 | 6.25 | 99.48 | 6.25 | 1.56 |
| direct | 1 | 100 | 6.25 | 1.04 | 0.07 | 0.02 |
| direct | 2 | 100 | 6.25 | 0 | 0.03 | 0.01 |
| direct | 4 | 100 | 6.25 | 0 | 0.03 | 0.01 |
| direct | 8 | 100 | 6.25 | 0 | 0.07 | 0.02 |

Zero of ten registered clean-noninferiority/recovery comparisons pass. The exact ceilings demonstrate sufficiency of information at some capacities, not learnability. The recurrent learner has weak clean performance even without repair; its failure is not a cleanly isolated recurrence-specific repair effect. The direct clean-only learner copies donor inputs exactly on held-out clean words. For mixed direct models, intact parity information is associated with a catastrophic held-out group failure, while erased/donor anchors often restore the donor-copy 6.25% partial baseline. This is consistent with a non-generalizing dependence on the parity anchor; no mechanistic causal decomposition was conducted.

## Post-result diagnostics

Additional exploratory source: basal04_diagnostic.mjs. These are separate from the frozen primary outcome. Capacities 4 and 8 only, same seeds and fit hyperparameters.

* Seen scenario: repeat 24 original fits exactly, evaluate on 64 recipient words in four training upper groups. This is intentionally in-sample for recipient words, not additional independent training evidence.
* Factor-balanced scenario: 24 new fits, each upper group contributes 8 training, 4 reserved dev and 4 test words, with a separate fixed split seed 41205. Recipient labels are disjoint, but partial donor exposure during training can include evaluation recipient words. This changes multiple aspects of the distribution; it is not a clean causal isolation of upper-bit support.

| Scenario | Architecture | b | Clean-only clean (%) | Mixed clean (%) | Mixed partial intact (%) | Mixed full intact (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| seen | recurrent | 4 | 39.58 | 19.27 | 18.98 | 4.74 |
| seen | recurrent | 8 | 68.23 | 45.83 | 42.71 | 20.57 |
| seen | direct | 4 | 100 | 94.79 | 26.89 | 6.72 |
| seen | direct | 8 | 100 | 96.35 | 48.24 | 15.62 |
| factor-balanced | recurrent | 4 | 16.15 | 4.69 | 3.61 | 0.35 |
| factor-balanced | recurrent | 8 | 43.75 | 5.21 | 3.94 | 1.57 |
| factor-balanced | direct | 4 | 100 | 91.67 | 6.09 | 1.44 |
| factor-balanced | direct | 8 | 100 | 87.50 | 6.28 | 2.87 |

The seen direct eight-bit condition passes the numeric gate in-sample only. Balanced support recovers much of the direct model's clean accuracy but repair remains weak on new targets. For the factor-balanced partial prior, erased/donor oracle ceiling is 25%, because each high nibble has only four possible target low words. Intact partial ceiling remains 100%; full intact ceilings remain 25% and 100%. No diagnostic result qualifies a new recipe. The diagnostics repeat 36,864 original-fit updates and perform 36,864 additional updates on the balanced split; 108 total fit executions including 24 exact repeats, 165,888 update executions.

## Implication for continuous learning and BASAL-05 proposal

A curriculum should target the missing algorithm, not simply deliver a high-information channel. Here the verifier can supply the exact local XOR reconstruction rule, supervised intermediate syndrome bits, and an isomorphism-preserving relabeling suite that separates memorization from systematic transfer. Before fitting, register a factorial split with comparable information ceilings and explicit coverage of all local truth-table entries, plus structurally novel compositions. Compare terminal-only repair against verified local algorithm traces at matched examples/updates and report separate measured compute and label budgets. Include exact symbolic inverse as a positive control, a learned direct decoder and recurrent learner; compare repair with clean and erased anchors. A shared per-bit local decoder with explicit XOR-compatible features is a useful architectural positive control, not evidence of emergence. The original high-group holdout should remain a stress test; these public outcomes cannot be reused as confirmatory evidence.

Reproduce:

    node training/rlt_gym/basal01/basal04.mjs --check > basal04.json
    node training/rlt_gym/basal01/basal04_diagnostic.mjs > basal04_diagnostic.json

Receipts contain per-fit training counts and per-target aggregated outcomes, not trained weights or individual prediction records. Hosted replay pending at report writing. Fixed anchor design, one corruption family, 3 seeds, unequal parameter and training compute budgets, no native RLT. Input reinjection, norm perturbation sweeps, and explicit repair trace training remain outstanding.
