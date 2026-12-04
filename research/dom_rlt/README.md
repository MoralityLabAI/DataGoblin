# DOM-RLT mechanism acquisition

The [unchanged research bundle](history/REPORT.md) contains DOM-RLT-01 and DOM-RLT-02 plus the frozen design hashes and 1,314 training pairs. [verify.py](verify.py) independently verifies labels from a finite transition table and compares all 36 re-fits with the archived results. Both independent replays passed. [Windows replay receipt](history_replay.json) [Linux CI replay receipt](history_ci_replay.json)

The [development report](RESULTS.md) records the 72-fit null and the decision to leave confirmation unrun. The [claim ledger](CLAIMS.md), [finite-world propositions](THEORY.md), and [development manifest](development.json) distinguish the historical results, mathematical claims and tested hypotheses.

## DOM-RLT-03 development protocol

Each sibling pair has two histories, a shared prefix node, distinct latent modes and a common query suffix. Original training roots are kept intact. Each pair is extended to four public suffixes using exact labels verified by both a forward transition table and an inverse lookup. The original two depth strata contain all 1,314 pairs. Inputs include only the graph, marks, initial node and actions. Prefix nodes, modes, alternative-mechanism answers and terminal labels stay in the objective or selector. Fit seeds are paired across all arms and split from corpus, calibration and test seeds. Probe calibration and development use distinct cycle-length families absent from the original train corpus. Suite hashes include generated source examples. Development is exploratory and is used for selection.

| Objective | Added to native terminal cross-entropy |
| --- | --- |
| Terminal | Zero auxiliary weight |
| Exact | Native node labels at every preceding transport visit |
| Mode | Explicit binary mode labels across the history prefix |
| Marginal | Query outcome from a neutral reference recurrence |
| Shared | Low-rank correction from a canonical path shared by siblings |
| Path | Same correction from each realized history |
| BPD | Realized-path correction projected into rank-four physical directions selected by clean margin derivative covariance |
| ECTL | Path objective with a compute-accounted adaptive selector |

The BPD arm adapts BPD's physical readout-sensitivity principle to the graph GRU boundary. A native factor decomposition of a LoopedTransformers checkpoint is a separate transfer experiment. [BPD passwise rank selection](https://github.com/MoralityLabAI/BPD/blob/97c64952053682a7bf623e38aaaa1e3a3ab1f9cf/mechinterp/bpd/experiments/nc08/PROTOCOL.md)

Direct, rectified (<code>1/(K−k)</code>) and flat coefficient-matched damping all produce one proposal per visit. The answer-state clock is a three-visit refinement of a frozen final transport state, using its own tied cell. The feedback cross trains the exact-supervision control and best direct predictive arm in each non-direct schedule, with only one clock's schedule changed at a time. Use the remaining-time coefficient sum and final replacement from LoopedTransformers. The RLT-01/02 Lean-goal trials found no consistent advantage over direct or matched damping. [LoopedTransformers comparison](https://github.com/MoralityLabAI/LoopedTransformers/blob/68eb6f1c2cca99809e83142f6802c429decb6d3a/research/lean_cgrt_hrm400/results/rlt02/RLT-long-report.md)

Path curriculum controls comprise stratified uniform exposure, random sampling from the proposal pool and highest current endpoint loss. The adaptive policy ranks by the product of mechanism disagreement and the sibling difference in physical read sensitivity. The competing hypotheses preserve, reset or flip the hidden mode at the shared node. The policy updates its distribution using the current model's probabilities for these hypotheses' predictions. All arms build and score the same number of candidates, execute the same projection, allocate the same parameters, compute all applicable head losses before masking, and execute the same recurrent visits per depth. Receipts include fit, selection, diagnostic and workflow resource costs. Matching executed work gives an operational compute control and permits differing wall times. SYNVAL's budget-neutral gradient valuation motivates the cost and split design. [DataGoblin SYNVAL-06](https://github.com/MoralityLabAI/DataGoblin/blob/7683d953a0731b6555fdbe33cdc4f3f9d0f06b35/training/synval/GRADIENT.md)

Primary metric is native depth-six paired accuracy, requiring both query answers to be correct. Record native accuracy and NLL, per-clock mode probe curves across checkpoints, the pre-refinement readout and answer refinement curves, eligible sibling swaps and blind norm-matched random controls. Transport swaps compare against the independently replayed counterfactual query path. Answer swaps hold the clean transport source fixed and measure sensitivity of refinement. Mode ablation removes the probe direction at the same boundary. Test physical deletion of every auxiliary head by exact native-logit equality. At each checkpoint, report a held-out paired mode-information lower bound and the exact finite uniform-history conditional predictive information and quotient counts for the admitted development roots. The paired mode bound and uniform-history query information have distinct sampling laws and targets.

Prospective BPD sensitivity scores use the model's predicted margin with no external labels, before a virtual predictive-gradient SGD step, on fixed candidates. Measure gain by actually applying the update to a cloned model and evaluating native held-out loss. Retain per-candidate gain, sensitivity, gradient norm and concordance. Main training uses AdamW.

The best of path, BPD and ECTL may advance only if its mean direct primary gain is at least three percentage points over **each** baseline terminal, exact, mode, marginal and shared, and every paired-seed contrast is positive. Prove reproducibility on a sealed, structurally disjoint confirmation population with new model seeds before implementing the Aleph-100M objective or larger adapters. Freeze confirmation workload and endpoints after development and before accessing confirmation examples. Report failed thresholds and negative outcomes. CPU only, with a 4 GiB address-space bound in CI, single native math thread and zero paid calls. This finite world needs no LLM rollout. Any optional future LLM rollout uses local Inkling-2-Mini.

## Reproduce

The historical reruns, development campaign and training-only trajectory export are in the [CPU workflow](../../.github/workflows/dom-rlt.yml). The artifacts include per-fit measurements, full resource receipts and the DataGoblin curation output. The curation pipeline treats the export as an independently verified candidate corpus, with production admission subject to its existing ledger. The original JSONL is stored in Git because its content is the historical corpus of record. Check Lean with `lean research/dom_rlt/FiniteWorld.lean` using Lean 4.35.0.
