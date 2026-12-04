# DOM-RLT-01/02: conditional predictive learning pilot

Source: Saw S. Lin and Jyh-Shing Roger Jang, *DominoTree: Conditional Tree-Structured Drafting with Domino for Speculative Decoding*, arXiv:2607.08642v4 (2026-10-16), especially Appendix D and section 4.5.4. DominoTree uses existing drafter weights; the recurrent training analogue is our hypothesis.

## Verdict

36 CPU-only matched fits; 18 fits per experiment. DOM-RLT-01 demonstrates the benefit of path conditioning for auxiliary prediction and the causal fidelity of a learned transport state, but its primary native endpoint saturates. DOM-RLT-02 challenges the model to carry a latent mode and select a relation. It does not establish native improvement from the proposed predictive correction. Exact current-state supervision has the best pooled primary accuracy, although all arms remain weak. No model promotion is justified.

The two protocols and scripts were hashed before their first fits. The second study was designed after seeing the first study's ceiling and is explicitly exploratory. The runs are small graph-GRU proxies with tied weights, not Rectified Looped Transformer interpolation, full language transformers, BPD-selected training or adaptive ECTL control. The model architecture receives graph adjacency, and the first experiment's future query is a fixed bijection of the current node. All arms share allocated parameters and update count, while auxiliary heads differ in gradient and wall-clock cost. Three seeds do not establish statistical significance. OOD denotes the single-cycle graph generator and/or untrained recurrence length, within this finite task family.

## DOM-RLT-01

Three seeds, 1091 parameters allocated per model, 120 optimizer updates each, fit at six visits, 768 held-out model-history trials per arm per distribution. At eight visits all arms attain 768/768 OOD accuracy. At twelve visits terminal-only achieves 757/768 and every auxiliary arm achieves 768/768. Exact stepwise achieves 768/768 at every tested depth. Future loss averaged over three seed-specific OOD sets (nats): marginal 1.46113006, static 1.45419125, conditional 0.00031506, shuffled 1.45157568. The exact exhaustive uniform-history oracle estimates H(Y|world,root,depth) at depths 1–6 as 0.9062, 1.6693, 2.2502, 2.5607, 2.7082, 2.7992 bits; H(Y|world,root,depth,history)=0. All conditional-arm OOD branch swaps at visit 3 on 597 oracle-divergent histories produce the counterfactual terminal node at visit 12; zero retain the original target. Stepwise, marginal, static and shuffled arms also attain 597/597 counterfactual fidelity. Thus this does not uniquely identify a mechanism learned by the conditional objective.

## DOM-RLT-02

Three new seeds, 4675 parameters allocated, 240 updates each, with 30/90/240 checkpoint readouts. Native OOD8 at the final checkpoint (per-seed denominators 256):

| Arm | 211 | 223 | 239 | Total /768 |
|---|---:|---:|---:|---:|
| terminal | 38 | 28 | 46 | 112 |
| stepwise | 48 | 41 | 39 | 128 |
| marginal | 31 | 41 | 40 | 112 |
| static | 32 | 39 | 44 | 115 |
| conditional | 31 | 42 | 40 | 113 |
| shuffled | 30 | 39 | 41 | 110 |

Primary contrast conditional - static = -2/768 = -0.2604 percentage points; conditional - stepwise = -15/768 = -1.9531 pp. Uniform chance is 12.5%. Conditional future loss 1.77285 nats vs static 1.78784, marginal 1.79112, shuffled 1.78772. These descriptive differences do not establish a mechanism advantage. All fit and checkpoint records are included. The summed measured CPU fit times were approximately 14.95 and 38.85 seconds respectively, excluding evaluation, dataset generation and setup. No paid calls.

## Exact diagnostic and data production (post-result)

For the harder mode-dependent oracle, the current node and world context are insufficient to determine the outcome of a fixed query suffix. At depth eight, among 49,152 uniformly enumerated action histories on 192 OOD graph worlds, the Bayes-optimal current-node-only accuracy is 66.86198%, residual conditional entropy 0.79489 bits, and 85.46143% of histories occupy a current-node bucket with multiple possible future targets. 186/192 worlds have such a collision. The full oracle state (node, mode) predicts the query outcome exactly. These are exact finite-world statistics under a uniform history distribution; the Bayes ceiling is not a bound for the neural model with its available history.

Export: 1314 training-only pairs on 714 graph roots (600 depth-4, 714 depth-6), identical current nodes, distinct modes, distinct query outcomes, verified via a separately implemented inverse-permutation replay. Pair selection is deterministic from graph root and depth; no held-out graph was used. These pairs are intended for a future curriculum, not yet used in a fit. Retain graph-root lineage for all splits and exclude `mode` and `future_node` from model input except explicitly supervised target fields.

## Proposed next experiment (unrun)

Compare ordinary stepwise node supervision with exact mode supervision and with branch-disambiguation pairs at matched sample count and training cost. Use a factorized exact-state oracle as a positive control and a learned state representation with a mode probe as a diagnostic. Fit probes on a separate training/calibration split and use physical dose-matched mode-subspace and random interventions before making a BPD claim. Hold fresh structural and family roots unopened until protocol freeze. A prospective ECTL test must select training mixtures using only development evidence; compare against uniform and shuffled curricula. Measure native accuracy, mode-conditioned counterfactual fidelity, later-depth retention, and improvement per complete measured compute cost. Do not treat the post-result collision diagnostic as confirmation of a new training effect.

## Reproduce

With Python, NumPy and CPU PyTorch installed (versions in `environment.json`):

```sh
sha256sum -c frozen_design.sha256
python run.py --out replay01
cd followup
sha256sum -c frozen_design.sha256
python run.py --out replay02
python diagnose.py
python make_pairs.py --out replay_pairs.jsonl
```

`results.json` in each experiment contains the original run results. The follow-up results include 54 checkpoint rows for 18 fits. `followup/diagnostic.json`, `followup/train_pairs.jsonl`, `followup/pairs_receipt.json` provide the exact diagnostic and verified corpus. Source code and protocol hashes were rechecked after training. Result checks tested expected unique run/checkpoint count and parameter allocation, and the generation routines assert agreement of independent oracle implementations. An independent rerun of all neural fits was not performed. No files were written to the GitHub repositories.
