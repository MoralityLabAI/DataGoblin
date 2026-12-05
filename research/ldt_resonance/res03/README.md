# LDT-RES-03: Multi-task interval reachability and passive semantic observers

## Scope

Synthetic CPU experiment. This is an active-frontier, tied-weight graph recurrence with an explicit locality prior. No real LDT checkpoint, production control system, adversarial search, periodic forcing or closed-loop coupling is used. The exact independent oracle remains authoritative. This is a new backward-only proxy inspired by RES-02, rather than the identical RES-02 architecture.

## Reproduce

Tested with Python, NumPy 2.3.5 and CPU PyTorch 2.10.0. All training is single-threaded. Run in this directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --config 0 --out width2.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --config 1 --out width6_single.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --config 2 --out width6_multi.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python confirm.py --seeds 17 29 43 --out confirm_results.json
```

The confirmation may also be run seed by seed and its `runs` arrays concatenated, retaining the common split metadata. The original confirmation was interrupted by the execution limit after six completed fits; seed 43 was run separately. The packaged confirmation JSON combines all nine completed fits. No checkpoints are included; all fits can be regenerated from seeds.

## Oracle and data

An edge can be excluded, corroborated, unobserved or marked by conflicting reports. An established path uses only corroborated edges; a possible path uses any non-excluded edge. The interval labels are 0 (no possible path), 1 (possible without established path), 2 (established). An additional independent oracle label marks conflict dependency: a possible path exists, but none exists when edges marked as conflicting are excluded. This is a specific formal property of the synthetic graph, not a general assessment of contradictory evidence. The model receives edge categories and terminal indicators; no oracle labels are inputs.

The oracle was tested by explicit path enumeration for 2,304 node/task queries across 64 small graph fixtures. Three main configurations each contain 1,400 train, 300 dev, 400 standard test, 400 deeper test (depth 9), and 400 shifted evidence test graphs. Train depth is 6. Shifted evidence uses increased conflict frequency and a layer with correlated exclusion/uncertainty. Confirmation adds 500 graphs in each test distribution. A separate deterministic regeneration verified 10,200 unique graph fingerprints, with no cross-configuration overlap. Training, validation, testing and confirmation graph fingerprints are disjoint except for deliberate reuse of training/dev across matched arms. Test graphs are shared across seeds; repeated predictions are not independent samples.

## Main results

Each configuration uses 3 matched seeds, 300 optimizer steps and 2 supervision regimes: endpoint labels, or endpoint plus intermediate exact viability labels. The latter is BPD-style backward trajectory supervision (no full BPD differentiation). Both train on all nodes at the final frontier, and trajectory supervision additionally trains on earlier frontiers. Select the best checkpoint using endpoint dev loss. Held-out root balanced accuracy is mean class recall, then mean over tasks and seeds.

| Width / tasks | Endpoint standard | Trajectory standard | Endpoint depth shift | Trajectory depth shift | Trajectory effective rank (pass 3) |
|---|---:|---:|---:|---:|---:|
| 2 / 1 | 99.24% | 99.87% | 98.84% | 99.92% | 1.67 |
| 6 / 1 | 97.37% | 99.94% | 96.04% | 99.72% | 2.18 |
| 6 / 4 | 87.26% | 86.85% | 72.00% | 89.58% | 2.87 |

The four-task endpoint depth-shift mean is heavily affected by one failed seed. Full seed-level confusion matrices and observer results are in the JSON files. Effective rank is exp(entropy of normalized covariance eigenvalues), not algebraic rank or a proven intrinsic dimension.

## Fresh confirmation: task distinction

Each joint model has 24 latent coordinates per node and 5,100 parameters. The factorized model shares a 339-parameter single-task network across four tasks with 6 coordinates each, giving 24 total coordinates per node. It processes four task instances per graph and does not mix their hidden states. The same graph minibatches and optimizer step counts are used for 1,200-step joint and factorized arms, but FLOPs and batching are not matched. The factorization uses the known conditional independence of the synthetic tasks; it is not a learned partition or evidence that actual LDT constraints are independent.

| Arm | Pass-3 exact correctness on discordant task pairs | Standard root macro | Depth-9 root macro | Evidence-shift root macro | Effective rank |
|---|---:|---:|---:|---:|---:|
| Joint 300 | 349/13044 | 86.65% | 88.61% | 87.72% | 2.87 |
| Joint 1200 | 7718/13044 | 92.15% | 92.20% | 92.66% | 4.81 |
| Factor 6 | 13039/13044 | 99.92% | 100% | 99.98% | 4.82 |

Each seed has 4,348 discordant pairs among 18,000 pass-3 pairs on 500 fresh graphs. A pair is discordant if the exact oracle labels differ. The metric requires both predicted labels to be individually correct. No input or latent optimization was performed. All numbers are descriptive paired results on common graph lineages.

## Passive geometry

Observers are fitted on pass-3 training activations only, using fixed class-balanced ridge and no tuning on tests. Subspace methods: PCA, SVD of per-task centered class centroids (completed with residual PCA if needed), fixed random orthonormal basis. At rank 24 all span the full state. Viability labels supervise the semantic basis; the independent conflict-dependency label is used only to fit a separate observer. Tests measure exact label accuracy (macro recall) across later passes and shifted evidence. In the factorized models, rank-4 PCA reaches 92.82% versus 94.69% semantic on standard pass-3 worlds; at rank 8 both achieve 99.98%. Full rank conflict-dependency macro on shifted evidence at pass 5 is 88.52%. These are preliminary readout results, not causal or independent monitoring guarantees; no confidence intervals or hypothesis tests were conducted.

## Interpretation

Low effective rank can accompany failure to preserve task-specific distinctions. Longer training and explicit task factorization improve this. Equal effective rank of the well-trained joint and factorized models accompanies very different task-pair accuracy, so rank alone cannot identify correct semantic computation. Semantic subspaces show a modest descriptive compression advantage at rank 4 on this factorized proxy; no general BPD-specific advantage over PCA is established. The task factorization is an intentionally privileged architectural prior and should be checked against genuinely interacting constraint problems. An appropriate next study would use synthetic coupled constraint factors with exact independently computed fixed points, characterize passive response and semantic residuals, and maintain independent verification. No resonance, causal intervention, deployed controller robustness, or global stability claim is made.
