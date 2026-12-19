# LDT-RES-02: Semantic transport in synthetic recurrent reachability

Scope: CPU-only, neutral layered Boolean graph reachability. No deployed LDT checkpoint, external model coupling, production authorization interface, or periodic resonance experiment. The original RES-01 files were not mounted; the controller, training seeds, and split construction were reconstructed from the prior code. Original root accuracy counts reproduced exactly. Local results only; no repository push.

## Reproduce

Requires Python 3, NumPy 2.3.5, CPU PyTorch 2.10.0 (tested). All runs set PyTorch to one thread.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python encoding_followup.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python confirm.py
```

## Design

The exact oracle propagates forward and backward reachability through a graph with two nodes per layer. 64 enumeration fixtures verified the oracle. All model arms share 1,274 parameters and 250 optimizer steps. The training/dev/test graph hashes are disjoint; terminal-counterfactual pairs intentionally share a graph. The four-class intermediate label represents joint backward reachability of both nodes in a layer. Two pass-specific linear ridge decoders use only the training set. Jacobian measurements use preselected graph indices. Both semantic and random comparisons use fixed, train-derived or independently sampled subspaces. Random perturbation controls match the norm of the corresponding projected donor difference. There is no search over perturbations or test inputs. Counterfactual experiments score intermediate graph labels, not any real authorization decision.

`results.json`: original 9 fits, 2,684 distinct graphs; 3 supervision arms x 3 seeds. Decoder-derived three-dimensional spans. Root accuracy agrees with RES-01: final-only 1153/1200 and 1175/1200 (depth 6 and 9); endpoint auxiliary 1177/1200 and 1174/1200; trajectory 1200/1200 and 1147/1200.

`encoding_results.json`: post-hoc exploratory class-centroid comparison, using the same graph splits and seeds. Its results required fresh confirmation.

`confirm_results.json`: six trajectory-supervised seeds (17, 29, 43, 53, 61, 79), independently generated confirmation graph lineages. The prior train/dev and all prior graph lineages were reserved, resulting in 3,996 unique graphs across old and new splits. New confirmation sets contain 400 graphs at each depth and 256 paired graphs at each depth. Comparator set: 3D decoder, 3D class centroids, 3D unsupervised PCA, 1D class centroid.

## Main findings

| Subspace | Intermediate label recovery, depth 6 | Depth 9 | Unchanged labels retained, depth 6 | Depth 9 |
|---|---:|---:|---:|---:|
| Decoder 3D | 7/746 | 4/604 | 2278/2278 | 2204/2205 |
| Centroid 1D | 632/746 | 465/604 | 2234/2278 | 2138/2205 |
| Centroid 3D | 742/746 | 603/604 | 2277/2278 | 2183/2205 |
| PCA 3D | 745/746 | 603/604 | 2278/2278 | 2194/2205 |

Recovery denominators are changed-label directions for which the unmodified model and donor both predict their own exact intermediate labels correctly. Total changed-label directions are 768 at depth 6 and 720 at depth 9 across six seeds. These are repeated-seed predictions on common graph sets and should not be treated as independent Bernoulli samples. Norm-matched random controls for centroid 3D averaged 241.25/746 and 185.4375/604; PCA 3D controls averaged 241/746 and 185.5/604. Full-state replacement reproduces the donor frontier activation by construction (causal locality). It is a sanity check rather than evidence for a semantic mechanism.

Fresh depth-6 nonzero-block Jacobian response: mean fraction of transported energy in the corresponding target subspace was 1.22% (decoder), 36.64% (centroids), 33.98% (PCA). Random target values about 12.5%. Random source into the same target had similar or slightly higher fractions, meaning target anisotropy explains much of the retention result. Projected mean-squared gain for centroids was 0.04231 versus 0.01494 for random source; PCA 0.04278 versus 0.01305. Gain and retention are distinct. In the original exploratory data, centroid and decoder subspaces for BPD models had mean squared principal-angle cosines of 8.37% at pass 2 and 3.08% at pass 4.

## Interpretation and limits

The decoder row space (a span of linear functionals identified with vectors by the Euclidean metric) differs from the geometry of variation in latent activations. Conditional mean contrasts and top PCA components carry almost all terminal-counterfactual variation in this toy architecture. In the fresh confirmation, three-dimensional PCA and centroids retained about 98–99% of donor displacement norm. This limits the strength of the low-dimensional causal claim: the projected intervention preserves almost the entire relevant change. PCA matched the supervised encoding method, so a BPD-specific advantage is unsupported. The same comparator should be retained for future work. The locality of a deliberately constructed two-state graph and simple terminal markers may explain the low dimensionality. A three-dimensional subspace should not be assumed on more complex graphs or actual LDT checkpoints.

These are finite-horizon response and causal-locality measurements, not evidence of periodic resonance, autonomous attractors, stability guarantees, or control-mesh security. The exact oracle remains independent. Follow-up research should evaluate passive observer accuracy under independently generated graph families, semantic ambiguity, and structural shift; any real control protocol must retain independent authorization and fail-closed verification.
