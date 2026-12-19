# SPECTRAL-ALGEBRA-03

Offline NumPy CPU qualification, with no model server, weights, network or GPU. Run from repository root:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_03 -v
OPENBLAS_NUM_THREADS=1 python -m research.spectral_algebra_03.learn --out /tmp/spectral-learn.json
OPENBLAS_NUM_THREADS=1 python -m research.spectral_algebra_03.gauge --out /tmp/spectral-gauge.json
```

The additive cost model and exact local factorization index are inherited from SPECTRAL-ALGEBRA-02. Each graph has three external two-bit inputs; the mixed-modulus kernels are synthetic. A rolling live frontier of width 2–8 is followed by a reduction. The backward Bellman DP indexes only the bases of processed vertices with future consumers. The relaxed bound sums independent minimum local costs, ignoring equality constraints on future bases. The fitted ridge model predicts the residual between exact suffix value and this admissible lower bound. The learned prediction is used only for beam ordering, never for certification or sound pruning.

24 public training graphs (widths 2–4, eight rolling steps), 24,392 sampled states, 38 features. 32 distinct public evaluation graphs (widths 2–5, twelve rolling steps). Training MAE 0.3365 weighted-cost units. The 288 beam results and 32 exact schedules pass exhaustive replay. All 576 optimal-path regret vectors have nonnegative entries and a zero minimum. For each beam width, learned and analytical bound policies have identical scores on each of the 32 graphs.

| Beam | Cost regret | Bound regret | Learned regret | Bound optimal | Learned optimal |
|---:|---:|---:|---:|---:|---:|
| 1 | 224 | 15 | 15 | 20/32 | 20/32 |
| 4 | 134 | 11 | 11 | 23/32 | 23/32 |
| 16 | 75 | 6 | 6 | 27/32 | 27/32 |

## Permutation quotient

Permuting coordinates of any tensor leg sends rank-one masks to rank-one masks bijectively and preserves their Hamming weights and the number of output contributions up to output permutation. Thus the explicit XOR circuit cost and product count, including the minimization over the indexed decompositions, are invariant. A coordinate permutation merely rewires a basis conversion, preserving its row-weight cost. This makes unordered bases exact gauge classes for the declared additive model: 3 rather than 6 choices in dimension 2. The implementation audits 5,184 local transition configurations and 36 boundary conversions. The reduced oracle agrees with the full oracle on all 32 graphs through width 5, and all 56 reduced-oracle schedules pass replay. Width 8: 2,204,376 actual transitions across eight graphs versus 1,080,328,656 calculated full transitions, a 490.08x ratio. The full oracle is not executed for widths 6–8. The comparison is transition-count reduction, not a wall-clock speedup claim.

Generalization: for ordered invertible bases over GF(2), quotient by coordinate permutations if all costs and constraints preserve that action. There are |GL(d,2)|/d! classes. Shared intermediates, asymmetric wiring, layout or backend constraints may break this symmetry; establish invariance again before using it there.

## Status and next gate

Four dedicated unit tests passed. Public qualification roots are not a blinded test; generated receipts are excluded from Git. No full repository CI, Ruff, Lean replay, backend cost measurement, or neural rollouts were performed here. The fitted linear policy did not improve the analytical baseline. Next: a stronger analytical baseline with pairwise coupled relaxations, certified branch-and-bound, and resource-aware adaptive selection of relaxations on custody-controlled roots. Add a GDK recipe before live model training. Keep raw trajectories and model workspace private.
