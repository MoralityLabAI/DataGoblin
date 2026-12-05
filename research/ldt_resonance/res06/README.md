# RES-06: Topology-conditioned passive observability

Run from this directory:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
```
Requires sibling res05/mesh.py, Python, CPU PyTorch 2.10.0, NumPy 2.3.5, scikit-learn 1.8.0. Writes results.json. The committed compact receipt summarizes the locally executed run; raw results are reproducible.

## Design
Three matched controller seeds trained for 400 steps on 1200 random six-node graphs, selected on 240 separate validation graphs. Observer training: either 600 random graphs or 300 random plus 300 ring graphs. Calibration: 300 random or 150 random plus 150 ring graphs. Test: 400 graphs each of random, ring, wider random, chain, and community. All graph hashes disjoint across training/calibration/test roles; alternative arms share some roots by design. 4790 distinct graphs. 256 exact closure cross-checks. 18 logistic observers use train-only standardization, class-balanced logistic fitting, fixed 0.5 threshold for balanced accuracy. Inputs: 60-dimensional two-hop latent summary, 76-dimensional latent+topology, 26-dimensional exact-state+topology baseline. Exact pass-3 noncontradiction defines eligibility; exact closure defines outcome. This is an oracle-assisted evaluation and topology feature arms differ in dimensionality.

Graph-level split conformal score is the maximum 1-p(true label) over eligible nodes in each root; use the finite-sample order statistic ceil((n+1)*0.9). Graphs with no eligible node are excluded. Both-label or empty sets defer. Separate family calibration for random/ring uses known synthetic family labels. The nominal coverage guarantee requires exchangeability within the calibration/test population. Pooled fixed-stratum mixtures, graph-family shift and adaptive deployment do not automatically satisfy it. Coverage is not a bound on conditional singleton error or false negatives. Root counts aggregate three repeated predictions on shared roots, not independent samples.

## Findings
Random-trained latent+topology balanced accuracy is 98.11% random, 64.00% ring, 94.74% wide, 81.80% chain, 93.98% community. Mixed training does not repair ring classification (58.91%); broader calibration improves descriptive coverage. Family-conditional ring coverage is 867/960 repeated root decisions, but 177/2047 singleton node decisions are wrong, including 18 missed contradictions. No claim of safe authorization.

Exact pass-five certificates establish 160/177 eventual contradictions in random graphs but only 509/1031 in rings, among nodes not contradictory at pass three. Monotonicity makes a positive certificate sound for these toy worlds. Delayed evidence is a plausible explanation for topology sensitivity, not a demonstrated mechanism of resonance. Complete exact closure is cheap here and remains the decision authority.

## Next
RES-07: investigate semantic persistence and passive time-series diagnostics on controlled, synthetic evidence trajectories. Compare ordinary time-domain summaries and symbolic propagation-delay baselines; separate spectral correlation from causal transport. Use held-out graph families and exact references. Do not transfer conclusions to real LDTs without independent checkpoint and interface validation. No periodic resonance or frontier-model coupling was measured in RES-06.
