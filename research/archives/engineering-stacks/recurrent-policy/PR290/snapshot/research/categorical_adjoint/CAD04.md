# CAD-04: repeated curriculum selection

Run `python research/categorical_adjoint/cad04.py > cad04-receipt.json` with CPU PyTorch 2.10.0. Standalone width-8 tied single-head causal attention with tanh, RMS normalization without gain, and four visits; a simpler architecture than CAD-02/03. Smooth Adam as in CAD-03; full PyTorch meta-autograd in hypergradient selector. No custom optimizer VJP or NPU execution here.

## Design

Three task variants (two-hop pointer, XOR, three-hop pointer) crossed with three paired split/model seeds (603/11, 719/23, 881/35). In each panel, partition 256 worlds into background 128, candidate 32, dev 48, confirm 48. All four queries per background/dev/confirm world. Four disjoint eight-world candidate pools with one seeded query each. Forty common warmup updates then four rounds of four actual updates; 32 background examples per update. First step of each round has 0.5 background and 0.5 candidate loss mass, with a one-hot selected candidate. All policies use identical initial state, candidates, minibatches, total weight and actual update budget. Implementation evaluates all eight candidate losses for a vertex weight to keep shapes matched. Dev feedback can recur; confirm is excluded from selection.

Random uses a preseeded draw; hardness selects highest training loss; diversity maximizes mean Hamming distance to background worlds; alignment maximizes dev/candidate gradient dot product; hyper1/hyper4 differentiate dev loss through one/four smooth Adam steps starting at uniform weights; oracle4 minimizes dev loss by enumerating eight exact vertex interventions over four steps. Oracle is a greedy per-round dev oracle, not a global optimal curriculum.

## Local pilot

Nine panels, 63 matched runs, 252 decisions, 9.0917 seconds on one CPU thread (float64). All non-timing receipt fields matched on independent local replay. Each partition was checked for pairwise disjointness and full coverage. Receipt SHA256 (original run, timing included) 5b3c2ffd043e7d64212a62cf2e37e25a9942a2c02194b6698b9794590387da71.

|Policy|Mean confirm loss|Mean confirm accuracy|Mean selection ms / four decisions|Wins vs random loss|
|---|---:|---:|---:|---:|
|random|1.328115714|0.375000|0.0059|--|
|hard|1.329775879|0.376736|1.7459|5/9|
|diverse|1.328221287|0.371528|0.4880|4/9|
|alignment|1.325231014|0.373264|63.6832|6/9|
|hyper1|1.325329531|0.375579|42.3770|7/9|
|hyper4|1.325329897|0.377894|114.3241|7/9|
|oracle4|1.324306047|0.379051|376.0275|8/9|

Hyper1 and hyper4 selected the same world on 35/36 corresponding decisions (their trajectories can diverge); hyper1 and oracle4 agreed on 29/36. Hyper1 mean loss reduction over random is 0.00278618, about 73% of oracle's 0.00380967. Hyper1 mean reduction by task: pointer 0.00377623, XOR 0.00172307, pointer3 0.00285925. Alignment's mean loss is marginally lower than hyper1's. Accuracy differences are small. Selection-only timings are hardware/order sensitive and do not establish end-to-end throughput. Selector counters distinguish gradient evaluations from HVP steps; counts do not equate batch sizes or FLOPs. Equal update budget, unequal selection compute; an actual equal-compute test is outstanding. One random draw schedule per panel. Same finite universe reused across split seeds and task variants, so nine panels are correlated; this is descriptive, not independent evidence for a population-level effect. Pointer3 is an additional task variant, not a held-out transfer family. No corpus admission or production gym claim.

## CAD-05 gate

Freeze independent generator families with larger worlds and previously unseen structural task classes. Use actual DataGoblin manifests. Include no-selection uniform mixture, repeated random schedules, uniform data-only training and matched total CPU/wall-time budget; spend saved selector compute on additional background training or candidates with a predeclared accounting rule. Compare hyper1, alignment, oracle on small pools, adaptive horizon gated on rank stability, and curvature-aware simplex mass updates. Separate selector-dev, gate-dev and untouched confirm. Report paired outcomes clustered by independent generator split, including task exactness and corpus lineage. Do not tune based on confirmation. Require no paid rollouts. Treat adaptive horizon and cost-normalized score as hypotheses, not validated improvements.
