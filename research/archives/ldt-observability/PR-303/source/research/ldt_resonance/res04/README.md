# LDT-RES-04 | Coupled evidence dynamics

CPU-only exploratory experiment. The models are newly trained toy signed-graph controllers, with no real LDT checkpoint, production mesh, or authorization capability. All tasks are synthetic logic worlds.

## Reproduce

Tested with Python, NumPy 2.3.5 and PyTorch 2.10.0+cpu.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --steps 400 --out reproduced.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python observability.py
```

The included results.json combines seed17.json and seeds29_43.json (two separate executions; dataset seeds and training protocol are identical). Twelve fits, three training seeds, four arms; total measured in-script duration approximately 24 seconds. All graph hashes are unique across 1200 training, 240 validation, 400 held-out random, 400 ring-shift and 400 width-shift graphs. Hash disjointness is exact for labeled graphs; graph isomorphism disjointness was not enforced. 256 oracle checks compare monotone synchronous propagation with independent transitive closure on the signed two-channel lifted graph. The observer controls and 64 paired causal-cone fixtures are in observability.json.

## Design

Each graph node has positive and negative evidence bits. Positive edges copy, negative edges swap polarity. Exact closure monotonically accumulates evidence and stabilizes by 2K-1 passes for K nodes. No explosion rule. The learned networks share weights across nodes and passes, use 12 hidden coordinates per node, and are evaluated after 2K passes. Every arm has 1298 nominal parameters; inactive message branches have fewer effectively used parameters. Local and global-pool arms deliberately lack the signed adjacency input. Their comparison tests the structural prior rather than an equal-information contest. Endpoint and trajectory arms share identical edge-aware architecture, initial weights per seed, data, and optimizer budget. The trajectory arm adds a BCE across every pass to the endpoint BCE. Model selection uses validation endpoint BCE. All metrics are exploratory, no preregistration or confidence intervals. Shared test graphs mean repeated seed decisions are not independent observations.

## Results (mean across three seeds)

| Arm | Macro recall random | Ring | Width-9 | Distinct pairs both correct random |
|---|---:|---:|---:|---:|
| local trajectory | 56.90% | 16.03% | 55.07% | 2946/7917 |
| pooled trajectory | 51.62% | 26.51% | 52.77% | 2102/7917 |
| edge endpoint | 99.19% | 96.17% | 97.91% | 7813/7917 |
| edge trajectory | 99.37% | 98.70% | 99.67% | 7760/7917 |

On a preselected random benign addition of absent evidence per held-out graph, exact predicted bit-change patterns matched the oracle at 1175/1212 changed nodes for the edge-endpoint model and 1197/1212 for the edge-trajectory model. Unchanged nodes remained unchanged at 5966/5988 and 5978/5988 respectively. This measures change patterns, not necessarily correct absolute states. No optimized perturbations or real control traces.

## Passive observer

Target: future contradiction at a particular node that has not yet become a contradiction at exact pass 3. Fit balanced ridge probes on training node activations, and compare matched ranks using PCA and supervised class centroids. The local observer does not get the full mesh, only one node's activation. On the 400 held-out graphs (219 positive of 2400 nodes), the edge-trajectory models reach 81.76% balanced accuracy with all 12 features vs 53.74% using their two logits. Four-dimensional PCA 76.97%, semantic 77.85%. On ring shift 78.19% full vs 73.20% logits; width shift 83.85% full vs 65.94% logits. An oracle-assisted balanced ridge on exact past evidence states plus local signed degrees obtains 66.75%, 65.60%, 62.08% respectively. These linear controls do not bound stronger graph-aware observers. The exact full-graph solver already computes the future state. A learned observer cannot replace it or provide a security guarantee.

64 paired chain fixtures demonstrate the structural locality bound: exact pass-3 target states equal, final contradiction labels opposite, and pass-3 local latent states identical at all three random initializations. Equality follows by induction for any fixed weights when a differing source lies outside the radius-three causal cone. Any deterministic observer restricted to that node's pass-3 activation can score at most 50% balanced accuracy across equally weighted matched pairs. It is a statement about this synthetic architecture, not arbitrary LDTs.

## Dynamical analysis

Sampled 6 roots per seed at pass 3. Compute one-step Jacobian and three-step Jacobian product, and project into common and node-differential modes. Median spectral radius / 3-step gain for endpoint: 0.799 / 0.553; trajectory: 0.524 / 0.236. Median fractions of common-input response entering differential modes 72.42% / 74.16%; differential-input response entering common modes 21.53% / 20.04%. These are local statistics, dependent on the shared latent coordinate system, not a proof of global contraction or a direct measure of semantic information. No forcing experiment, frequency response or coupled frontier-model dynamics was conducted. The graph has known ground truth and is much simpler than a real LDT mesh. The next step is observer observability under explicit causal cones and separate global verification, plus comparison with real LDT checkpoint traces if custody permits.
