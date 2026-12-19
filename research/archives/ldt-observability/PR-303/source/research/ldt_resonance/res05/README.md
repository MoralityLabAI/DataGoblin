# RES-05: Distributed passive observability

Run from this directory: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py

Tested with CPU PyTorch 2.10.0 and NumPy 2.3.5. Six trained models, 400 steps, seeds 17/29/43, 2940 hash-disjoint labeled graphs (1200 training, 240 validation, 500 each random, ring, width-9). Exact signed evidence closure agrees with independently implemented transitive closure on 256 fixtures. Runtime 12.67 seconds. Architecture 1298 parameters, 12 latent coordinates per node. No actual LDT checkpoints or real model interactions. The model and passive observers have no decision authority.

The target is eventual contradiction at a node not already contradictory at exact pass 3. Eligibility is oracle-assisted. Balanced ridge probes use train-only feature normalization. Evaluation includes all eligible nodes. Positive/negative eligible counts: random 215/1664, ring 1231/384, wide 437/1450. Same graph lineages across seeds; repeated decisions not independent.

Mean balanced accuracy, trajectory-supervised models:
| Observer | Dim | Random | Ring | Wide |
|---|---:|---:|---:|---:|
| logits |2|69.75|51.66|68.76|
| local |12|81.49|53.09|81.62|
| local history |36|85.38|52.68|84.49|
| global pool |36|88.21|61.61|88.75|
| signed neighbors |36|90.76|57.66|90.57|
| two-hop |60|92.64|61.54|93.18|
| exact two-hop evidence |10|90.13|57.59|89.20|

The exact two-hop comparator is a linear ridge classifier on oracle pass-three states and graph summaries. It is not the exact full graph solver, which computes eventual labels by definition. Latent improvement over this baseline is modest and not a security guarantee. Ring shift substantially degrades all early prediction arms despite 97.71% trajectory endpoint node-state accuracy. Topology shift should be considered unresolved; a conditional oracle is essential.

Gramian study: linearize latent dynamics at pass 1, with graph and evidence fixed. Stack observation Jacobians at passes 1-3 (Phi=I,J1,J2J1). Twelve presampled roots and randomly fixed node sets per seed, no optimized sensor search. For trajectory supervision, means of trace(W)/trace(W_full) and entropy effective rank (72-dimensional latent state):
| Sensor schedule | scalars | Trace fraction | Effective rank |
|---|---:|---:|---:|
| One node, three passes |36|0.168042|11.0750|
| Three nodes, pass 3 only |36|0.045033|2.5720|
| Three nodes, three passes |108|0.501055|29.4894|
| All six nodes, three passes |216|1|50.7873|

Damping reduces the sensitivity of later measurements to earlier states. These coordinate-dependent, local aggregate measures are not proof of nonlinear observability, semantic sufficiency, robustness, or periodic resonance. Equal scalar budgets do not imply equal acquisition costs. Observer feature and Gramian studies have different sensor definitions; no direct causal connection is established.

Next: independent oracle fallback on unsupported topology, calibrated uncertainty, held-out graph-family validation, and observer budget matching. All work remains synthetic and passive.
