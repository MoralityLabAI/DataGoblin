# RES-08: Causal arrival geometry

Run from this directory:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
```
Uses sibling res05/mesh.py and res06/run.py. Tested with CPU PyTorch 2.10.0, NumPy 2.3.5 and scikit-learn 1.8.0. Full results.json is generated locally. Compact receipt summarizes the executed run.

## Exact reference
The signed dependency graph lifts to two evidence channels per proposition. Multi-source BFS gives each reachable channel its first arrival distance d (initial evidence at t=0, unreachable = -1). A proposition becomes contradictory at max(d_plus,d_minus) when both channels are reachable. The last reachable-channel arrival is the closure time, at most 2K-1 for K propositions. Independent BFS reproduces all exact propagation passes on 2400 held-out graphs and 256 additional fixtures; transitive closure also verifies terminal states on the latter fixtures. A deterministic recurrence whose entire exact state is unchanged across a step has reached a fixed point. A local unchanged state has no such implication.

## Design
Six matched controller fits (three seeds, endpoint versus trajectory supervision), 400 optimization steps per fit, 1200 training and 240 validation graphs. Test sets are six families of 400 graphs: random, ring, wider random, chain, community, wider ring (12 nodes). Unique graph fingerprints by role: 3840. All models are toy signed graph controllers. Fixed inputs over 64 passes. Evaluate standard endpoint at 2K passes. At pass 4 measure node-local RMS activation displacement relative to previous pass; additionally compute the retrospective last above-threshold movement through pass 64. Thresholds 0.01, 0.001, 0.0001 are descriptive and not calibrated. AUC uses larger displacement as a predictor of a future change, with exact oracle eligibility for future contradiction. No intervention, search over input traces, or operational stopping policy.

## Findings
Of 2438 contradictions occurring after pass 4, 2104 are at nodes unchanged by the exact propagation step at pass 4. Of 1122 graphs whose full exact state is unchanged at pass 4, zero subsequently change, as the deterministic fixed-point property requires.

Trajectory supervision raises ordinary horizon mean node accuracy on six-node rings from 92.86% to 99.74%. Endpoint-only reaches 99.67% at pass 64, so extra inference also addresses much of the gap. Wider rings have a longer ordinary rollout horizon. No matched stopping-cost study was conducted.

Among 7314 repeated late-contradiction node/seed decisions per supervision arm, the trajectory controllers have 494 locally quiet at pass 4 at the 0.01 RMS threshold, all subsequently above threshold. Endpoint controllers have 145 such cases, all subsequently above threshold. None is quiet at the stricter 0.001 threshold. At 0.01 RMS, retrospective settlement before exact contradiction arrival occurs once in endpoint models and zero times in trajectory models. Finite-window thresholds are coordinate-dependent, and these are repeated predictions on shared roots. This supports investigating delayed propagation and transient quietness, not a general claim of premature convergence.

The single-step drift AUC is topology-dependent; it is not a reliable universal observable of future contradiction. Actual LDT checkpoints, coupled reasoning models and externally driven resonance remain untested. Exact closure is cheap and authoritative here. Results are exploratory without uncertainty intervals across training seeds.

## Next
Investigate abstract progress certificates for richer monotone constraint systems, including delayed evidence and interacting logical clauses. Benchmark any passive learned diagnostic against exact closure and simple symbolic summaries. Keep production authorization independent.
