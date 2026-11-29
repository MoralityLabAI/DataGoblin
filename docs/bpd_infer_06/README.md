# BPD-INFER-06: Continuation-sufficient recurrent compactification

Status: synthetic pilot implemented; native validation is a separate stage. CPU only, no paid calls. This experiment follows the scoped propositions in [Phase D](../bpd_infer_01/MECHANISTIC_THEORY.md).

## Hypothesis

A state encoder trained against multi-depth future readouts may preserve delayed carry better than ordinary activation PCA at the same rank. An exact finite-horizon decoder does not necessarily give a closed autonomous compressed recurrence. The latter must survive rollout beyond the fit horizon.

## Stage A: linear qualification

Run from the repository root:

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m Agonist.continuation_quotient --out reports/bpd_infer_06/synthetic.json
python -m pytest tests/unit/test_bpd_infer_06.py
```

The fixed suite uses width 24, true carry dimension 5, three seeds, shift and cyclic recurrences, and nuisance coordinates with larger variance than task coordinates. Train on 256 independent roots; evaluate on 128 fresh roots per distribution (IID or 3x nuisance scale). Fit one model per world. Sweep horizons 0/2/4/8 and ranks 1/2/4/5/8/24. Each arm fits a direct horizon decoder, an autonomous linear transition, and its current readout on the training split only. Test targets and the true recurrence never enter deployable fits; true dynamics appear only in simulation, the diagnostic oracle arm, and closure measurement. The supervised method uses SVD of a least-squares multi-horizon readout map; it is a proxy for a continuation-trained BPD representation, not BPD itself.

Arms: supervised continuation SVD; ordinary activation PCA; shuffled future targets; random orthogonal subspace; analytic observability (diagnostic). Full-rank PCA is a sanity ceiling. Measure direct RMSE/max absolute error, recurrent same-horizon and depth-8 extension error, and subspace closure residual. The qualification expects rank 5 at H>=4 to recover the exact observable subspace in this linear example, while rank 1 at H=0 predicts the present and fails future rollout. This is a constructed test of the mechanism, not an estimate of native model compression.

## Stage B: frozen native transfer

At immutable 500M/1B/5B/10B checkpoints, collect per-loop states and verifier utility across the eight INFER-01 families and delayed carry/repair tasks. Include visit and token position, masks, checkpoint and tokenizer digests, root and split IDs. Keep model weights frozen. Use disjoint root groups for encoder fitting, calibration, and prospective test; hold out task families separately. Fit BPD read/write components, continuation-supervised encoders, ordinary PCA, random, shuffled targets and logit-only controls. Match rank, parameter budget and calibration budget. Evaluate decoded logits, action regret, repair probability, accuracy and calibration, along with closed-loop stability, actual elapsed wall time and peak memory. Compare direct prediction with compressed autonomous rollout and causal ablation/restoration. Keep native exact execution available as a fallback; no reduced cache is permitted merely on the strength of hidden-state fit.

## Stage C: compute-quality tournament

Select fixed K and adaptive thresholds on calibration only, including K=1,2,3,4,6,8. Use paired test roots, bootstrap uncertainty at root level, predeclare acceptable quality loss and minimum latency improvement before exposing test results. Report ties and adverse transitions. Compare equal wall time, not just number of loops; record encoder overhead, per-visit KV, replay cost and exact versus approximate classifications. No claimed native success until transfer beats the selected fixed-depth or logit-only policy at matched quality/compute on untouched roots.

## Cross-repo follow-through

MathCan: formalize linear finite-horizon factorization and invariance criterion; EvalMath: instantiate policy-relative behavioral quotients and compare extension failure; BPD/LoopedTransformers: train actual read/write supports and causal interventions. These are planned, not completed changes in those repositories.
