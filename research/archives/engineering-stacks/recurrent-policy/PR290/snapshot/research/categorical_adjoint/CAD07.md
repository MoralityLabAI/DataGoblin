# CAD-07: learning-state-dependent stopping

Run `python research/categorical_adjoint/cad07.py > cad07-receipt.json`. CPU, float64, one thread. Fresh seeds 2203, 2503, 2801 crossed with three CAD-05 projected families. Width 16, depth four, 32 common warmup steps, 96 maximum subsequent updates; four candidate interventions spaced 24 steps apart. Compare uniform mixture, seeded random vertex, and one-step hypergradient. Separate selector-dev and stopping-gate sets. Each trajectory is computed once, retaining its 13 checkpoints at eight-step intervals. Fixed rules select steps 32/64/96. Patience: minimum gate-loss improvement .002, two checks since last qualifying best, deploy earlier best while charging to stopping decision. Marginal: first two-block average improvement <= .002, deploy current. Rules fixed before reading any confirmation metrics. This is offline replay of online-computable loss-based rules, with confirmation evaluation of every checkpoint for research diagnostics. Confirmation points are never inputs to selectors. 

CPU cap: calibrate median process CPU seconds of six eight-update blocks plus gate evaluation on independent synthetic training-only tensors, multiply by eight. Select last completed checkpoint within this cap from the recorded trajectory. This is a measured prefix-budget comparison, not an enforced online resource cutoff: overshoot/rollback and stored state overhead are not charged. Selection, training and gate evaluation are in prefix CPU time; data generation and shared warmup are separately recorded; confirmation evaluation and calibration are excluded. A repeat calibration differed materially (0.1630 vs 0.1060 s) so timing-derived outcomes are exploratory; no stable end-to-end equal-compute claim.

## Results

27 trajectories, 351 checkpoints. Local wall 7.89 s. All 9 panels have disjoint world and encoded input hashes. Independent replay 7.89 s reproduces all fields except timings, calibration and CPU cap decisions exactly. Local CAD-05 helper was reconstructed from prior experiment because container could not resolve GitHub; prior CAD-06 checked one panel against its receipt. Native adapter uses actual repository helper in CI. CAD-07 source has import-order/line-wrap-only changes following local replay. Receipt original SHA256 0fe5d38999d294bc0b7358fd9946e6ea1c621cb7d80278df759d51daa6f4a94c, replay 39cf31b960cf1615aa6134b6df0eaa584a4c55b79448b6cb2b1604cda657b4b7.

Means over 27 paired trajectories:

|Rule|Charged updates|Deployed updates|Prefix ms|Ordinary loss|Ordinary accuracy|OOD loss|OOD accuracy|
|---|---:|---:|---:|---:|---:|---:|---:|
|Fixed32|32|32|78.73|1.689225|.330440|1.895352|.182870|
|Fixed64|64|64|146.33|1.507292|.416667|1.975887|.172454|
|Full96|96|96|215.80|1.301282|.508681|2.185048|.139468|
|CPU cap|68.44|68.44|154.39|1.436964|.435185|2.020833|.178819|
|Patience|45.33|32.89|104.62|1.414440|.409722|2.063361|.178819|
|Marginal|44.44|44.44|102.52|1.437248|.406250|2.067360|.171296|

CPU-cap used mean 94.7% of calibrated budget in first run; second run selected mean 42.67 steps (ordinary loss 1.633173, OOD 1.925128). Fixed32 beats full OOD loss on 22/27 trajectories, fixed64 24/27, patience 13/27, marginal 18/27. Patience charges fewer than 96 updates in 21/27. All results descriptive. Aggregate OOD is below six-way nominal chance at full96, although class distributions need not be uniform.

Mean gate-loss improvement over preceding eight steps vs following eight-step improvement, pooled Spearman correlations (297 dependent adjacent pairs): gate +.339770, ordinary confirm +.428808, OOD -.307441. Corresponding sign agreement .619529/.622896/.414141. No inference treating adjacent pairs as independent. Strong task-family heterogeneity: evidence retrieval ordinary accuracy improves greatly with training while OOD loss worsens; arithmetic ordinary loss has much weaker improvement. No full task-output verifier or native CAD-07 result yet.

## Consequence for learning theory

Let J_P be the ordinary objective and J_Q the target objective, and d the actual optimizer parameter displacement. Define V_D = [J_D(theta)-J_D(theta+d)] / C for positive compute C. For differentiable objectives the fundamental theorem of calculus gives:

V_Q - V_P = -integral_0^1 [(grad J_Q - grad J_P)(theta+s*d) dot d] ds / C.

If the norm of the gradient discrepancy is at most epsilon along the segment, then |V_Q - V_P| <= epsilon*||d||/C. This is conditional, not a measured bound in CAD-07. Counterexample: constant logistic predictor sigma(theta), P labels always one, Q labels always zero; ordinary logistic loss decreases as theta increases, target loss increases. A second Q with labels always one gives the opposite result with exactly the same ordinary observations. Thus no distribution-free guarantee for target stopping based solely on ordinary validation.

CAD-08 prospective gate: generate separately identified target-proxy sentinels from structural-shift families with independent lineage and frozen allocation before opening new confirmation. Compare ordinary gate, target-proxy gate, mixed objective with prespecified weights, fixed-duration baselines, and target-oracle only as retrospective upper bound. Require measured online CPU accounting including cost of stopping evaluations and calibration, repeat timings, larger tasks with full verifier-based outcomes, uncertainty clustered by seed/family. Test agreement of predicted and actual directional target-loss gains; do not tune on CAD-07 confirmation. Keep projected and full-task results distinct. 

## CI follow-up

CAD-06 dedicated hosted run 47367320120 passed all local-style and native projected scripts. General CI run 47367320096: 801 pytest passes, 20 skips, Ruff failed on two CAD-06 findings (I001, RUF005). This commit fixes both as import reordering and equivalent list unpacking. CAD-07 native run is added as a separate command with fresh seed 2203; hosted validation remains pending.
