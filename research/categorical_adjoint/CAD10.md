# CAD-10: amortized action scoring with a shared adjoint

Run `python research/categorical_adjoint/cad10.py > cad10-receipt.json` twice. No API calls or external packages beyond CPU PyTorch (2.10.0+cpu locally). Independent standalone toy generators: 8-node pointer chase (one versus three hops, parity of destination) and binary register program (four XOR/set steps versus eight XOR/set/AND steps). Width 12, four recurrent visits, bidirectional attention, smooth Adam, 32 common ordinary warmup updates. Seeds 5413, 5701, 6007 crossed with both families and three regimes: fully shifted target and clean repair; 50/50 ordinary/shifted gate and target, clean shifted repair; shifted gate/target and 65% independently flipped repair labels in expectation. Gate and target generated independently with identical regime definition. Exclude identical encoded inputs across all splits within each panel (128 ordinary, 128 repair, 24 gate, 96 target). This is input-level separation, not graph-isomorphism or underlying-world separation. Panels reuse model/data seed indices and structural supports.

Eight candidate one-step smooth Adam updates from common state: two ordinary minibatches, four repair minibatches, one half ordinary/repair and one depth-eight ordinary. Exact gate gains use forward loss difference; linear gains use one shared gate gradient dotted with actual parameter displacement, including Adam moments and learning rate in the displacement. Choose best gain exceeding 0.0001 or stop. A diagnostic audit computes both scores on four successive states reached by fixed repair updates, regardless of the policy choices. Target scores are retrospective only. These results test actual one-step update proposals, not a multi-step approximation or an amortized model of update construction.

CPU cap is four times the median of five 12-step timing blocks on independent synthetic training-only tensors. Use process CPU time during policy execution, count proposals and rejected actions, commit only complete transactions within cap. Record overshoot and discard overshooting update. This is a soft resource boundary: the process can consume more than cap when an atomic transaction overshoots. Direct ordinary, repair, mixed, and depth-eight training reinvest budget into updates, bounded at 64 postwarmup updates. Random shadow computes all proposals and linear scores but chooses seeded random action including no-op. The random shadow continues through no-ops, unlike the exact and linear stop rule. Policy order seeded. Data generation and common warmup recorded separately, final evaluation and diagnostic audit excluded from policy timing. No exact equal-time claim or claim of total cost including generation.

## Results

18 panels, 144 policy outcomes, 72 deterministic ranking audits / 576 candidate actions. Both runs reproduce all input manifests and exact/linear/target audit scores bit for bit. Timed policy choices differ as expected. Local first run 16.8101s, replay 13.5014s. First receipt SHA256 e70054ec3c42e4e16b6c590ca7575da3278db07902f3b7fc60141fca117e5fb5. Local script Git blob bfb6285f577a3e1ef6efac9d4179746b4542f5f9.

Audit: best-action agreement 72/72, including stop threshold; sign agreement 574/576; pooled Spearman rho .999591 (linear vs exact), mean within-decision rho .997685; pooled linear vs target rho .850558, exact vs target .851541. Mean absolute score error .00011060, maximum .00071546. Gate scoring first run 2.545ms linear versus 6.213ms exact (2.44x), replay ratio 2.56x. These exclude constructing candidate displacements. The ranking and gate-only speedup are the principal reproducible findings.

|Policy|Run 1 target loss|Run 2 target loss|Run 1 accuracy|Run 2 accuracy|Run 1 CPU ms|Run 2 CPU ms|
|---|---:|---:|---:|---:|---:|---:|
|stop|.703637|.703637|.510995|.510995|0|0|
|exact|.690532|.693722|.521412|.510995|79.815|63.773|
|linear|.686515|.690032|.528935|.520255|80.937|61.349|
|random_shadow|.706527|.706044|.509838|.509259|104.929|77.701|
|ordinary|.695673|.709480|.539352|.519676|94.750|69.183|
|repair|.695911|.693865|.551505|.550347|94.370|68.959|
|mixed|.690226|.688772|.537037|.548032|94.261|69.420|
|deep|.702394|.701619|.501157|.516782|95.668|69.908|

Caps 94.101 and 68.338ms, respectively. First run linear commits mean 3.61 updates vs 2.72 exact, mean overshoot 7.73ms vs 6.30ms; random shadow exceeds cap by 10.83ms on average. Second run linear 2.67 vs exact 2.11 updates. Linear beats immediate stop in 12/18 and 13/18 panels; mixed in 14/18 in each run. Mixed outranks linear on mean target loss in replay. Direct repair leads mean accuracy in both runs. No robust aggregate superiority over fixed cheap training established.

|Regime|Linear gain run 1 / run 2|Direct repair gain run 1 / run 2|Mixed gain run 1 / run 2|
|---|---:|---:|---:|
|matched|.02095 / .016665|.02418 / .025372|.01843 / .020212|
|mixed|.01242 / .010814|.00253 / .012489|.01687 / .023138|
|noisy|.01800 / .013334|-.00354 / -.008546|.00494 / .001245|

Noisy regime is deliberately adversarial and only tests a known repair corruption mechanism. All results descriptive: small models, binary projections, weak task accuracy, shared task families, correlated audit points, no native full-answer scoring. Timing calibration differs materially between repeats. Local Ruff unavailable; hosted lint and reproduction pending.

## Theory and next gate

For gate loss J_S with L-Lipschitz gradient along displacement d, the exact gate gain differs from -grad(J_S) dot d by at most L||d||^2/2. If target and gate gradient discrepancy <= epsilon along the same segment, target gain error <= L||d||^2/2+epsilon||d||. Neither L nor epsilon is certified here. A decision is robust to error bound B_a if its lower gain exceeds every other action's upper gain and stop, including compute price. CAD-11 should test certified or empirical trust-radius gating with exact fallback and cheaper displacement estimates, matched transaction counts, calibrated deterministic work and repeated fixed CPU caps. Native full candidate ranking with verifier acceptance is still outstanding; keep it separate from open-generation claims. Test fresh families where a weak sentinel could be misleading; preserve fixed training, stop and noisy-repair controls. No corpus admission based on this pilot.

CAD-09 all three hosted checks passed at a7526507. CAD-10 added to dedicated CPU workflow.
