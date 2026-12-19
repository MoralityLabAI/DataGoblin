# CAD-11: trust-region action scoring and selective exact fallback

## Reproduce

```sh
python research/categorical_adjoint/cad11.py > cad11-receipt.json
python research/categorical_adjoint/cad11.py > cad11-replay.json
```

CPU PyTorch 2.10.0+cpu, float64, one thread. Reuse CAD-10 model, two binary reasoning projections, three repair regimes, eight one-step optimizer proposals, separate gate and target. Calibration seed indices 6413/6673, holdout 7001/7307/7603. Four audit states per panel reached by fixed repair, irrespective of controller. Score actual optimizer displacements and parameter extrapolations by factors 4 and 16. Extrapolations are audit-only; never deploy their inconsistent optimizer moments. Within each panel, CAD-10 excludes identical encoded input hashes across splits; there is no graph-isomorphism/world-structure separation or independent family split. Fresh seed indices do not guarantee no cross-panel encoded duplicates.

## Conditional theorem

Define exact gate gain g_a = J_S(theta)-J_S(theta+d_a), linear score q_a=-grad J_S(theta) dot d_a, and upper bound U_a=q_a+B_a. Assume g_a <= U_a for every arm. Initialize the incumbent gain to stop threshold tau=0.0001. Evaluate arms in descending U_a order, maintaining the greatest observed exact gain above tau. Prune remaining arms only when their maximum upper bound is strictly below the incumbent. Any pruned gain is below the incumbent by assumption; all other arms have been compared exactly. Therefore this branch-and-bound procedure returns the exact argmax above tau (or stop), with index-order tie-breaking. Strict inequality preserves ties. The proof is conditional on valid upper bounds and exact real arithmetic. The program exhausts 3,375 three-arm interval fixtures including ties and threshold equality, with a small numerical slack in those fixture bounds.

Taylor's theorem supplies B_a=L*||d_a||^2/2 if the gate gradient is L-Lipschitz along each segment. We calibrate an empirical effective remainder constant: Lhat=1.25*max(2*abs(g_a-q_a)/max(||d_a||^2,1e-30)) over 12 calibration panels, 144 decisions and 1,152 candidate scores. Maximum observed calibration ratio 2.5349596944593453; Lhat=3.1686996180741818. Freeze before held-out audit and rollout. This is not a certified Hessian/smoothness bound, statistical guarantee or target-proxy discrepancy estimate. If empirical coverage fails, skipped candidates may be incorrectly pruned. Exact fallback resolves uncertainty about the gate only, not the independent target.

## Results

Final local runs: 14.3124 and 14.8509 seconds; every non-timing field matches exactly. Local CAD-10 helper functions were copied from pinned GitHub source because the local container could not resolve the GitHub host. Hosted run imports repository CAD-10 directly. CAD-11 source Git blob 71c0c95b5cc0664b4d984a4734d898d329efcc0b. Original receipt SHA256 d1b12e018c84feb77b3369f69a93658a38e0254bc0ea52cfe164d165206368eb; replay 028b2229ba2418060b2bca8c4e528d868d4dec9dbeaef6da957f914bcc6615f5. Local Ruff unavailable.

|Scale|Held-out score coverage|Linear agreement|Trust agreement|Mean exact queries / 8|
|---|---:|---:|---:|---:|
|1|576/576|68/72|72/72|2.93056|
|4|576/576|62/72|72/72|5.90278|
|16|576/576|35/72|72/72|7.75|

All 216 trust decisions agree with full exact gate scoring. At ordinary scale 63.37% of candidate gate forwards can be skipped in the audit. Audit computes all exact scores retrospectively; query counts simulate the selective algorithm, not actual time savings. Thirteen normal-scale decisions need zero exact candidate evaluations, owing to the stop threshold. The audit panels share generator families, and repeated states are dependent; do not treat 1,728 scores as independent population draws.

## Actual deployed trajectories

For each of 18 holdout panels, execute each policy separately from common warmup, maximum four decisions. Exact, linear and trust policies construct all eight proposals at each decision; stop if no accepted gain. Trust queries only unpruned candidates. Fixed ordinary/repair/mixed take one update per round, without gate queries. All deployment steps use actual optimizer states. Confirmation is scored after decisions. Actual process CPU seconds include proposal construction and gate scoring, exclude common initialization/data/warmup/calibration/final target scoring. This is an equal maximum decision count, not equal total compute; fixed training is a much cheaper baseline. No prospective total CPU cap or reinvestment experiment.

|Policy|Target loss|Accuracy|Gate forwards|Gate backwards|Proposal updates|CPU ms run 1 / run 2|
|---|---:|---:|---:|---:|---:|---:|
|stop|.68246483|.55150463|0|0|0|0 / 0|
|exact|.67883354|.57002315|30|0|26.6667|78.380 / 95.087|
|linear|.67887043|.57349537|3.3333|3.3333|26.6667|73.573 / 78.011|
|trust|.67883354|.57002315|17.2778|3.3333|26.6667|90.924 / 87.220|
|ordinary|.68492243|.53877315|0|0|4|7.390 / 9.122|
|repair|.68119535|.56712963|0|0|4|10.389 / 8.990|
|mixed|.68374769|.54166667|0|0|4|7.949 / 8.682|

Trust and exact share all 18 action sequences; linear shares 14. Trust saves 42.4% of gate forward passes including baseline forwards, at the cost of a gate backward pass each attempted decision. All expensive selectors still construct every candidate update. Process-time advantage is inconsistent; direct repair achieves similar target accuracy at substantially lower cost. The empirical envelope is useful for adaptive numerical precision, but the implementation establishes no efficient-learning superiority, no full native task-output result, no formally certified smoothness or target agreement.

## CAD-12 gate

Move the screening stage before expensive proposal construction. Freeze a cheap readout-only candidate displacement or first-order optimizer approximation, compute a shared sentinel gradient, and rank candidate groups. Validate rank preservation against full Adam displacements. Charge all cheap screening, candidate construction, gate and fallback costs. Compare top-k construction, random top-k, group-wise representative bounds, exhaustive oracle, fixed ordinary/repair/mixed training with budget reinvestment, and stop. Separate empirical risk from certified pruning, add deliberately failed-envelope and target-proxy-mismatch fixtures. Freeze fresh independent calibration/confirmation seeds and fixed measured CPU caps; report negative results. Add native verifier-labeled full-candidate ranking separately, without open-generation claims. No corpus admission or paid rollouts.

CAD-10 passed all three hosted checks at de8744ea. CAD-11 and its deterministic replay are added to the dedicated workflow; hosted results pending.
