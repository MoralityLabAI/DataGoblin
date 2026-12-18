# CAD-12: lazy proposal construction

## Reproduction

CPU float64, PyTorch 2.10.0+cpu, one thread. Reuse CAD-10 binary pointer/program projections and smooth Adam. Run:

```sh
python research/categorical_adjoint/cad12.py > cad12-receipt.json
python research/categorical_adjoint/cad12.py > cad12-replay.json
python research/categorical_adjoint/cad12.py --rollout-seeds 8501 8803 9103 > cad12-full-receipt.json
```

The default evaluates all 24 held-out ranking panels and 8 deployment panels (seed 8501). The full 24-panel deployment sweep exceeded the local execution window and is configured in hosted CI, not reported as completed. Calibration seeds 7901/8209, test 8501/8803/9103. Four fixed-repair audit states each; 384 calibration scores and 768 test scores. Additional mismatch regime uses ordinary-distribution gate with shifted target and clean repair; it is excluded from calibration. Gate input duplicates with previous splits are rejected. The mismatch and matched panels share training/repair/target worlds and initialization, and seed indices are reused across families/regimes. Encoded-input separation within panels is not structural-isomorphism separation or independent sampling across panels.

## Method

Let the parameter vector be (phi,W), W the linear classifier. The one-step Adam displacement in W can be computed exactly from the forward features and readout moments without backpropagating through the trunk. In CAD-10's uncoupled elementwise smooth Adam, the gradient is H^T(softmax(HW)-Y)/n, with H the final-token hidden feature. Compute the exact readout component d_W of the proposed full update; predict gate improvement by -<grad_W J_S,d_W>. Six ordinary/repair batches share one batched feature computation; the mixed batch reuses features and the deep candidate extends the ordinary trajectory four visits. The gate features are computed once. Full proposals are built only for the chosen top-k or queried lazy arms. Full proposal gate gains use actual post-update loss, with the shared base gate loss. Exact readout parity is not exact gain prediction; trunk displacements and gate curvature remain omitted.

Calibrate an empirical per-action absolute error envelope r_i=1.25*max_cal |exact_i-pred_i|. Upper scores pred_i+r_i drive CAD-11-style exact fallback; coverage is empirical, not certified, and can fail. Zero-radius ablation demonstrates unsafe pruning when the assumption fails. No target labels enter calibration, selection or reinvestment. Target losses on audit states are retrospective diagnostics.

## Local observations

All non-timing fields match on independent full default replay. Audit-only 8.47 s; default 18.68 s; final code replay 18.78 s. Local helper is the previously reconstructed CAD-10 source (blob db550b3ec947688d66e224e3755d0ea2b04fc975), compared against pinned GitHub CAD-10 source; hosted uses actual repository helper. Final CAD-12 source Git blob c19b213672758d52dbf97eec60996c15709d2271. Original receipt SHA256 3ebabfd5d09cc3e2856429cff0cdd416e6db3fa6a95a52d81e6692616927d9f1; replay 8ba2238a02c1b2c6f11c65809b00e3e8f0bc31b2cb0965e7fd3acfa0317afb6e. Source refactor binds closure counters explicitly and wraps long lines; replay validates unchanged outputs. Local Ruff unavailable.

|Audit method|Exact decision agreement|Full proposals / decision|
|---|---:|---:|
|top1|78/96|1|
|top2|91/96|2|
|top4|95/96|4|
|empirical lazy|96/96|7.89583|
|zero radius|72/96|not measured|
|exhaustive|96/96|8|

Empirical coverage 767/768; one failure in mixed regime. Lazy exact gate regret zero on this audit despite the coverage failure; only 10 of 768 proposals pruned. Maximum held-out readout component discrepancy 2.7755575615628914e-17; max including calibration 5.551115123125783e-17. Exact gate decision agrees with retrospective target argmax including stop on only 63/96 audits, so even perfectly matching the gate has limited target fidelity. Top2 agreement by regime matched 24/24, mixed 21/24, noisy 23/24, mismatch 23/24. The envelope is too broad for useful full-proposal elimination here.

## Deployment

Four rounds; each round cap 2048 heuristic units, forward example-visit=1, training example-visit=3, readout-only screen charged 320 units (7 batch forwards plus one gate forward); full candidate construction 96 or 192 units plus 96 gate-forward units. Includes rejected full proposals and screen costs. Omits readout algebra overhead from work proxy, but process CPU time includes it. Exact/random2 baseline charges base gate forward. Selection arms construct and commit best above 0.0001 from candidate subset, then reinvest remaining allowance into mixed training regardless of whether the selection action was no-op. This is a compute-reinvestment policy, not an online stopping rule. Fixed ordinary/repair/mixed spend allowance directly on their own training; stop spends zero. All use presampled batches with deterministic wraparound as necessary. Fixed budget reserves screen headroom even for exhaustive arm. No exact wall-time or FLOP matching. Only postwarmup policy process time reported, generation/warmup/audit/final target scoring excluded. Deployment seeds are a subset of ranking holdout; no independent third confirmation family.

Eight local deployment panels, 80 policies. Mean results:

|Policy|Target loss|Accuracy|CPU ms|Work|Full proposals|Actual updates|
|---|---:|---:|---:|---:|---:|---:|
|stop|.752525|.415365|.001|0|0|0|
|exact|.669362|.582031|111.644|8064|32|15.125|
|top1|.665116|.592448|130.457|8192|4|66|
|top2|.664382|.596354|129.772|8192|8|58.25|
|top4|.664904|.621094|119.821|8192|16|41.625|
|random2|.667906|.593750|133.137|8064|8|65.75|
|lazy|.673839|.602865|101.016|8192|31.875|8|
|ordinary|.672721|.606771|147.615|8064|0|84|
|repair|.686660|.571615|149.562|8064|0|84|
|mixed|.666231|.601562|147.372|8064|0|84|

Top2 achieves lowest mean loss but only .001849 advantage over fixed mixed, and top4 has highest accuracy. No robust superiority claim: eight correlated deployment panels, one seed, projected binary tasks. Top2 reduces proposal construction 75% and spends savings on many more updates; total CPU time exceeds exhaustive due to reinvestment. Under noisy repair, top2 .684005 vs mixed .698866; matched regime .657087 vs .657359; mixed-target .662482 vs .651340; mismatch .653952 vs .657359. Direct repair can be misleading under corrupted labels. No native verifier or open generation result.

## CAD-13 gate

Improve the screen using shared directional forward differentiation through the trunk. For d=(d_phi,d_W), omitted gate gain is bounded by ||grad_phi J_S||*||d_phi|| plus a curvature remainder; valid upper bounds require information about unconstructed updates. Test one-step optimizer tangent estimates, shared gate JVP/VJP and layer-block features, compare empirical rank-risk tradeoffs and exact fallback; include explicit coverage failure stress cases. Freeze new independent seeds and a separate target family; use fixed measured CPU caps with honest overshoot accounting, random top-k, fixed mixed/repair, exhaustive selection, no-op and reinvestment. Test prospective gains against strong baselines. Native full-candidate ranking with verifier acceptance remains a separate outstanding task; no corpus admission or paid rollouts.

## CI

CAD-11 dedicated run 47439504329 passed; general CI 47439504299 reported 801 passed, 20 skipped then two B023 closure-binding lint findings in CAD-11. Bind base/states as lambda defaults in this commit. CAD-12 default, replay and larger deployment sweep wired into hosted CI; results pending.
