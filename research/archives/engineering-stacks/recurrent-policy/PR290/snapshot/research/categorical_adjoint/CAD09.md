# CAD-09: sentinel-guided learning interventions

## Design and reproduction

Run `python research/categorical_adjoint/cad09.py > cad09-receipt.json`. CPU float64, one thread, PyTorch 2.10.0+cpu. Four fresh seeds 4303/4603/4903/5209 crossed with the three projected CAD-05 families. CAD-07 width 16 model, four recurrent visits at deployment. Common 32-step ordinary warmup. Draw separate 16-instance shifted proxy and 128-instance shifted repair sets from local_world with seed offsets 910000 and 920000. Reject duplicates in canonical encoded inputs across all sets. Confirmation input hashes used only for exclusion; confirmation labels do not enter policy. Local run also checked all manifest world hashes disjoint within each panel. This is a known-shift experiment, not unseen-shift discovery.

At most four decisions. Enumerate three prospective branches: ordinary four depth-4 updates, repair four depth-4 updates, deep ordinary two depth-8 updates. All use batch eight and 16 recurrent block visits per example; deployment remains depth four. Actual optimizer time increments according to the number of committed updates. Train branches on presampled batch streams, evaluate proxy loss for all three candidates and current state. Commit the best branch if proxy gain exceeds .002, else stop; retain the chosen state without retraining. Ordinary gate comparator uses same procedure and ordinary gate. All outcomes scored after policy choices fixed. Retrospective probe target losses are diagnostic only.

Work proxy: one unit per forward example-visit, three per training example-visit. Each branch 384 units, each decision 1408 units including four evaluations of 16 examples at depth four. Cost accounts for rejected proposals; actual process CPU seconds recorded separately. Two random shadow policies use exactly the number of decision rounds and all computations of sentinel, choose uniformly from four actions using seeded draws; stop is a no-op in a shadow round to retain the paired work allowance. Fixed-action controls match sentinel committed visit count; reinvestment controls spend sentinel's full charged work allowance on training, rounding down to whole updates. Reinvestment uses contiguous presampled batches. Budget comparisons condition on realized sentinel schedule; no randomized mediation or exact equal-time claim. Common data generation and warmup separately recorded, retrospective confirmation excluded. All policies have access to the independent repair pool, generated before selection. Native flag uses official generator and verifier for CAD-05 splits, but repair and sentinel remain independently generated local shifted examples. No native sealed_poison or OOD label used for training. Outputs remain six-class projections; no full-answer verifier score.

## Local results

132 policy evaluations (11 per panel), 38 sentinel decisions, 114 action probes. Original wall 8.235666818 s, replay 10.909557926 s. Every non-timing field matches exactly. Original receipt SHA256 e7645509fb7fd05065696d4f55c839064e472c7d064455e6133e52b2ef2c82c8; replay 0c8713f61cb476c638eaac677a9a400f1710b2d3be92f1ad7670d134e9b200b6. Local source Git blob 1a31e2170ae61d4510c3dc670dd19ca4109dc874. Local CAD-07 helper matches repository blob dc2dd20cafa56b36a53eee23910009da37263339; CAD-05 helper is the previously reconstructed local source (Git blob 2cd1a01c4194c6771c8f3138afb6af77e53cc1ef; see CAD-06's receipt comparison). No network access or Ruff installation in local container.

|Policy|Mean ordinary loss|Ordinary accuracy|OOD loss|OOD accuracy|Mean work|Mean updates|Mean CPU ms|OOD wins vs stop|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|stop0|1.791823|.216146|1.898306|.183594|0|0|0|--|
|sentinel|1.791145|.212240|1.854156|.162760|4458.7|10.67|65.08|8/12|
|ordinary_gate|1.772391|.240885|1.886182|.154948|4810.7|12.33|71.61|5/12|
|random_shadow0|1.778258|.226562|1.876867|.167969|4458.7|9.33|66.47|7/12|
|random_shadow1|1.772154|.218750|1.914073|.162760|4458.7|7.33|67.00|4/12|
|ordinary_matched_visits|1.766830|.212240|1.912701|.158854|1056|11|18.23|3/12|
|ordinary_reinvest|1.681528|.300781|1.957386|.171875|4400|45.83|76.41|3/12|
|repair_matched_visits|1.810343|.209635|1.845643|.164062|1056|11|18.07|8/12|
|repair_reinvest|1.864567|.164062|1.789904|.196615|4400|45.83|77.16|11/12|
|deep_matched_visits|1.777473|.213542|1.896576|.161458|1056|5.5|15.92|5/12|
|deep_reinvest|1.752473|.234375|1.904979|.186198|4384|22.83|65.16|7/12|

Sentinel beats mean matched random-shadow loss in 7/12, mean gain .04131435. Reinvested repair beats sentinel in 8/12. Sentinel actions: 19 repair, 12 ordinary, 2 deep, 5 stop. Across 114 dependent candidate comparisons, proxy/target gain Spearman rho .282113, sign agreement .710526; sentinel action agrees with retrospective target best including stop in 16/38 decisions. No population inference. Target loss improvement does not imply accuracy improvement; sentinel accuracy is below the warmup baseline, close to nominal six-way chance. Class priors need not be uniform.

|Family|Warmup OOD loss|Sentinel|Repair matched|Repair reinvest|
|---|---:|---:|---:|---:|
|arithmetic_program|1.852427|1.807525|1.807599|1.815648|
|table_transform|2.026143|1.927384|1.920235|1.804814|
|evidence_retrieval|1.816347|1.827559|1.809095|1.749251|

The work proxy is a heuristic FLOP approximation and does not impose identical measured CPU time. Reinvested repair consumes about 12 ms more mean CPU time than sentinel, but matched-visits repair has lower mean loss and markedly lower cost than sentinel. Need actual measured-time comparisons to make a precise efficiency claim. Four seed indices recur across families, and repeated action probes within a trajectory are dependent. Do not infer superiority on unseen shifts, full task generation, native model training, or corpus admission.

## CAD-10 gate: cheap action-value estimates

If candidate action updates are d_a and gate objective J_S, estimate gain by -grad J_S(theta) dot d_a; the error is bounded by L||d_a||^2/2 if the gate gradient is L-Lipschitz on the segment. Add the target-proxy discrepancy epsilon||d_a|| from CAD-08. Cost of constructing d_a and estimating a valid residual bound must be charged. Test a single shared gate VJP against exact rollout selection, one-step candidates, fixed repair, and uniform/random policies under measured-time budgets. Freeze new seeds and repair strengths, include cases where ordinary/deep/stop are optimal and known-shift repair is imperfect or costly. Compare candidate rankings and regret, then test positive target gain over direct repair reinvestment. Add a separate native verifier-labeled full-candidate ranking experiment (not open generation), with only public task and candidate fields as inputs and no solver target leakage. Do not reuse confirmation to tune selection. No paid rollouts.

CAD-08 dedicated and general CI passed at head 8c7f0aac. CAD-09 local-style and native-projected runs are added to hosted workflow; pending.
