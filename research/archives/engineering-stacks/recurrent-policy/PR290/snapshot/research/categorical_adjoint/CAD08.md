# CAD-08: target-proxy sentinel evaluations

## Reproduction

`python research/categorical_adjoint/cad08.py > cad08-receipt.json`

CPU float64, PyTorch 2.10.0+cpu, single thread. CAD-07 model, width 16, four shared visits; 32 common warmup updates, maximum 96 subsequent updates. Four fresh seeds 3109, 3407, 3701, 4001, crossed with CAD-05 arithmetic, table and evidence projections. One uniform curriculum per panel; 4 candidate interventions every 24 steps. Generate 16 extra shifted worlds using independent seed offset 810000 and CAD-05 local_world(..., True), rejecting any encoded input hash overlapping earlier splits or proxy picks. Exclusion uses confirmation input hashes, not labels; this is a known-shift, independent-instance experiment, not a blind discovery of unknown shift. In native mode the proxy remains local and the native generator supplies the other splits; the proxy and native encodings need not have identical distributions. No sealed_poison use for selection. Full native task-answer verification remains outstanding.

The 12 panels share generator families and seed indices and should not be treated as a sample of 12 independent task families. All thresholds are fixed before scoring confirmation: check every eight updates, minimum improvement .002, patience two, rollback to best qualifying state. Ordinary rule uses 16 ordinary gate examples, sentinel rule uses 16 structural-shift examples, mixed uses equal-weight mean of both (32 examples). Execute each rule online, check exact parameter equality with reference-trajectory checkpoint; fixed-duration baselines separately execute 0/16/32/64/96 postwarmup updates. Only after all choices are frozen within a panel score confirmation and shifted confirmation. Target oracle is retrospective minimum among 13 checkpoints and is not a deployable policy. Actual per-policy process CPU time includes training, evaluations and stopping logic; common warmup and data generation recorded separately. No CPU-time equality claim, no charge for experimental reference trajectory in policy times. All task outputs are projected six-class labels.

Local run 13.2868s, replay 11.7368s, all non-timing fields exactly match. All encoded input splits disjoint within each panel. 156 reference checkpoints, 36 online stopping runs, 60 separately executed fixed-duration baselines. Receipt SHA-256 a4794ad03ae383a893b5af17ef0f7797969dc5d8637c63767142048e0e5a831e; replay 95ef6725e1155a80c8e9d81b2a55f5628553f3da1fda3a7743b2506f214449ad. Local CAD-07 source matches hosted blob dc2dd20cafa56b36a53eee23910009da37263339. CAD-05 helper was reconstructed in CAD-06 because GitHub was unreachable from the local container; one prior panel checked against original receipt. CAD-08 import ordering adjusted after replay; no mathematical changes. Hosted CI uses original repository helper.

## Results

|Policy|Charged updates|Deployed updates|Ordinary loss|Ordinary accuracy|OOD loss|OOD accuracy|OOD regret|Mean CPU ms|Gate examples|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Ordinary|48|36.6667|1.359652|.421875|2.140991|.149740|.250694|123.867|112|
|Sentinel|30.6667|14.6667|1.742264|.230469|1.917239|.171875|.026942|81.917|77.333|
|Mixed|36.6667|20.6667|1.525439|.367188|1.966492|.177083|.076196|85.607|178.667|
|Fixed0|0|0|1.750107|.230469|1.907609|.173177|.017312|.001|0|
|Fixed16|16|16|1.697666|.272135|1.924127|.154948|.033831|34.682|0|
|Fixed32|32|32|1.620650|.347656|1.955232|.149740|.064936|65.624|0|
|Fixed64|64|64|1.372285|.460938|2.105769|.143229|.215473|132.742|0|
|Fixed96|96|96|1.231754|.505208|2.230481|.144531|.340185|194.770|0|

Retrospective oracle mean OOD loss 1.8902963. Sentinel improves on ordinary gate in 7/12 panels and on fixed0 in only 2/12. Mean sentinel gain over ordinary by family: arithmetic .011791, table -.029708, evidence .689174. Thus the pooled improvement is driven mainly by evidence retrieval. Mixed improves over fixed0 in 3/12. The immediate-stop baseline achieves the lowest mean OOD loss among tested prospective policies. Sentinel and mixed incur extra compute and offer no demonstrated advantage over that baseline on OOD loss; mixed offers an ordinary-accuracy tradeoff. Accuracy remains weak and class priors may be nonuniform.

For each of 132 dependent adjacent checkpoint comparisons, compute preceding eight-update gate improvement and following eight-update target-loss improvement. Descriptive pooled Spearman rho and sign agreement:

|Gate|Same-block target rho|Next-block target rho|Next-block sign agreement|
|---|---:|---:|---:|
|Ordinary|-.421058|-.377808|.371212|
|Sentinel|.662776|.489181|.659091|
|Mixed|.070346|-.042843|.515152|

This establishes observed predictive alignment on these projected fixtures, not a certified gradient-discrepancy bound, population correlation, or end-to-end learning advantage. Proxy samples reflect known structural shift; independent confirmation is never scored during stopping.

## Theory and next gate

For actual displacement d, target J_Q and proxy J_S, let G_D(d)=J_D(theta)-J_D(theta+d). If ||grad J_Q-grad J_S|| <= epsilon along the segment, then |G_Q(d)-G_S(d)| <= epsilon||d||, by integration. If proxy predicted gain exceeds the bound, target gain is positive. With a positive compute price lambda, accept only if the lower bound on target gain exceeds lambda*C. The empirical sign agreement does not certify epsilon. Use independently generated sentinel checks across plausible target shifts, paired intervention gains and held-out confidence intervals. 

CAD-09: test whether the sentinel is useful for choosing a *different action* (training on a shifted/repair curriculum, change loop depth, or stop), with equal-cost random and fixed controls. Include a strong no-extra-training control and independent final confirmation; separate proxy selection from gate calibration. Use native full-answer verifier training/eval where possible, and retain projected metrics separately. Prefer pilot exact-answer classification on native candidate pools with verified acceptance and no solver information in model inputs; explicitly label as candidate ranking rather than open generation. Account for candidate generation, evaluation and training CPU costs; report per-family results and clustered uncertainty. Require positive target gains over immediate stopping before any corpus-admission claim. No paid rollouts.

## CI

At CAD-07 head 4d387b45 the dedicated experiment run 47368724390 and general CI run 47368724774 succeeded. CAD-08 local/native-projected executions added to the same workflow; pending hosted results.
