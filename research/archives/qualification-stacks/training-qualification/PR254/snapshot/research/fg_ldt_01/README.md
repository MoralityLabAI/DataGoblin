# FG-LDT-01: looped multi-token prediction and adaptive drafting

Paper: Suleymanzade et al., Looped Models are Fast Multi-Token Predictors, arXiv:2611.33896v1, https://arxiv.org/abs/2611.33896. Independent reference implementation, not a reproduction of native Floodgates results.

## Reproduce (CPU-only)
From this directory with CPU PyTorch installed:
```sh
python gym.py --steps 100 --draft-steps 120 --seed 711 --out results.json
python qualify.py --steps 160 --draft-steps 160 --seed 712 --out qualification.json
python contracts.py
```
No model downloads, external API, GPU or paid job. Python 3.10+; executed with PyTorch 2.10.0+cpu, one thread. Scripts intentionally standalone; do not import into production runtime. Fresh procedural root keys are deduplicated across splits within each run. A 20-token toy vocabulary and weak 18,656-parameter four-pass weight-tied attention model are used. Draft-only residual adapter and full-rank value transport are reference simplifications; the latter is not a matched-parameter low-rank comparison. Verifier weights frozen after training. Extra elastic passes were not separately trained. All test results exploratory, no prospective promotion gate.

## Measured reference receipts
Stage A: seed 711; 384/48/32 train/dev/test roots. 100 steps each verifier, 120 steps each adapter. 384 committed tokens per arm; all 11 arms greedy parity, verifier hash unchanged. Baseline autoregressive 1167.43 tok/s; lookup 869.16; shallow sequential 262.69; shallow cache 975.39; deep cache 786.67; transport 987.60; elastic 831.79; learned policy 813.38; spectral ablation 671.92; random ablation 900.03; oracle 130.60. Transport recovers accepted-prefix deficit but does not improve actual CPU latency. Wall time is local synthetic timing, not portable. Committed per cycle respectively 1.000, 1.333, 1.512, 1.670, 1.422, 1.677, 1.745, 1.677, 1.555, 1.714, 1.770. Oracle includes search cost.

First/final-loop test NLL: final-only 2.915043/2.792130; all-depth 2.824141/2.792522; all-depth+MTP 2.820977/2.793869. Controller one-step surrogate 0.186350 vs fixed 0.194597 and offline oracle 0.276957; no learned-policy win.

Stage B: seed 712; 384/64/64 roots. 160 steps each verifier and adapter. Mean accepted draft prefix 0.828125/1.015625/1.093750 for final-only/all-depth/MTP; final-loop test NLL 2.683547/2.721452/2.729356. Teacher first-token task accuracies 9.375%/7.8125%/6.25%, so draft agreement is not evidence of reasoning performance. Forced rollback 152/152; max KV absolute discrepancy 9.5367431640625e-7 and max logit discrepancy 1.430511474609375e-6. Exact rational one-token split 225 ternary distribution pairs; complete length-four sequence law 2187/2187 binary kernel/width comparisons. These enumerate probabilities; stochastic PyTorch sampling is not implemented or qualified. No Lean installed in execution sandbox.

Component removal: selected top two residual-adapter rank components by development NLL effect; test selected-ablation NLL greater than sham in all three variants. Nearest-norm shams only, unequal perturbation norms; prefix effects mixed. Not a validated BPD mechanism. The Stage A covariance direction ablation is also rank-only. Avoid any promotion on these observations.

Executed source Git blobs: gym.py 6c568af1ed1c1949e5c03e33c06fb307d8ba0e57; contracts.py c5ccfa5094368bd09b270b16bf4070d1a809024f; qualify.py 1ad371eca59eeaeff60c88c58b2b2ab37dacf672.

## Native experiment order
1. Freeze original 10M checkpoint and tokenizer; do not edit current pretraining checkpoint. Qualify loop schedule, per-pass K/V cache read and causal block verification on CPU. Check cache lineage, EOS, cancellation, padding, batch/precision parity and context edges. Repeat with 100M only after passing.
2. Compare all-depth and final-depth supervised training on cloned weights with native MTP head widths 1/2/4/8/16 and objective weights .01/.05/.1. Matched processed nonpadding tokens, parameters, optimizer and FLOPs; measure final NLL, downstream task quality and draft acceptance. Record training overhead and data distribution. Draft adapter experiments freeze verifier.
3. Compare shallow/deep/identity/learned rank 4/8/16 transport with parameter-matched shams. Evaluate pure autoregressive, lookup, sequential shallow, fixed Floodgates, elastic, learned LDT controller. Real end-to-end wall clock and RSS primary. Use EvalMath exact sampler and BPD matched-norm causal tests. Test deterministic greedy outputs and actual sampled distributions independently.
4. Fit controller on counterfactual timings and commits across verified prefixes. Include cost to choose action. Host retains sole commit authority. Use separate train/dev/sealed confirmation roots, fresh family holdouts, paired root bootstrap and timing repeats. Native GDK app to expose typed propose/verify/audit boundaries; no unverified state mutation.
5. Local Inkling 2 Mini/InkyNano use CPU-only route if supported. Ordinary completion API cannot reveal recurrence caches: require actual backend hooks or report blocked. Record checkpoint hashes, runtime build, precision, context, memory, throughput. No paid jobs, external rollouts, or native promotion without separate gate.

See sibling branches in LoopedTransformers, BPD, HybridTRMLDT and EvalMath for native workorders. Existing sealed BPD tests untouched.
