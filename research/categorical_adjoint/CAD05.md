# CAD-05: curriculum under a shared work budget

CPU-only local run and independent replay, PyTorch 2.10.0+cpu, float64, one thread. Run:

```sh
python research/categorical_adjoint/cad05.py > cad05-receipt.json
# Native DataGoblin task adapter (separate experiment):
python -m pip install -e .
python research/categorical_adjoint/cad05.py --native --seeds 613 > cad05-native-receipt.json
```

## Design and scope

Three local task families inspired by the repository's RLT gym: arithmetic program (answer mod 6), table transform (retained record count mod 6), and evidence retrieval (six-way color label). Structural OOD variants have eight instead of four instructions including a conditional, 12 instead of seven table rows and changed multipliers, or an extra alias join. Table projection omits weighted totals, evidence projection omits citations; exact full-task verification is not measured. Independent models per family; no claim of transfer to an unseen family. Width-8 single-head attention, two tied visits, public numeric input encoding with explicit position. Smooth Adam, 32 shared warm-up updates. Each panel has 96 background worlds, 16 candidate worlds, 16 selector-dev worlds, 16 gate-dev worlds, 64 ordinary confirmation worlds and 64 shifted worlds; encoded inputs deduplicated across the splits. Three seed pairs, 4 decisions each, 9 policies; 81 runs, 324 decisions. Raw receipt includes candidate world digests, input hashes, selection weights, per-round cost and extra training steps.

The native adapter calls generate_tasks, reference_answer and verify from DataGoblin's src/datagoblin/training_gym/rlt_gym/tasks.py, with generator-provided train/calibration/ordinary_test/ood_test splits, no use of sealed_poison for selection. Candidate pool carved from train, gate split carved from calibration. Only the projected target is learned. Native mode is wired into hosted CI but has not been locally run; the local receipt uses independent schema-inspired fixtures. All reported numbers below are from those local fixtures.

## Cost policy

Per-example forward = 1 work unit, forward+gradient = 3, additional meta HVP = 6; these are declared heuristic weights, not measured FLOPs or equal actual CPU time. Fixed sequence and model shapes. 576 units per round. Every arm takes the first candidate-weighted update (candidate mass 0.5, all four candidates evaluated even with vertex weights) and two background updates. Spend spare budget on whole background minibatches of eight, pre-sampled with common random seeds. Remaining budget smaller than a minibatch is unused. Costs of initialization, common warm-up, final evaluation, local generator, bookkeeping and cheap selection logic are excluded from the work proxy. Actual selection and training process CPU seconds are recorded separately. Horizon three scores future dev loss through three smooth Adam updates; adaptive escalates from one if gap between top two scores <= 20% of score range. Gate-mix chooses uniform, half-step, or vertex on a disjoint gate-dev split, by actual one-step retraining. This is a discrete line search, not a certified curvature approximation. Exact oracle evaluates all four vertices using three-step dev loss. Oracle is greedy, not globally optimal.

## Local results

7.5535s wall time. 81/81 training runs completed, all nine panels' world and encoded input hashes are disjoint within each panel, all choices have unit simplex mass. Replay matches every non-timing field. Original receipt SHA-256 acf718b2d8e726945eb29f183832a0e95848cb414f852eb24825b4714a0163fc. Work ranges 2224 to 2304 units (3.47% of cap).

|Policy|Mean ordinary loss|Mean OOD loss|Mean ordinary accuracy|Mean OOD accuracy|Mean updates|Mean CPU seconds|
|---|---:|---:|---:|---:|---:|---:|---:|
|uniform|1.742440|1.866698|.234375|.166667|92|.089187|
|random|1.744376|1.868880|.237847|.166667|92|.090197|
|hard|1.741466|1.860155|.237847|.166667|92|.090241|
|alignment|1.742366|1.867101|.223958|.166667|84|.094421|
|hyper1|1.746080|1.855447|.217014|.166667|68|.081474|
|hyper3|1.746893|1.833926|.222222|.175347|44|.081873|
|adaptive|1.753268|1.839138|.217014|.166667|46.3333|.075346|
|gate_mix|1.749557|1.835374|.236111|.166667|40|.077057|
|oracle3|1.755876|1.820469|.218750|.182292|24|.086095|

Hardness beats uniform ordinary loss 6/9, alignment 5/9, hyper1 3/9, hyper3 4/9. Adaptive escalates in 15/36 decisions. This result qualifies CAD-04: gains at equal actual updates need not survive charging selector work. Lower OOD loss at expensive selectors may be due to fewer updates or reduced overfitting rather than better data choice. OOD accuracy is near chance. No strong inference from nine small panels, reuse of dev objectives, projected tasks, and an uncalibrated cost proxy. No native-model, end-to-end gym success, population-level generalization, or equal-wall-time claim.

## CAD-06 next gate

Freeze new independent task seeds and larger width/training budgets; use the native adapter and compare against full verified task outputs. Separate selector-policy effects from number of training updates by adding uniform and random controls matched to each expensive arm's exact update schedule, plus budget-reinvestment controls. Evaluate repeated CPU process-time-matched runs with measured cost weights calibrated on training-only fixtures, include generator costs. Measure uncertainty across independent seeds; retain all negative results. Test learning-curve early stopping and a regularization control before attributing OOD improvement to hypergradient selection. Use full task families and prospective confirmation only; no paid rollouts.
