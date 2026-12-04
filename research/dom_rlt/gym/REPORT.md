# DOM-RLT-06 through 08B: finite-dose recurrent learning gym

Predecessor: DataGoblin #295 at fe890f7b4ed57bd23c54fb27da20fb63084d99b5. Follow the earlier DominoTree v4 analogy: conditional paths, verified outcomes, calibrated work, and isolated recurrent state. The present implementation concerns finite-world graph transport with an explicit semantic carrier; it is not a language-transformer or native BPD evaluation. Frozen source and protocol hashes passed. Local receipt/label audits passed; no sealed confirmation or full-model promotion.

## DOM06/07

Three paired seeds; 18 fits. 32 calibration roots and 64 development roots, two structurally disjoint families each, both absent from the archived corpus and prior listed DOM03/04/05 families. Same roots across prefix depths 6/10/16/32/64. Distinct eligible histories per depth. Two-action query suffix, same for each sibling, varies across roots. Every sibling shares the current node with its partner, has the opposite mode and requires a different terminal node. Independent oracle validates both histories. Calibration drives selection, development labels are read only for reporting. The exact compiled oracle passes all five depths.

| Arm | d6 | d10 | d16 | d32 | d64 | Committed proposals |
|---|---:|---:|---:|---:|---:|---:|
| Local teacher |188|146|81|20|3|384|
| Local shuffled teacher |0|0|0|0|0|384|
| Compiled terminal |192|192|133|10|4|384|
| Compiled annealed |192|192|192|188|161|384|
| Compiled guard |192|192|192|192|179|151|
| Compiled random rollback |192|192|192|188|186|151|

All accuracies are counts out of 192 paired model-world trials. Teacher vs shuffled teacher has identical local pretrain samples, counts and optimizer settings. Learned initialization still degrades at long depths; compiled initial weights are prior knowledge. All sequence arms propose 128 updates per seed; same calibration/snapshot work. Guard uses oracle labels on calibration, and random rollback matches its committed-update counts (70/26/55). Guard fails to beat random rollback at d64. This does not test improvement on a separate task.

### Finite-dose localization (compiled annealed)

| Channel direction | Rank | d16 donor hits /384 | d64 donor hits /384 | d64 sham mean /384 |
|---|---:|---:|---:|---:|
| Clean gradient |1|119|123|4|
| Clean gradient |2|384|326|4|
| Path second moment |1|384|328|4|
| Integrated path gradient |1|384|328|6.5|
| Central finite difference |1|384|328|6.5|
| Known mode axis |1|384|328|n/a|

Full donor swap: 384/327 hits at d16/d64. Clean donor target: 0/4. All ranks/methods, including weak shuffled-teacher results, are in raw receipts. The known mode axis is an analytic reference, not blind discovery. Calibration uses donor-vs-recipient true terminal-node margin; no label-free discovery claim. Each method is compared with its own per-node L2-dose-matched orthogonal random controls; between-method doses differ. Max absolute dose residual 3.58e-7. Increasing gradient rank also recovers the mode, so integration is not uniquely necessary. The path methods identify a useful rank-one axis on this population; no causal native BPD or large-model conclusion.

For a piecewise differentiable scalar margin f and a straight state segment on which f is absolutely continuous, the fundamental theorem gives f(h+delta)-f(h)=integral_0^1 grad f(h+t delta) dot delta dt (derivative a.e.). It explains why clean-state gradients can miss a finite change. The sampled path-gradient covariance, mean-gradient covariance and finite differences are different estimators; the identity alone does not guarantee eigenvector recovery. The long-horizon error bound in DOM05 motivates retaining intermediate state fidelity; terminal accuracy at the training horizon is insufficient evidence of compositional fidelity.

## DOM08/08B: plasticity and support

15 fits teach a new relation-query head on the compiled recurrent carrier. The task is a binary readout of the next relation at the history prefix; the next action is public. All 1314 archived query suffixes were (0,1). Every arm failed all action-one sibling pairs in development. This exposed a support failure, not a measured architectural inability to learn XOR. The registered amendment changes only training action support, with alternating 0/1 across root rows, exact prefix labels, identical update counts and paired seeds. It reuses development data, so it is diagnostic rather than independent confirmation.

| Arm | Initial curriculum d64 old/new/joint | Balanced curriculum d64 old/new/joint |
|---|---:|---:|
| Full |192/96/96|192/192/192|
| Anchor |185/90/89|192/192/192|
| Frozen |192/96/96|192/192/192|
| Guard |192/96/96|192/192/192|
| Random rollback |190/94/92|192/192/192|

All five balanced arms reach 192/192 for old, new and joint paired correctness at all depths. The frozen carrier is enough for this readout task; neither guard nor backbone fine-tuning is needed. No result here establishes acquisition of a new recurrent algorithm. Balanced export produces 10512 exact train-only trajectories from 714 existing lineages, including 5100 disambiguating pairs; this overlaps DOM03 and must be deduplicated. Export keeps non-disambiguating queries with an explicit flag.

## Gym and evidence

Independent oracle and mode-reset smoke: 320/320 versus 0/320 terminal paired correctness, 640 public branch packets. The external interface scores exact node, mode, next relation and optional step trace; text scores alone do not establish causal internal state. Model-native interventions remain separate. Missing and duplicate responses are counted as misses. Fresh suite generation for an independent evaluator excludes archived/prior families and roots.

48 final fits across the two campaigns and amendment; original DOM06/07 process hit a local execution timeout after 13 fit receipts. Seed 613 was repeated in a new process using the identical frozen source and fixed suite; repeated first-fit checkpoint, intervention and guard receipts matched exactly, timing excluded. The merged canonical result contains 18 distinct fits and records the interrupted execution. The two plasticity campaigns each ran 15 fits. No paid API calls. Audit: 3588 independently verified original and generated branch traces, 115200 branch readouts recomputed from raw hit flags across all 48 fits. These are receipt checks; apart from the repeated subset no independent neural replay was run. No confirmation results. Hosted CI pending at authoring time.
