# DOM-RLT-05: transition operator initialization and release

Follow-up to DataGoblin PR #293. Frozen protocol and source hashes passed after running 18 paired CPU sequence fits and three shared local pretrains. The 848-parameter graph MLP has eight carried channels, a width-24 ReLU hidden layer, designated node/mode readout channels and fixed starting carrier. All recurrent weights are trainable. This architecture retains graph-specific message routing, a known initial mode and an explicit semantic coordinate system. Results establish feasibility for this architecture, not transfer to a full language transformer.

## Results

64 new graph roots with cycle family ((2,2,2,2),(2,3,3)), absent from archive and DOM03/04 listed probe/development families. Same roots evaluated at prefix depths 6,10,16 plus two-action suffix; distinct eligible sibling histories selected per depth by exact reachability. Independent inverse traversal checked every trace. Train depths 4/6 only. Each entry is the sum across three seeds on the same roots (192 paired trials, 384 branch trials). No independent confirmation or statistical significance claim.

| Arm | Initial d16 pairs | Final d6 pairs | Final d10 pairs | Final d16 pairs | Final d16 mode /384 |
|---|---:|---:|---:|---:|---:|
| Random terminal |0|0|0|0|193|
| Random joint |0|0|0|0|197|
| Local init terminal |23|192|190|172|370|
| Local init annealed |23|192|187|172|370|
| Compiled + noise terminal |192|192|192|57|326|
| Compiled + noise annealed |192|192|192|184|381|

The exact compiled control solved all 64/64 pairs at every depth; its mode-axis projection onto the donor changed every continuation to the donor's correct answer (128/128 branches at every depth). Local initialization is learned by MSE against the recovered local transition function on synthetic sparse states, rather than supplied exact weights. It requires 256 additional updates per seed; the 128 sequence updates and 848 parameters are matched, but total compute is not. A same-cost random/irrelevant local pretraining control is needed to distinguish the effect of the teacher signal from the effect of extra pretraining. Both local-init objectives reached 172/192 at depth 16; the annealing effect is specific to compiled initialization in this pilot. Compiled initialization explicitly embeds the learned mechanism and is not evidence of de novo learning.

At depth 16 the compiled terminal trajectory through steps 0/32/64/96/128 was 192/192/182/102/57, while compiled annealed was 192/192/192/192/184. Local terminal improved 23/54/93/133/172; local annealed 23/56/95/140/172. Terminal-only optimization after a correct initialization can degrade out-of-training-horizon computation while leaving short-horizon accuracy unchanged. Annealing joint-state supervision mitigated that loss (paired seed final d16 scores: 17/11/29 vs 56/64/64). These are exploratory fixed-arm results, not general performance guarantees.

## Selective causal edits

Rank-one gradient second moment of true-minus-best-other terminal joint logits at the prefix boundary, estimated on 64 archived training pairs only. For each held-out branch apply the donor-minus-recipient state difference projected onto this direction. Controls use eight random orthogonal directions, matched in per-node L2 norm (maximum absolute dose residual 2.39e-7). Analytic mode-axis projection is an additional reference, with its own dose, not a dose-matched comparison to the gradient direction. The gradient direction uses labels on calibration, and is a BPD-inspired proxy rather than native BPD factor decomposition.

| Arm (depth 16) | Clean donor target /384 | Full donor swap /384 | Mode-axis projection /384 | Gradient projection /384 | Mean matched sham /384 |
|---|---:|---:|---:|---:|---:|
| Local terminal |11|359|363|359|21.50|
| Local annealed |11|359|362|358|21.00|
| Compiled terminal |84|211|221|178|81.25|
| Compiled annealed |5|375|376|6|5.00|

The strongest compiled-annealed model preserves mode-specific causal transport, yet its leading gradient direction almost misses the mode axis (squared alignments .001/.098/.018) and gives only 6 donor hits versus 5 for matched shams. Local terminal models have alignments .669/.618/.954. Saturation, competing directions, and rank restriction are possible explanations; this run does not distinguish them. Full-state swap is a donor replay control, not evidence of selective mode localization. Mode-axis edits change the designated readout coordinates; they are not blind discovery. A discrete branch intervention and a local derivative need not agree; finite-dose gradient integration and multi-rank calibration are the next tests.

## Theory

For binary action a and mark b, the ReLU gate for the selected relation r=R(a,m) and output mode T(m,b) is

    g(x,a',b') = ReLU(x + (2a-1)a' + (2b-1)b' - a - b).

For x in [0,1] and a',b' binary, g=x when (a',b')=(a,b), and zero otherwise. Eight units therefore realize the exact recovered XOR transition on the one-hot carrier, with the two incoming relation messages and mark. The identity is exact algebra; correctness of the hard compiled recurrence follows by induction while inputs remain legal. No Lean proof was run here. Soft learned weights and unrestricted off-manifold interventions do not inherit that guarantee.

An approximate recurrence F with local error epsilon relative to target F* and Lipschitz constant L for F on a domain containing both trajectories has error e_{k+1} <= L e_k + epsilon, hence e_k <= L^k e_0 + epsilon sum_{j=0}^{k-1} L^j. This is a sufficient bound, not a measured Lipschitz estimate. The training evidence motivates using long-horizon mechanism retention as a separate ECTL capability observable; short-horizon task loss alone does not certify that property. Finite-dose causal transport can also escape gradient proxies.

## Reproduction

From this directory, with DOM04 and the archived corpus available:

```sh
sha256sum -c frozen_design.sha256
python run.py --prior ../04 --corpus ../history/followup/train_pairs.jsonl --out replay.json
```

Local paths for this execution were `../dom_rlt_04` and `../dom_rlt_01/followup/train_pairs.jsonl`. CPU PyTorch 2.10.0+cpu, one thread, deterministic algorithms. Campaign wall time 7.65 s excluding dataset preparation and initial oracle checks; no paid calls. Full receipts in results.json. Hosted CI and independent replay remain outstanding. No Aleph promotion.
