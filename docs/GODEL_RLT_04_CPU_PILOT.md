# GODEL-RLT-04: paired counterfactual loss and recurrent message patches

Date: 2026-12-05 Asia/Taipei. Exploratory synthetic Horn deduction, CPU only.
Nine matched fits and a deterministic full replay. No Goedel-V3 corpus,
Lean replay, pretrained-model training or paid inference.

## Protocol

Use the prior 8,514-parameter relational tied-cell model. Each example
contains two reachable graph/state contexts differing by a single other-rule
deletion (represented by an inert self-loop). Candidate index, full candidate
input row, and immediate successor are identical. Randomly reverse pair
orientation. Define Q = d(S)-d(T(S,a)), and signed target delta = Q1-Q0.
Keep up to eight examples per root per endpoint class (00,01,10,11) from
the first ten distinct oracle/noise states. This is a stratified diagnostic
bank, not an estimate of natural graph-edit frequency.

36 TRAIN roots from the three GODEL-RLT-03 train templates, 12 fresh DEV
roots of those templates, and 30 fresh HELD roots (10 each cf_cross,
cf_three, cf_bridge). The three held structural templates were fixed in
the script before fitting and differ from the earlier held templates.
No model fitting uses held roots. Root and structural-template counts
are more meaningful than nominal pair count for uncertainty.

| Split | Roots | 00 | 01 | 10 | 11 | Total |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN | 36 | 288 | 288 | 286 | 288 | 1150 |
| DEV | 12 | 96 | 96 | 96 | 96 | 384 |
| HELD | 30 | 240 | 236 | 238 | 240 | 954 |

All 78 root distances agree with separately implemented unpruned BFS.
For the first 12 flipping pairs in each split, verify four distances
(original/edited current/successor) against BFS: 144 additional distance
comparisons. All passed. Both contexts are reachable and candidate
productivity is checked for every enumerated pair. The oracle remains
restricted to monotone finite Horn worlds.

Seeds 131,149,173; PyTorch 2.10.0+cpu, deterministic algorithms, one thread;
90 AdamW steps, LR .002, 16 pairs per batch (four of each endpoint class,
sampled with replacement). Train variable depth 1/2/3, 30 batches each,
5,760 graph-example visits per fit. Arms share initialization, batch order,
depth schedule, policy and Q losses. Common objective: optimal-action-set
cross entropy + .5 balanced Q BCE over productive candidates in both graphs.
True delta adds MSE of sigmoid(Q-head) difference against signed delta.
Shuffled delta permutes the signed targets within each batch. Coefficient 1.
The new label is derivable from the common endpoint labels; it provides
a different training objective, not additional target information.

## Held-out results

At depth three, counts sum over the same 954 pairs in each of three seeds.
The 1,422 flip observations are repeated measures on 474 actual pairs;
there are 1,440 nonflip observations. Proof completion uses the original
30 unedited held worlds, shortest proof length +2 budget.

| Metric | Q | True delta | Shuffled delta |
|---|---:|---:|---:|
| Proofs completed /90 | 82 | 81 | 81 |
| Correct policy probability shift direction /1422 | 1134 | 1141 | 1117 |
| Correct Q-logit shift direction /1422 | 912 | 914 | 898 |
| Both Q endpoints correctly classified, flips /1422 | 185 | 137 | 189 |
| Both Q endpoints correct, all pairs /2862 | 1238 | 1154 | 1216 |
| Both greedy actions optimal /2862 | 2015 | 1933 | 2018 |
| False Q flips on nonflip pairs /1440 | 33 | 33 | 39 |
| Mean oracle-signed Q-logit shift (flips) | .44276 | .52772 | .38414 |
| Mean oracle-signed candidate probability shift | .22944 | .21650 | .23072 |

Directional metrics require signed shift > 1e-7. Q classification uses
logit >0. Policy direction measures candidate softmax probability, so
changes elsewhere in the graph can shift it through the denominator.

Depth sweep: proof completion (/90) at visits 2,3,6:
Q: 80,82,53; true delta: 79,81,54; shuffled delta: 81,81,51.
At six visits, Q per seed 3/25/25, true delta 3/24/27, shuffled 5/24/22.
All schedules collapse substantially for seed 131. True-delta supervision
increases signed Q shift at trained depth three but does not improve
joint label accuracy or proof completion. Retain this negative result;
there is no evidence here for a useful increment over common Q training.
Limited seeds, template diversity and multiple observed depths prevent
population-level or confirmatory claims.

## Message patch diagnostic (depth 3)

At the second recurrent visit, replace the recipient's incoming and
outgoing relational messages with donor messages from its paired graph.
The recipient's other computations are unchanged. Compare aligned
whole-message replacement, candidate-only replacement, one-rule cyclic
rotation of donor messages, and self-patch. Intact patch implementation
agrees with ordinary forward within tolerance; self-patch is exact.
For true-delta arm (1,422 repeated flip observations):

| Intervention | Correct oracle-signed policy shift | Mean signed probability shift | MAE to natural donor probability shift |
|---|---:|---:|---:|
| Natural graph edit | 1141 | .21650 | 0 |
| Aligned donor messages | 1100 | .06153 | .16934 |
| Candidate-only donor messages | 629 | .01982 | .21439 |
| Rotated donor messages | 788 | .01745 | .44857 |
| Self patch | 0 | 0 | .23415 |

Aligned donor patch transfers the correct direction more often than the
rotated control and recovers 28.4% of the natural mean signed shift.
The aligned patch also improves donor-shift MAE relative to self patch.
Q-only baseline aligned patch: 1104/1422 correct directions; shuffled-delta
baseline: 1092/1422. Thus the result is not specific to delta supervision.
The whole-message intervention acts on every rule and is not a minimal
circuit localization. A sign-correct probability shift is weaker than
joint classification or correct causal abstraction. The control may be
out of distribution. No general mechanism or mediation fraction is proven.

## Next gym

Freeze the selection of target, depth and patch metrics before fitting.
Instead of redundant endpoint/delta losses, test proof-distance
Bellman consistency and calibrated ranking among productive actions.
Use structural counterfactuals for held-out evaluation, add independent
random-topology families, and compare an explicit symbolic gate/shortest
path baseline. Require joint correctness on flipped and nonflipped pairs
and a gain in actual verified proof completion before promoting a loss.
Use paired root-level comparisons rather than treating pair/seed rows as
independent. Only transfer to Lean after the separate custody/replay gate.

## Reproduction

Copy archived runners to base.py, distance.py, paired.py:
- research/goedel_rlt_02/depth.py.txt
- research/goedel_rlt_03/distance.py.txt
- research/goedel_rlt_04/paired.py.txt

Run with CPU torch installed:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paired.py > receipt.json

Executed a second full replay and obtained byte-identical JSON receipt.
Archive contains exact sources, full receipt and both run logs. The raw
receipt is retained as chat artifact rather than committed to GitHub.

SHA-256:
- base.py: 96e5d0d096ea52a3126f51652cbf75995aa2447f084332a4e7f69d3a73e7766e
- distance.py: 8c15b3c71298127bdff3ff4336a4988bc3db8fd3add833594b29d612ceb6a20a
- paired.py: f200d0c900bb2c47b704c029fa8c9ce26b34f3dc69ef76aed1ea80bd0cd44989
- receipt.json and replay.json: e0715dccd63eeeb1bacae6985f5be73595e410ff7c7c79186f51b1cd2086c89e
- GODEL-RLT-04-cpu-pilot.zip: 11a5f724e0d645447d996e5594250954a0c513d2db1eb2167b3aa7cbf233595e

Exact paired.py Git blob: 99a6c906e5f1ffacee268736f54c01b6e7a3e9fc.
Previous PR head 5cd7bee05e44dccdcd7e5b342f91f01fcf389aa7 passed hosted
CI (run 47429289650). New head requires its own CI verdict. V3 source
custody remains unresolved.
