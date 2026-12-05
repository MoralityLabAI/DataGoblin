# GODEL-RLT-02: variable recurrent depth, transition-label shortcut and message interventions

Date: 2026-12-05 Asia/Taipei. CPU exploratory finite-world follow-up to GODEL-RLT-01.
No Lean proofs, V3 data, or pretrained model training.

## Matched experiment

18 fits: 3 seeds (131,149,173), 2 depth schedules, 3 objectives. All use the
same 8,514-parameter relational recurrent architecture from the prior pilot.
120 AdamW steps, batch size 24, LR .002, CPU PyTorch 2.10.0+cpu, one thread
and deterministic algorithms. Within seed initialization, sample order and
shuffled-label permutations match. Fixed2 uses 120 two-visit forwards;
variable123 uses 40 each of one, two and three visits in shuffled order.
Both have 240 recurrent cell visits summed across the training batches
(5,760 example-visits); this matches nominal cell work rather than measuring
hardware FLOPs or time. The auxiliary loss coefficient is .5, with balanced
binary cross entropy for productive transitions, or shuffled labels;
policy-only has the same head but no auxiliary loss.

64 TRAIN roots (chain6/fork6), 24 DEV roots from those families,
48 new held-out roots (24 ladder6, 12 braid8, 12 split8). 18 symbols,
24 rules, symbol/rule permutations, distractors that never produce
ancestors of the goal. 504 train state examples and 423 common held-out
states, including occasional productive distractor steps. Oracle breadth-first
search over goal-ancestor rules verifies shortest proof length on all 136
roots. Unique producers and absence of distractor effects on core facts make
that restriction exact for these constructed worlds. The reference transition
function is shared with the generator and evaluator. Greedy policy selects
from all 24 actions; proof budget is shortest length +2 (8 or 10 actions).
No test family is used in training.

## Results: solved within budget

Each cell aggregates three seeds on the same 48 roots, denominator 144.
The trials are paired and not 144 independent theorem lineages.

| Schedule | Objective | V=1 | V=2 | V=3 | V=4 | V=6 |
|---|---|---:|---:|---:|---:|---:|
| Fixed2 | Policy | 105 | 131 | 101 | 23 | 1 |
| Fixed2 | True | 124 | 141 | 130 | 68 | 1 |
| Fixed2 | Shuffle | 104 | 132 | 98 | 35 | 1 |
| Variable123 | Policy | 111 | 114 | 111 | 96 | 57 |
| Variable123 | True | 124 | 109 | 98 | 79 | 12 |
| Variable123 | Shuffle | 114 | 123 | 117 | 90 | 48 |

At depth 2 fixed true scores 141/144 vs policy 131/144 (+6.94 percentage
points) and shuffled 132/144. The true model solves 112/144 in optimal
action count. At depth 6 variable policy scores 57/144 vs fixed policy
1/144; variable true scores only 12/144. Variable true depth-2 results
are 48,18,43 per seed, and depth-6 results 2,0,10. Instability is substantial.
Variable policy depth-6 results are 0,45,12; no universal extrapolation claim.
DEV depth 2 counts (denominator 72): fixed policy/true/shuffle 69/71/69;
variable policy/true/shuffle 69/65/69.

## Shared-state balanced accuracy

| Schedule | Objective | V=1 | V=2 | V=3 | V=4 | V=6 |
|---|---|---:|---:|---:|---:|---:|
| Fixed2 | True | .9862 | .9961 | .9622 | .8171 | .6541 |
| Variable123 | True | .9756 | .9861 | .9904 | .9807 | .8802 |

All objectives are evaluated against identical held-out states. There are
10,152 candidate labels (1,617 positive, 8,535 negative). The analytic
gate using local input features (satisfied antecedents = antecedent count,
conclusion not yet known) is correct on 10,152/10,152. This is also exact
by construction. The productive/no-op prediction task admits a local
shortcut and cannot establish that latent goal-directed inference improved.
The policy-only auxiliary head is untrained and its accuracy is diagnostic
only. The shared bank excludes model-dependent selection bias from the
auxiliary metric, but samples a restricted set of states.

## Interventions at inference depth 3

On visit index 1 (second visit), both directed relational message tensors
are zeroed or rotated by one rule index. The local residual and all other
visits remain intact. Counts below are /144.

| Schedule | Arm | Intact | Zero messages | Rotate messages |
|---|---|---:|---:|---:|
| Fixed2 | Policy | 101 | 129 | 41 |
| Fixed2 | True | 130 | 135 | 56 |
| Fixed2 | Shuffle | 98 | 130 | 38 |
| Variable123 | Policy | 111 | 100 | 52 |
| Variable123 | True | 98 | 102 | 61 |
| Variable123 | Shuffle | 117 | 123 | 59 |

These interventions show sensitivity to message content, with zeroing
sometimes beneficial. They do not isolate a semantic circuit; the
perturbations may be out of distribution and zeroing does not eliminate
the residual/local transformation or information from other visits.

## Consequence for BPD and the next gym

Retain the fixed-depth gain and the variable-depth negative result together.
The next target should require nonlocal goal-directed computation: predict
the minimum remaining proof length or the change in it under candidate
actions, using held-out graphs with alternate producers and counterfactual
rule edits. Compare against the analytic local gate and an exact search
oracle. Control for label shortcuts, compute, training schedule, and
fixed-bank versus on-policy metrics. Distinguish interventions on an
auxiliary readout from interventions on the recurrent policy. Select any
stopping rule on development only, then freeze fresh confirmation families.

## Custody

Exact executable source snapshot: research/goedel_rlt_02/depth.py.txt.
The text extension preserves the originally executed bytes outside normal
production Python lint discovery. Replay in an environment with CPU torch:

    python research/goedel_rlt_02/depth.py.txt > depth_receipt.json

Source SHA-256: 96e5d0d096ea52a3126f51652cbf75995aa2447f084332a4e7f69d3a73e7766e
Git blob SHA-1: 60603398bbf86b76757a94cb8fb495cf5b070313
Original receipt SHA-256: b942f057a527733a5f167879a56dae814f587474bc3e1b967c38bc68bff2859f
Chat archive GODEL-RLT-02-cpu-pilot.zip SHA-256:
7e7a4e9e548351989483125d6978735db86f315c988e8e1a8d222a495ea5d28d.
The full per-root receipt is retained in the attached archive rather than
committed as JSON. The original run completed; a second full replay has
not been conducted. Prior PR head 1c9a7b81060c99721da3561b301c810528ff6063
passed hosted CI (run 47426336939). New head CI is separate.
