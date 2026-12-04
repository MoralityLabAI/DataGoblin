# GODEL-RLT-03: shortest-path labels and counterfactual graph edits

Date: 2026-12-05 Asia/Taipei. Exploratory CPU-only finite Horn-world experiment.
This is not a Goedel-V3 or Lean model evaluation. No paid model calls.

## Design

Reuse the GODEL-RLT-02 relational recurrent model (8,514 parameters) and
exactly match initialization, sampled batches, 100 AdamW updates, batch 24,
LR .002 and 200 recurrent cell visits summed over batches (4,800
example-visits) within each seed. Fixed2 uses 100 depth-two batches;
variable123 uses 25 depth-one, 50 depth-two and 25 depth-three batches.
Seeds 131,149,173. CPU PyTorch 2.10.0+cpu, deterministic algorithms, one
thread. Five arms: multi-optimal policy cross entropy only; local productive
bit BCE; shortest-path bit Q BCE on productive candidates; shuffled Q BCE
with the same productive-candidate mask and label counts per batch; absolute
successor distance regression (d(T(S,a))/8 with MSE). All auxiliary losses
weighted .5. The same auxiliary head exists in all arms.

Q(S,a)=d(S)-d(T(S,a)) is either zero or one in these monotone unit-cost
problems, because reachable states only accumulate facts and an action
reduces the remaining distance by at most one. Q=1 identifies shortest-path
actions; the common policy objective already supervises that set, so Q
supervision is redundant at the target-information level. Absolute distance
contains additional state information. Loss scale and mask differ between
local, Q and distance arms; only Q/shuffle compare identical objective form
and mask.

60 TRAIN and 24 DEV worlds from three templates (parallel, join, shared).
48 held-out worlds, 16 each from reconverge, overlap and nested OR templates.
The graphs contain alternative producers and randomly permuted symbols/rules,
18 facts, 24 rules; distractors cannot produce core facts. Minimum proof
length is 5 for train/dev, 6 or 7 for held-out. The held-out worlds are
distinct roots but only three structural templates; this is limited
topological generalization, not 48 independent proof structures.
Generate three oracle/noise trajectories per world with 45% probability
of choosing a productive suboptimal action when available; deduplicate states
per root. Fixed train bank 1,284 states, held bank 1,216 states.

A memoized shortest-path recursion over goal ancestors agrees with a
separately implemented, unpruned BFS on 132/132 initial states and 24/24
sampled held-out intermediate states. Monotone Horn transitions are the
reference semantics. Greedy neural inference has no oracle input; evaluate
with a budget of shortest length +2 actions. Oracle itself solves all roots.

## Held-out results

Counts /144 (three seeds x 48 paired roots); visits 1,2,3,4,6.
All results exploratory; depth choice was not prospectively frozen.

| Schedule | Objective | V1 | V2 | V3 | V4 | V6 |
|---|---|---:|---:|---:|---:|---:|
| Fixed2 | Policy | 38 | 93 | 64 | 11 | 0 |
| Fixed2 | Local | 40 | 91 | 91 | 58 | 26 |
| Fixed2 | Q | 43 | 93 | 68 | 28 | 0 |
| Fixed2 | Shuffled Q | 39 | 95 | 68 | 13 | 0 |
| Fixed2 | Distance | 39 | 89 | 67 | 11 | 0 |
| Variable123 | Policy | 48 | 87 | 83 | 73 | 63 |
| Variable123 | Local | 48 | 84 | 84 | 87 | 73 |
| Variable123 | Q | 49 | 89 | 95 | 86 | 66 |
| Variable123 | Shuffled Q | 47 | 94 | 85 | 71 | 54 |
| Variable123 | Distance | 44 | 83 | 83 | 84 | 54 |

At fixed depth 2, Q ties policy and trails shuffled Q. At variable depth
3, Q solves 95 vs policy 83, shuffled 85 and local 84; per-seed Q counts
26,32,37 versus policy 25,27,31 and shuffled 31,20,34. At depth 6
local beats Q, 73 vs 66. Fixed-depth policies collapse at depth 6 except
local (26/144). Variable training improves extrapolation in these runs,
with variable local best among observed depth-six configurations.
Exact optimal-length completion is poor: all variable-depth arms obtain
0/144 at depth 3, and all fixed-depth arms obtain 0/144 at depth 2.
The +2-action metric must not be interpreted as efficient optimal planning.
There are substantial seed effects, multiple comparisons and no
preregistered confirm set.

## Local-feature shortcut control

Held bank has 29,184 state-action pairs, of which 4,639 are productive,
1,836 shortest-path and 2,803 productive nonoptimal. Analytic local
productivity gate scores 29,184/29,184. For Q restricted to productive
actions, a classifier observing only the four input local rule features
(antecedent count, satisfied count, already-known conclusion, goal match)
has an empirical maximum balanced accuracy of 58.7951%. This is an
in-sample ceiling over deterministic functions of precisely those features,
computed by choosing the class with larger normalized contribution in each
feature group. It is not a general ceiling for all local-information
algorithms. Two feature groups are ambiguous, containing 4,356 labels.

True Q auxiliary head balanced accuracy on identical held states at visits
1/2/3/4/6:
- fixed2: .6219/.6696/.6266/.5911/.5482
- variable123: .6531/.6535/.6439/.6327/.6078
Shuffled Q at fixed2 V2 .5203; variable V3 .4866.
Absolute successor-distance MAE in steps: fixed2 V2 1.2566, V6 30.4473;
variable V2 1.3521, V6 9.9825. Readout is unconstrained so high-depth
predictions may exceed valid distance range. The Q readout exceeds the
specific local-feature ceiling, which is evidence for information beyond
those features, not identification of a causal reasoning circuit.

At variable Q V3, intact/analytic productive-mask/zero messages on second
visit/rotated messages are 95/99/80/59 solved. Rotation and zeroing may be
out-of-distribution. The auxiliary head is not used to select actions.

## Counterfactual diagnostic

From 48 sampled held states (seed 91), replace a single goal-ancestor rule
with an inert self-loop while preserving its index, keep only edited graphs
where the goal remains reachable. Compare Q for every productive candidate
other than the edited rule; the candidate's premises, conclusion, state,
local features and immediate transition are identical.

627 reachable edits, 2,311 candidate comparisons, 126 Q flips (5.45%),
25 affected roots. First eight flips receive two additional BFS checks each
for edited current/successor distance; all pass. Example root 17107, state
54548, delete rule 1, candidate 10: original d=4, next d=3; edited d=4,
next d=4. This is a property of the oracle labels, not evidence that the
trained neural model responds correctly to edits. The edit may concern a
rule upstream, downstream or on a competing branch; no fixed causal-distance
criterion was imposed. Future model evaluation must freeze matched edit
pairs and test joint correctness, predicted Q-flip sensitivity and
policy changes, with matched non-flipping edits, held-out families, and
analytic shortest-path baselines. Training on deletion-induced action value
changes may provide a richer signal than re-supervising the policy target.

## Reproduction custody

Copy the archived GODEL-RLT-02 runner to base.py:
research/goedel_rlt_02/depth.py.txt
Copy the new archived runners to distance.py and counterfactual.py:
research/goedel_rlt_03/distance.py.txt
research/goedel_rlt_03/counterfactual.py.txt

With CPU torch installed:
    python distance.py > receipt.json
    python counterfactual.py > counterfactual_receipt.json

The runners are exact snapshots of executed bytes, archived with text
extensions to avoid production lint discovery. Git blob SHA checked against
local files for both new scripts. Full raw receipts are in the chat archive,
not committed to the branch. A second full replay has not been performed.

SHA-256:
- base.py: 96e5d0d096ea52a3126f51652cbf75995aa2447f084332a4e7f69d3a73e7766e
- distance.py: 8c15b3c71298127bdff3ff4336a4988bc3db8fd3add833594b29d612ceb6a20a
- receipt.json: 986a40f48f0e8cd878e8f9ace0e2a91710aa0b08924e5cacf7c60d680ded7230
- counterfactual.py: 7e97f9fb1e42b7a47aba5dc33f9d045271f38d66a3527c233faa53b59a956157
- counterfactual_receipt.json: 67289434242cf70c3ef097a1bee2283796e16675ef4384dcf4e2e9b4b7038e79
- GODEL-RLT-03-cpu-pilot.zip: 86c17e4de5d79a771fee84fddc96b7acefe9db6f0ad5e6c41124b4c22b48402b

Prior PR head a92f0a10e0688d6d5057712a0916be40a37ce5ba passed hosted CI
(run 47428150463). The current report revision needs its own CI verdict.
Goedel-V3 corpus source custody remains unresolved.
