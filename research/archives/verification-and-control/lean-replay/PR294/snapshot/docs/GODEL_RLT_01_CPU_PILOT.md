# GODEL-RLT-01 CPU pilot: transition supervision and symbol equivariance

Date: 2026-12-05 Asia/Taipei. Exploratory finite-world results.
Source custody: the candidate V3 project URL, dataset URL and Hub metadata
endpoint remain inaccessible through the source lookup. Search confirms older
Goedel releases, not V3. Earlier quoted V3 numbers, model architecture and
licensing claims cannot be substantiated here and must not be used as intake
facts. No V3 data, Lean kernel replay, pretrained-model fit or paid API calls.

## Frozen runs

CPU PyTorch 2.10.0+cpu, one thread, deterministic algorithms. Three seeds
131,149,173. 100 AdamW updates per fit, batch 24, lr .002, depth 2.
64 train worlds from chain/fork topologies (768 sampled state examples with
repetition), 32 dev worlds of the same families. 32 held-out worlds per
pilot from diamond/double-join topologies; pilot 2 uses fresh random worlds
but these family definitions had already been examined. Four productive
rule applications suffice; six actions allowed. All 128 worlds per pilot
checked by exact distance recursion. Twelve facts, sixteen Horn rules per
world; twelve distractor rules cannot derive core proof facts.
Greedy policy evaluation applies the exact Horn transition function, including
rejected/no-op actions. No teacher commands run. The same exact transition
function generates labels and evaluates actions; this is a deterministic
reference environment, not an independent implementation or a Lean checker.

Arms: policy-only, true transition auxiliary loss weighted .5, and within-batch
shuffled labels with identical auxiliary weight. Within seed, initialization,
example batches, update count and depth matched. The auxiliary head is present
in all arms. There is no external state predictor at policy inference.

Pilot 1: 10,574-parameter tied transformer block with one-hot fact identity,
multiclass delta head (added fact or no-op), unweighted cross entropy.
Nine fits. Every arm solved 0/96 held-out and 0/96 dev trials at depth 2.
Mean raw held-out delta accuracy at depth 2: policy .0968, true .8135,
shuffled .8149. Raw accuracy is dominated by no-op labels. This failed pilot
is preserved, including all other depths.

Pilot 2: 8,514-parameter tied relational message passing block. The public
input is encoded using antecedent counts, number satisfied, whether the
conclusion is already known or equals the goal, and rule-dependency adjacency.
The auxiliary task predicts the productive/no-op bit with class-balanced BCE.
Given a productive verdict, the successor follows from the explicit rule
conclusion; this is a much simpler objective than predicting arbitrary Lean
states. Nine additional fits. The architectural and loss changes were chosen
after pilot 1; pilot 2 is exploratory rather than a preregistered confirmation.

## Aggregate results, pilot 2

Each cell is a sum over three seeds x 32 fixed held-out worlds, not 96
independent problem lineages. "Optimal" is completion in four actions;
"budget" is completion within six.

| Visits | Arm | Optimal/96 | Budget/96 | Productive actions/attempts | Mean per-seed balanced productive-bit accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | Policy | 36 | 84 | 438/468 | .4494 |
| 1 | True | 31 | 89 | 466/471 | .9646 |
| 1 | Shuffled | 38 | 82 | 426/466 | .4366 |
| 2 | Policy | 79 | 81 | 357/416 | .4333 |
| 2 | True | 91 | 94 | 383/391 | .9902 |
| 2 | Shuffled | 77 | 79 | 353/420 | .8014 |
| 4 | Policy | 2 | 5 | 114/569 | .4450 |
| 4 | True | 12 | 19 | 200/546 | .6059 |
| 4 | Shuffled | 6 | 7 | 106/563 | .5447 |

Per-seed held-out completion (depth 2):
131: policy 26, true 31, shuffled 26.
149: policy 28, true 31, shuffled 27.
173: policy 27, true 32, shuffled 26.
Dev completion: policy 95/96, true 96/96, shuffled 94/96.

The true arm improves by 13/96 over policy and 15/96 over shuffled.
Depth extrapolation fails across arms, despite the positive result at the
trained depth. The per-arm auxiliary accuracy uses each policy's visited
states, so it is not a matched-state classifier comparison; the policy head
has no trained auxiliary labels in the policy-only arm. The exact shortest
path algorithm solves every generated world and is the reference ceiling.
No claim of general mathematical reasoning, general recurrence benefit,
or ability to outperform an algorithmic Horn solver.

## Reproduction bundle

The original local execution sources and full per-seed/per-root JSON receipts
are retained in the chat artifact GODEL-RLT-01-cpu-pilot.zip. The artifact
is not stored in the repository by this report commit.
Archive SHA-256: 544e7fafdf910a1387dff9ae2ad7fd9a90c3b06182d0b15d05d67a31fe1502cf

| File | SHA-256 |
|---|---|
| experiment.py | 276ccca2404d4cac3095f12c4c6333bda3f55b34855fcff9e74c667dddd027d4 |
| relational.py | 3a0958f3d0225fa528c0ebf77ad8c974c227654c426aa13915eff8201c3dc5f3 |
| receipt.json | 4888734f9147097f632f3314d45006c95dbe5938cd0acb2645cd825876c0a8a9 |
| relational_receipt.json | f82f519fce291be69d03114090cd66a93d477ee13388e4e9afa9ac3ffb433394 |

Extract and run:
    python experiment.py > receipt_replay.json
    python relational.py > relational_replay.json

Next experiment: freeze fresh topology families with longer proofs, add
a rule-based shortest-path ceiling, classify on a common state bank, train
variable recurrent depth with matched active compute, and measure depth
extrapolation separately. Only then proceed to independently replayed Lean
state-transition data. The intake contract remains fail-closed.

Hosted CI for the original intake commit 158333e: 815 passed, 20 skipped;
one Ruff RUF005 finding in the fixture, corrected in b865965d. The follow-up
CI verdict is separate from the local proxy receipts.
