# HORN-GATE-01: exact bag indistinguishability and local reasoning radius

Research pilot following DG-LEAN-01 (PR #133). This is independently generated
Horn proof ranking; the research-only Fable archive and all historical held-out
answers are excluded.

## Falsifiable construction

Each pair has two identical-length candidate chains. Exactly one chain starts
at a fact, and the other starts at an atom with no deriving rule. Swap the two
first-premise occurrences to make the mirror. Atom names, declaration order,
rule names, goal, ordered candidate menu, literal token multiplicities and
hashed lexical bag are invariant inside each pair. The sole successful
candidate reverses. Thus any deterministic bag-only ranker is exactly 50%
accurate on complete balanced pairs; randomized bag-only decisions have 50%
expected accuracy.

For incoming, permutation-invariant local message passing with fact-only
initial states, exact recursively interned structural tuples show that the
candidate representations coincide across mirrors for K < d. At K = d,
the distinguishing information enters the candidate's receptive field.
This is an information-access theorem for that restricted architecture, not
a lower bound for arbitrary global attention or a guarantee of learning.

Two families: unary chains and chains with additional true guard premises.
Depth d is 2–6 in training and development, 7–12 in depth-OOD. Randomized
names and ordering do not make these new structural families.

## Fixed pilot

- 1,024 train pairs; 1,000 dev pairs; 1,000 OOD pairs (6,048 states).
- Every state has an exact forward-closure witness, shortest proof-tree
  computation, countermodel, bag/causal-cone check and a native Lean 4.19.0
  proof/refutation check in qualification CI.
- Three seeds 137, 163, 211; seven arms: DG legacy bag, flat, reread, local
  one-step, local terminal, local true trace, local pair-swapped trace.
- Width 32; 240 AdamW updates; eight complete pairs per update; six visits
  for recurrent training; fixed shared batch order within seed.
- The local arms have identical parameters and initialization within seed.
  The shuffled arm uses the opposite member's intermediate labels, preserving
  their counts and depths. Only terminal labels and eligible trace targets
  enter the supervised objective.
- Report accuracy, complete-pair success, exact radius compliance, per-depth
  and family curves, synthetic DFS attempts and closure under optimal and
  relaxed budgets, parameters, actual example-visits, wall time and RSS.
  Symbolic forward chaining is the exact control.

## Reproduce

From the repository root with PYTHONPATH=src and CPU PyTorch installed:

```bash
python -m pytest -q tests/test_horn_gate_01.py
python -m datagoblin.training_gym.horn_gate_01_qualify --out runs/horn-gate-01/qualification --lean /path/to/lean
python -m datagoblin.training_gym.horn_gate_01_model --out runs/horn-gate-01/seed-137 --seed 137
```

Hosted workflow runs native certificates and three training jobs, then checks
artifact hashes and joins predictions against qualification gold. Reports and
checkpoints remain Actions artifacts rather than being automatically admitted
into the training corpus. Native verification must succeed before aggregation.

## Interpretation and next gate

We test whether trained depth-local recurrence can learn a causal signal beyond
a provably blind bag baseline, and whether true intermediate supervision helps
more than an identical local network trained with scrambled traces. A first
positive result is a qualification of these synthetic tasks. Parsed graphs
give the local model an architectural inductive bias; legacy lexical models
are not matched for information interface, parameter count or FLOPs. The
symbolic solver is exact. Search replay counts simulated rule applications,
not independent live Lean tactic calls. Kernel proof/refutation verification
is separate.

Keep HORN-GATE Stage 2 promotion blocked until a broader topology suite, a
compute-matched nonrecurrent graph control, multi-candidate/unsolvable menus,
and genuine beyond-Horn Lean kernel search establish incremental utility.
