# DG-SURGEON-39/41: replayable depth recipes and learned work scheduling

Public CPU-only finite weighted recovery pilot. All recovery predicates are symbolic.
This is a separate explicit-world experimental planner, not a drop-in replacement for
the factor-domain incremental planner or an actual kernel recovery system.

## Replayable proofs under eviction

Use integer utility b times recovered mass minus a times mass-weighted query cost,
where the rational penalty is a/b. A nonterminal state has base lower value zero
(halt) and base upper value max(0, b times union-recoverable mass minus a times
support mass). Certified terminal recovery and exhausted states have exact values.
All support checks use positive-mass worlds.

For a remaining horizon h and a backup depth d <= h, define a deterministic
interval recurrence. At d=0 use the base bounds. Otherwise enumerate all legal
binary coordinate queries, add child bounds at (h-1,d-1), subtract the query cost,
and maximize each bound with the halt alternative. Cap the upper bound with the
base upper bound. By induction the interval contains the exact scalar optimum;
its lower bound has a feasible witness. Increasing d cannot decrease the lower
bound or increase the upper bound: apply monotonicity of the sum and maximum
operators to the previous-depth child intervals. At d=h the interval is exact.

Store at most one recipe per root query: (query, backup depth, lower, upper).
A recipe evaluates that query followed by depth-limited continuations, with halt
as an alternative. The root retains its original base upper bound until every
query has a recipe; unexamined alternatives are never treated as impossible.
The checker reconstructs every recipe at its stated depth with a fresh bounded
cache, rejecting changed scores, duplicate/invalid queries and invalid depths.
The lower policy is regenerated and replayed separately on original support.
The checker uses the same trusted arithmetic and recurrence implementation;
a separate enumerated-world oracle in tests audits the optimum.

The recursive engine caches only completed deterministic results in a bounded LRU
table. An eviction loses a computation, not an independently unverifiable upper
bound: the recipe can be replayed without the cached result, even at cache capacity
zero. Proof size is at most the number of root coordinates. This saves retained
DAG records by charging recomputation to search and verification. The recipe is
a recomputation instruction, not a succinct proof with cheap verification.

Charge one work unit per uncached state evaluation and one per alternative
evaluation (including top-level evaluations). If the budget is exhausted mid-recipe,
discard the unfinished receipt; the prior root certificate remains valid. Report
the work including interrupted attempts. The cap measures completed memo entries,
and excludes the root recipe table, temporary objects, recursion stack, input
weights and feature calculations. It is not a byte/RSS or CPU-time cap.

## Learned scheduling experiment

Fit an eight-coefficient ridge regressor (penalty 0.01) on 200 labeled
query/depth transitions from eight width-five training models. Labels measure
normalized local interval shrinkage per cold work unit at the next depth.
Features describe horizon, depth, current interval, branch mass balance and
base child bounds. This predicts local benefit, not necessarily global gap
reduction or end-to-end latency. Training uses pair-conjunction predicates;
evaluation uses a changed triple/pair structure, distinct seeds, widths 6/7
and proxy strengths 2/8. These are public development variants, not a sealed
independent family benchmark.

The scheduler selects a recipe refinement only; all arithmetic and the decision
to admit a completed recipe stay with the exact engine. Compare round-robin depth,
largest optimistic upper bound (gap) and learned priority. For each of 12 models
at horizon 3, compare cache sizes 8/32 and work budgets 128/512. All 144 root
audits pass with exactly matched charged planning work within each configuration.

| Cache | Work budget | Scheduler | Mean certified gap | Mean actual regret | Planning ms | Check + replay ms |
|---:|---:|---|---:|---:|---:|---:|
| 8 | 128 | Round | .251489 | .187648 | 5.03 | 2.98 |
| 8 | 128 | Gap | .251489 | .187648 | 4.78 | 2.90 |
| 8 | 128 | Learned | .138959 | .075118 | 13.00 | 3.51 |
| 8 | 512 | Round | .041823 | 0 | 13.64 | 9.59 |
| 8 | 512 | Gap | .040773 | 0 | 14.01 | 10.50 |
| 8 | 512 | Learned | .041823 | 0 | 25.81 | 9.51 |
| 32 | 128 | Round | .251489 | .187648 | 5.21 | 2.68 |
| 32 | 128 | Gap | .251489 | .187648 | 4.72 | 2.80 |
| 32 | 128 | Learned | .138959 | .075118 | 12.75 | 3.53 |
| 32 | 512 | Round | .041823 | 0 | 14.34 | 9.00 |
| 32 | 512 | Gap | .040773 | 0 | 14.29 | 9.42 |
| 32 | 512 | Learned | .041823 | 0 | 26.17 | 8.71 |

Time sums across twelve models per row, second local run. Fit and exact oracle
audits are excluded. Each 128-budget row consumes 1536 work units; each
512-budget row consumes 6144. Exact full-depth oracle with a 4096-entry cache
consumes 8129 work units across the twelve models. At cap 8 / budget 128 the
learned scheduler reduces mean certified gap by 44.7% and mean regret by 60.0%
relative to gap, but search takes longer. At budget 512 all arms attain zero
observed regret, although their certificates remain nonzero-width. The gap
heuristic yields slightly tighter mean certificates at that budget. There is
no claimed end-to-end learned speedup.

Across all 144 runs, 26649 cache evictions occurred; no retained-state capacity
violations, maximum seven root recipes. All attempts reach their planning budget
with one interrupted recipe each. The checker recomputation adds significant
work: at cap 8 / budget 512 it consumes 3918 units for the gap heuristic before
lower-policy replay, versus 6144 charged planning units. This work is not included
in the matched planning budget; timing includes it separately.

## Verification receipt

Executed locally with Python, NumPy 2.3.5 and OPENBLAS_NUM_THREADS=1. Full campaign
second run 0.91 s process elapsed, peak RSS 97160 KiB. Four focused pytest tests
passed (0.55 s): 900 independent explicit-world interval and replay audits
(20 random priors, five horizons, three capacities, three budgets), including
zero-weight worlds and zero-entry caches, corrupt recipe rejection, exact
convergence under eviction and full campaign replay. Module Git blob
6f30d31acd087140bb229651f8810f2e41e2bdbd and test blob
db7536e92da9f1df5be4f99fbaeb3ebf372a1fce match the locally executed files.
The complete repository checkout is unavailable locally (GitHub DNS failure);
Ruff and Lean executables are unavailable. Prior SURGEON-38 CI run 46354195651
succeeded. New repository-wide CI is separate.

Run:

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_recipes
python -m pytest tests/unit/test_surgeon_recipes.py
```

Next: factor-domain recipes, tighter cheap upper bounds, matched total-work
(including certificate admission and policy replay) scheduling, and real
recurrent controllers under operator resource caps. No real Baby Goblin,
BPD intervention or mechanically checked Lean proof was exercised.
