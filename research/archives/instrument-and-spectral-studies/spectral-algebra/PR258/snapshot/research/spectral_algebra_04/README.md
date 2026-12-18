# SPECTRAL-ALGEBRA-04: admissible acquisition and min-sum elimination

Offline CPU research prototype. From the repository root:

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_04 -v
OPENBLAS_NUM_THREADS=1 python -m research.spectral_algebra_04.bounds --out /tmp/sa04-bounds.json
OPENBLAS_NUM_THREADS=1 python -m research.spectral_algebra_04.eliminate --out /tmp/sa04-eliminate.json
```

## Contract

Inherits the exact local arithmetic index, gauge quotient and additive weighted AND/XOR model from SA-01 through SA-03. Each arithmetic vertex supplies a factor over its operand and output basis labels. External inputs and sink conversions are fixed to canonical coordinates. Synthetic mixed-modulus kernels are permitted. This model omits cross-gate shared subexpressions, layout, and measured proof-backend costs. Every completed circuit is replayed over all external assignments using the inherited verifier.

For a suffix with fixed live-frontier state, partition its cost factors into disjoint clusters. Minimize each cluster independently over its future basis variables. Their sum is a lower bound: ignoring inter-cluster equality constraints enlarges the feasible assignment set. Merging clusters imposes more equality constraints, so a nested partition produces nondecreasing bounds. Levels use at most one, two, or four factors per cluster and at most nine variables in a merged cluster. Tables are built lazily. The search retains the cheapest prefix per live state; it discards a state only when prefix cost plus a certified bound is at least the feasible incumbent. Ties may be discarded. The greedy incumbent is independently replayed before returning the final optimum. No oracle values are supplied to the search.

## Public qualification

24 graphs, six roots each at rolling frontier widths 3, 5, 7, 9; three weights; 16 rolling steps. 30,774 sampled suffix states satisfy L1 <= L2 <= L4 <= exact suffix value. L2 strictly improves L1 at 5,459 states; L4 strictly improves L2 at 4,851 states. All 120 returned schedules match the exact quotient DP and pass arithmetic replay.

| Policy | Search transitions | CPU seconds (second local run) |
|---|---:|---:|
| Full quotient DP | 7,173,000 | 0.655 |
| Single factor | 168,300 | 0.463 |
| Two factors | 130,557 | 1.031 |
| Four factors | 113,178 | 1.065 |
| Cascade | 113,178 | 1.722 |
| Selective | 148,389 | 0.455 |

The selective rule acquires level 2 after at least 512 states survive level 1 and level 4 after at least 4,096 survive level 2. These manually chosen thresholds were not trained or independently tuned; level 4 never triggered. Counts exclude greedy initialization transitions, but CPU time includes bound construction, ordering, initialization and verification for search. DP timing excludes verification. The Python implementations differ in vectorization. Stronger bounds reduce expansions but the measured CPU cost does not establish a robust advantage. The first local run without the selective arm gave similar counts; CPU times vary between runs.

## Structural exact elimination

The entire basis assignment can be optimized as a finite min-sum factor graph. Combining all factors that contain a variable and minimizing over it preserves the global optimum; backtracking stored argmins yields an optimal assignment. This follows because remaining factors are independent of the eliminated variable. Induced factor scope rather than circuit execution frontier is the relevant exponential cost driver. Symbolic planning selects the best predicted peak scope and table-work estimate among minimum-fill and minimum-degree orders with forward/reverse tie breaks. Every numeric table is capped at 12 variables (3^12 int64 entries, about 4.1 MiB for a single table; this is not a process RSS cap). The initial single-order planner exceeded the scope cap on one width-24 root; the four-order planner resolves it.

48/48 solutions (six roots for each width 3,5,7,9,12,16,24,32) passed replay. All 24 overlapping graphs through width nine match the independent frontier DP optimum. Wider graphs rely on the exact elimination recurrence and arithmetic replay; full DP is not executed there. Up to 79 arithmetic vertices. Width 32: six graphs, maximum scope ten, 1,171,284 factor-add entries and 0.282 CPU seconds including planning and replay. The corresponding full DP transition count, 600,378,541,187,996,394, is calculated only. Table-add entries and DP transitions are different work units; their ratio is not a speedup. Sparse public instances do not establish performance on dense high-treewidth graphs.

## Handoff

Seven new dedicated tests passed. Receipts stay outside Git under AGENTS.md. Local Ruff, full repository CI, blinded evaluation, Lean replay, GDK recipe and measured ZK backend remain pending. No model rollouts or learned policy training were performed here. `RUN_PROMPT.md` specifies a next-stage CPU gym that varies induced graph width, uses exact structural search as an oracle where feasible, and keeps learned acquisition outside the trusted pruning logic.
