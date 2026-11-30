# DG-SURGEON-63: direct depth jumps in the exact budgeted teacher

CPU-only public synthetic weighted recovery campaign. Extends SURGEON-58's
separable cold-transaction menu. No real kernel actions or external model inference.

## Allocation theorem

Let c_i(d) be the cost of evaluating, independently reconstructing and replaying
a single depth-d recipe for root alternative i. In SURGEON-58 the prefix cost is
the sum of c_i(k) for k=1..d. The direct model instead permits a single transaction
at any chosen depth. All positive-depth transaction costs are positive; depth zero
is the free baseline. Lower and upper bounds remain monotone with depth. Costs
need not be monotone, because the optimizer enumerates all eligible levels.

The allocation objective is lexicographic: minimize max_i u_i(d_i) minus
max_i l_i(d_i), maximize the lower bound, minimize committed cost, then
minimize the depth vector lexicographically. Subject to sum_i c_i(d_i) <= B.

For each possible root upper threshold U in the finite union of menu upper
values, choose a minimum-cost level b_i satisfying u_i(b_i)<=U in every row,
breaking cost ties by smallest depth. If no such level exists or the sum
of these minimum costs exceeds B, discard the threshold. Enumerate upgrades
or replacements of at most one row from this base vector, including the
base itself.

Proof: take any feasible vector d, set U=max_i u_i(d_i), and retain a
witness row j attaining max_i l_i(d_i). Replace all other rows with their
minimum-cost threshold-satisfying choices. Cost cannot increase, the
upper bound cannot increase, and the lower bound cannot decrease. If the
first three objective components tie, every replaced row has equal cost
and no larger depth, so the tie-breaking vector cannot worsen. Thus the
candidate enumeration contains a vector at least as good as every feasible
vector. The straightforward algorithm has O(N^3 H^2) arithmetic/comparison
complexity with N rows and at most H levels per row; menu generation and
integer bit complexity are excluded. This is an informal theorem with
exhaustive executable audits, not a Lean-checked theorem.

Any sequential schedule reaching a final vector has paid at least the
single final transaction cost in each row. With independent cold
transactions, a direct schedule achieves that vector at no greater
cost. Thus the direct teacher dominates the prefix teacher's
lexicographic objective, and provides an offline bound on causal
jump policies under this cost model. Warm-cache costs depend on history
and are outside this guarantee.

## Experimental protocol

Same 32 public problem/horizon roots as SURGEON-58: four families (pairs,
triple, overlap, deterministic XOR proxy), widths 6/7, seeds 60/61,
horizons 3/4. Each transaction uses separate search, checker and replay
engines with eight memo entries each. Costs include solves, cache hits,
alternative evaluations, replay visits, a root scan and aggregation.
Reserve two setup units. Precompute each transaction using SURGEON-58
and obtain direct costs by subtracting successive prefix costs.

Compare exact prefix teacher, exact direct teacher, and causal optimistic
policies with stride one, two, or full horizon. The causal policy reads
current admitted intervals, selects the optimistic alternative with the
previous tie breaks, then selects a depth using its fixed stride. The
evaluator reveals the previously unseen transaction cost and interval
only after that choice. If it exceeds the remaining budget, simulate
ledger exhaustion and retain the previous certificate. Actual incomplete
transactions are not executed in this menu simulation; the reported spent
cost charges the remaining allowance. The final selected intervals are
recomputed from the original problem with fresh engines. A positive lower
witness is replayed within each recomputed transaction. The checker and
planner share trusted recurrence primitives.

The teacher has privileged full-menu information. Neither menu construction
nor exact allocation nor external auditing is charged to the online budget.
The causal policy does not use future cost/value information to select
actions. These are operation-count simulations, not hard wall-clock or
byte-level resource limits.

## Results

640 root/budget/mode rows, including 128 direct-teacher comparisons with
independent exhaustive enumeration of all depth vectors. All final intervals
contain the full-depth scalar optimum; all replay audits pass.

Means across 32 roots:

| Budget | Arm | Certified gap | Actual regret | Committed operations incl setup |
|---:|---|---:|---:|---:|
| 128 | Prefix teacher | .27383541 | .20860623 | 108.875 |
| 128 | Direct teacher | .23900693 | .17134720 | 106.5625 |
| 128 | Optimistic stride 1 | .32638313 | .27990395 | 91.25 |
| 128 | Optimistic stride 2 | .35861090 | .26510102 | 64.375 |
| 128 | Full jump | .42029989 | .32679001 | 2 |
| 256 | Prefix teacher | .10772977 | .06125059 | 214.75 |
| 256 | Direct teacher | .10620199 | .06125059 | 206.875 |
| 256 | Optimistic stride 1 | .23464377 | .19113389 | 198 |
| 256 | Optimistic stride 2 | .29714377 | .20363389 | 185.5 |
| 256 | Full jump | .42029989 | .32679001 | 2 |
| 512 | Prefix teacher | .10387505 | .05724018 | 243.625 |
| 512 | Direct teacher | .09931156 | .05580168 | 239.25 |
| 512 | Optimistic stride 1 | .18282329 | .13931341 | 456.125 |
| 512 | Optimistic stride 2 | .19655913 | .10304925 | 422.125 |
| 512 | Full jump | .42029989 | .32679001 | 2 |
| 1024 | Prefix teacher | .06595077 | .03272529 | 780.75 |
| 1024 | Direct teacher | .05926527 | .02826833 | 769.375 |
| 1024 | Optimistic stride 1 | .08535996 | .06125059 | 785.25 |
| 1024 | Optimistic stride 2 | .08335475 | .05924538 | 707.59375 |
| 1024 | Full jump | .35363028 | .26012040 | 201 |

Direct teacher strictly improves the prefix teacher's gap on 6/32, 4/32,
4/32 and 8/32 roots in ascending budget order. At 1024 it certifies four
exact optima, while prefix teacher certifies zero. At 256 it reduces
mean gap 54.7% relative to stride-one optimistic scheduling. Most of that
gain already exists in the prefix teacher, so direct jumps are an
incremental improvement in oracle headroom.

Fixed stride two improves mean gap slightly at 1024 and mean regret at
512, but loses at the smaller budgets on gap. Full-horizon jumping admits
no refinement at budgets 128/256/512. Its committed cost is two setup
units; simulated spent cost equals the entire budget. All stride-one
runs use the full simulated ledger; stride-two mean spent at 1024 is
1023.34375. These findings motivate depth choices informed by predicted
transaction cost and retained budget, rather than a fixed large jump.

Menu construction took 1.248 s summed across 32 roots. Exact threshold
allocation took 26.16 ms summed across 128 calls, excluding menu creation,
brute-force audits and external replay. These are single local-run times.
No online speedup is established.

## Verification receipt

Local Python 3.13.5, one BLAS thread. Campaign exit zero, 4.63 s process
elapsed, 98060 KiB peak RSS. Four focused pytest tests passed in .31 s,
including 400 randomized arbitrary-cost menu/budget comparisons with
exhaustive enumeration, nonmonotone-cost and tie-break cases, full-budget
exact convergence, replay of selected depth jumps, and budget exhaustion
preserving the prior receipt.

Source blob a200e20fdc0eefd7401c0d39727afaa75741441e and test blob
2c88175fd59f45ffe28a7eb97f6f696ef968747c match the locally executed files.
Dependency surgeon_teacher.py blob e2bac24c250fdf5edfad2d54f6ecc3657222d0a7
also matches. SURGEON-58 was rerun locally: five tests passed, all 384
campaign rows reproduced. Its repository CI run 46379392301 succeeded.
Ruff and Lean unavailable locally; new repository CI remains separate.

Run:

```sh
python -m datagoblin.environments.surgeon_jump
python -m pytest tests/unit/test_surgeon_jump.py
```

Next: distill a joint alternative/depth policy from exact allocations
with causal cost estimates, charge actual incremental transactions,
and test on fresh structurally diverse roots. Calibrate risk of an
unaffordable jump before introducing real recurrent inference. Warm-cache
exact scheduling, independent sealed evaluation, Lean compilation and
Baby Goblin checkpoint qualification remain outstanding.
