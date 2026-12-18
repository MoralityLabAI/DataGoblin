# SURGEON-58: exact budgeted refinement teacher

CPU-only abstract weighted recovery experiment. This is an offline scheduling teacher
for a simplified cold-transaction cost model, not an exact optimizer for the
history-dependent warm-cache scheduler in SURGEON-44/47.

## Model and exact threshold theorem

For root query i and refinement depth d, let c_i(d) be the cumulative charged
cost of all prefix transactions through d, and let [l_i(d),u_i(d)] be the
certified alternative interval at that depth. Depth zero is free and unseen
alternatives retain the original root upper bound. The lower bound includes
halt. All menu entries are generated through exact integer weighted support
recurrences. Costs strictly increase; lower bounds increase weakly and upper
bounds decrease weakly.

The allocation problem is to choose one depth per alternative, under additive
cost budget B, minimizing the root certificate width

    max_i u_i(d_i) - max_i l_i(d_i),

with ties resolved by maximizing the root lower value, minimizing committed
cost and finally lexicographic depth vector.

For each possible root upper threshold U from the finite union of menu upper
values, let b_i(U) be the first depth with u_i(d)<=U. If any such depth is
absent, the threshold is infeasible. The base vector b has minimum possible
cost among allocations satisfying this threshold.

It suffices to evaluate that base vector and allocations obtained by increasing
only one of its depths. To prove this, take any feasible allocation d, choose
U=max_i u_i(d_i) and a witness j attaining max_i l_i(d_i). Set all coordinates
except j to b_i(U), and retain d_j. Since b_i(U)<=d_i, the new allocation
costs no more, has upper bound at most U, and has lower bound at least that
of d. If all first three objective components tie, its depth vector is
lexicographically no larger. Thus the enumeration contains a solution at
least as good as any feasible allocation, including an optimum. The theorem
uses separable prefix costs and monotone intervals. It does not extend directly
to shared, history-dependent memoization costs.

If N is the number of alternatives and H the maximum number of levels per
alternative, the simple implementation examines at most N*H thresholds and
N*H upgrades per threshold. Including full evaluation of the N-coordinate
candidate vector gives an O(N^3 H^2) arithmetic/comparison-operation bound,
rather than enumerating H^N depth vectors. This excludes menu construction
and integer bit complexity. The proof is an informal mathematical argument,
not a Lean-checked theorem.

## Transaction cost model

Each next-depth transaction begins with fresh search, verification and
positive-witness replay engines, each with eight retained memo entries.
Count one operation per solve (including hits), alternative evaluation,
replay visit, plus a fixed full-root candidate scan and aggregation charge.
Two setup units are reserved. The transaction recomputes its claimed interval
in an independent engine and, for positive lower values, replays the selected
lower policy against the original positive-mass support. All three engines
share recurrence code; the verifier is a separate execution, not an independent
implementation of all primitives. The full-prefix cost includes even earlier
depths of the same query. Search and checker cache contents are not retained
across transactions. This is an operation proxy, not a FLOP/time/byte bound.

The teacher observes the entire precomputed menu, including future receipts
and costs. This information is privileged offline supervision. Its cost is
excluded from the compared transaction budgets. The heuristic baselines see
only their present intervals and choose an alternative by optimistic bound
or breadth order. The precomputed menu simulates the selected cold transaction;
an unaffordable transaction leaves the last admitted certificate unchanged.
Reported committed costs exclude unfinished attempts, rather than measuring
their actual partial runtime.

## Executed public campaign

Four public predicate/support families (pairs, triple, overlap, deterministic
XOR proxy), widths 6/7, seeds 60/61, horizons 3/4: 32 roots. Four total budgets
128/256/512/1024; exact threshold teacher, optimistic and round-robin baselines.
384 root-budget-mode rows. Compare all 128 teacher choices against independent
exhaustive depth-vector enumeration; every result including cost and tie breaks
matches. Every final interval contains the full-depth scalar optimum. No
zero-width certificates at the four finite budgets in this cohort.

Means across 32 roots per budget:

| Total budget | Optimistic gap | Round-robin gap | Teacher gap | Optimistic regret | Teacher regret |
|---:|---:|---:|---:|---:|---:|
| 128 | .32638313 | .32638313 | .27383541 | .27990395 | .20860623 |
| 256 | .23464377 | .23761307 | .10772977 | .19113389 | .06125059 |
| 512 | .18282329 | .18579259 | .10387505 | .13931341 | .05724018 |
| 1024 | .08535996 | .08535996 | .06595077 | .06125059 | .03272529 |

At budget 256 the teacher improves mean gap by about 54.1% and mean actual
regret by about 68.0% relative to the matched optimistic cold-cost heuristic.
It strictly improves gap on 24/32 roots and ties on eight. At the other budgets,
strict improvements occur on 12/32, 20/32 and 14/32 roots, respectively.
At 512 the teacher's mean committed cost including setup is 243.625, versus
456.125 for optimistic. Extra budget can remain unusable if no feasible
prefix further improves the objective. At every tested budget the horizon-three
and horizon-four mean gaps coincide; this cohort does not establish a deeper
horizon advantage.

Menu construction took 1.708 seconds summed across the 32 roots. Threshold
optimization took 22.43 ms summed across 128 teacher calls, excluding menu
construction, brute force audits and fixtures. These are single local-run
measurements, not an online deployment speedup. The headroom is relative to
the cold-cost baseline and cannot be transferred numerically to warm-cache
SURGEON-53 results.

## Verification receipt

Local Python 3.13.5. Campaign exit 0, 3.76 s process elapsed, 97,300 KiB peak
RSS, no GPU. Five focused pytest tests passed in 0.20 s. Tests include 320
random monotone-menu/budget comparisons against exhaustive enumeration,
invalid menu rejection, complete-prefix exact convergence, heuristic dominance,
and 96 full-budget comparisons against an independently enumerated weighted-world
recurrence across 24 small priors. Source Git blob
e2bac24c250fdf5edfad2d54f6ecc3657222d0a7 and test blob
8342d15941d7bdd72bf243892999de7efeadd7e8 match locally executed files.
The complete repository checkout is unavailable locally (GitHub DNS).
Previous CI run 46372470651 recorded 790 passing tests and 14 skips, with
two Ruff RUF059 findings in surgeon_recurrent.py. Both were corrected before
this campaign. New full repository CI remains a separate gate.

Run:

```sh
python -m datagoblin.environments.surgeon_teacher
python -m pytest tests/unit/test_surgeon_teacher.py
```

Next: distill allocations and sequences from the exact teacher with only causal
observable features, compare prefix depth increments with direct depth jumps,
and quantify the gap between separable cold costs and history-dependent warm
cache costs. The teacher is not a trained controller. Real Baby Goblin/BPD,
Lean compilation, and an independently stewarded sealed evaluation remain
outstanding.
