# DG-SURGEON-03/06: finite-horizon recovery quotient and learned-leaf recurrence

Public finite development experiment. No real kernel actions or external model checkpoints.

## Exact quotient

Let S be a nonempty finite observation support, h the remaining query budget, and C(S) the
independently certified recovery set. Every latent world in S has equal prior mass. A legal query
partitions S into two nonempty supports S0 and S1 with branch weights |Si|/|S|.

Define the canonical signature recursively:

* If C(S) is nonempty, use the terminal recovery class.
* Otherwise if h=0 or there is no legal query, use the terminal halt class.
* Otherwise use the set of distributions over child signatures at h-1 attainable by a legal query.
  Merge equal child classes by adding their exact rational masses. Field names and branch labels
  are discarded; every local query retains its corresponding distribution as a witness.

Let V be the lexicographic pair (probability of certified recovery, negative expected query count).
A halt has value (0,0), a certified recovery (1,0). An edge e has value
sum_child e(child)*V(child) + (0,-1). V of a nonterminal class is the maximum of halt and its edges.

Induction on h: terminal labels determine the base values. Equal successor distributions over
equivalent child classes give equal weighted values by the induction hypothesis. Equal sets of
edges therefore give equal optimal values. A maximizing quotient edge has a local witness at
every representative; executing that local query preserves optimal value. For recovery, the
environment recomputes a local certified action. The quotient does not transport concrete action
identities or replace the safety checker. Local ties use the lowest field index, matching the
reference oracle. Unequal branch masses are handled with exact Fraction arithmetic.

The audit checks all 729 cube supports, seven budgets and twelve public contract structures:
61,236 state-budget pairs, 333 distinct interned nodes globally, zero discrepancies against
the original oracle in either normalized value or chosen local query.

| Budget | States | Classes |
|---:|---:|---:|
| 0 | 8748 | 2 |
| 1 | 8748 | 8 |
| 2 | 8748 | 37 |
| 3 | 8748 | 123 |
| 4 | 8748 | 158 |
| 5 | 8748 | 159 |
| 6 | 8748 | 159 |

The 184x ratio measures canonical node count, not memory usage or online speedup; the current
builder enumerates the original states and stores its signature map. No minimality claim is made.
The proof concerns the stipulated finite observation model with uniform conditional mass.

## Learned-leaf Bellman recurrence

A 20-input, 24-hidden-unit tanh MLP with 529 parameters predicts scalarized oracle value. Train on
8,100 nonterminal viable state-budget examples from the original four TRAIN contracts for 80 epochs
using NumPy SGD, seeds 17, 29, 43. The 1/512 query penalty preserves exact oracle ordering here:
the maximum possible difference in summed query cost is 64*6 < 512, and each recovered-world
increment is integral. Learned estimates are clipped to the recoverable support fraction.
Exact terminal values override the neural prediction. Shared Bellman backups are applied to
depth d with learned or zero leaves. Every actual recovery still requires the exact environment
certificate. A full-information-budget guard prevents premature abstention in viable supports.

Evaluation uses four previous public TEST and four new CHALLENGE contracts, six observation
budgets and fourteen policies, totaling 301,056 rollouts. The challenge cohort contains
1,792 episodes per policy/budget, 924 recoverable at full information. Seed 17 is the fixed
primary seed; 29 and 43 are sensitivity arms at depth two.

Challenge recovery counts:

| Budget | Fixed | Greedy | Retrieval | Zero d2 | Zero d3 | Learned d1 | Learned d2 | Learned d3 | Exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 296 | 456 | 416 | 568 | 568 | 568 | 568 | 568 | 568 |
| 3 | 420 | 644 | 632 | 648 | 780 | 760 | 772 | 780 | 780 |
| 4 | 644 | 818 | 840 | 732 | 886 | 886 | 894 | 896 | 896 |
| 6 | 924 | 924 | 924 | 924 | 924 | 924 | 924 | 924 | 924 |

Full-budget observation counts and number of graph-expansion calls, with decision memoization
within each contract/budget cohort:

| Policy | Prior queries | Challenge queries | Challenge expansions |
|---|---:|---:|---:|
| Fixed | 7444 | 7692 | n/a |
| Greedy | 6916 | 7006 | n/a |
| Guarded retrieval | 4708 | 5396 | n/a |
| Zero d2 | 4716 | 5096 | 1542 |
| Zero d3 | 4364 | 4896 | 3441 |
| Learned d1 | 4924 | 5400 | 360 |
| Learned d2 (17) | 4444 | 5040 | 1553 |
| Learned d2 (29) | 4492 | 5208 | 1624 |
| Learned d2 (43) | 4452 | 5016 | 1505 |
| Learned d3 | 4332 | 4920 | 3471 |
| Adaptive learned d3 | 4332 | 4920 | 4226 |
| Exact d6 | 4332 | 4864 | 3811 |
| Reference oracle | 4332 | 4864 | n/a |

At budget three, learned d2 recovers 772 vs zero d2 648 on CHALLENGE and 776 vs 688 on
prior. At budget four the challenge learned d2 seeds all recover 894/896 oracle-achievable.
At full budget learned d3 improves on retrieval, but zero d3 uses fewer challenge queries
than learned d3. The simple adaptive margin scheduler is more expensive than fixed d3 in
expansions and yields identical recovery/query counts at budget six. This is negative evidence
for that stopping rule. Wall time is not an equal-compute comparison; caches are warm across
some cohorts. The recurrent computation is a shared algorithmic Bellman update, not a trained
recurrent transformer. No BPD intervention or real Baby Goblin weights were used.

## Execution receipt

Executed locally with OPENBLAS_NUM_THREADS=1: 6.27 s elapsed, 132572 KiB peak RSS,
zero GPU use, exit code 0. Four focused regression tests passed in 2.20 s. The local graph
implementation matched Git blob 95cb3d550c856f3316b2562a1c433a0d45524554. The prior
transfer campaign was independently reproduced from exact Git blob
1ebb10ad5ed0084987eb86c86446468009d7926c.
Previous PR head d1446defe51801aff8201b10b7c94705cb14b3b5 passed repository CI
(run 46328293888); new full-repo CI remains a separate check.

Run:

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_graph
python -m pytest tests/unit/test_surgeon_graph.py
```

No generated runs or model weights committed. Public challenge structures cannot establish
blinded generalization. Next: sealed family generator with wider fields and correlations,
equal-compute anytime search, learn to predict quotient classes with certificate-checked local
transport, Lean mechanization, and actual recurrent-weight controllers under operator caps.
