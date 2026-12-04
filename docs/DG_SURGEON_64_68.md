# DG-SURGEON-64–68: joint depth allocation, hard work admission, warm-cache teacher and checkpoint gate

Offline CPU-only abstract weighted recovery campaign extending SURGEON-58/63.
No actual kernel operations, privileged execution, or live checkpoint inference.

## 64. Completion-cost estimates

Fit a 12-coefficient ridge regressor to log(1+c) for 216 independently
checked cold transactions from twelve width-six training roots (four
predicate/support families, seeds 0..2, horizon three). Features use
only current support geometry, horizon, proposed depth, and base child
bounds. The cost includes the root scan, exact recurrence in separate
search and checking engines, positive-witness replay, and aggregation.
The evaluation uses actual executed transactions, not only menu simulation.
An operation ledger charges each solve (including cache hits), alternative,
replay visit, scan and aggregation. Unfinished transactions consume charged
work but cannot admit a receipt. This is a hard limit in the declared
operation units, not a hard time, FLOP or RAM limit.

Calibration on eight width-seven roots (seeds 10/11, 168 cost labels)
uses the maximum actual/predicted ratio, 1.77311761. The public evaluation
cohort contains 16 roots (widths six/seven, seeds 70/71, same four families,
horizon three), yielding 312 held-out cost comparisons. Mean absolute
relative prediction error is .13574268; the calibrated estimate covers
308/312 actual transaction costs (.98717949). The empirical margin does
not guarantee coverage on new inputs. The real operation ledger remains
authoritative.

## 65/66. Exact-teacher imitation and budget-aware neural gating

Generate supervised allocation slates from the training menus. Sample
partially admitted shallow depth vectors, then solve the residual direct
allocation problem at each budget. Train on the chosen query-depth options
with uniform mass across the teacher-selected alternatives. The target
is an optimal allocation under privileged cold costs and values; the
online features do not include the future menu entries. These slates
are sampled states rather than optimal sequential trajectories.

Fit an 18-coefficient ridge ranker and a two-pass slate-message RNN:
first H=tanh(XW); second Z=tanh(XW+HR+mean(H)C); scores=Zv.
Width eight, 280 parameters. Train with listwise cross-entropy and
20 epochs of clipped SGD. 192 slates, 3292 candidate labels.
Training loss 2.84069472 -> 2.54098658. A permutation test checks
equivariance of the model scores. This is a small learned proxy,
not Baby Goblin or a transformer checkpoint.

Compare the optimistic one-level baseline with full-slate linear,
RNN with the empirical affordability gate, gated RNN with a fixed
remaining-budget threshold of 512, and a post-exploration shortlist
(optimistic top two queries, at most two next depths each, caching
static geometry). The shortlist was added after the first evaluation
and rerun on the same public cohort; it is exploratory, not an
independent validation. Gated modes skip the recurrent pass below
their threshold or if estimated affordable work does not remain.
Invalid or failed score callbacks fall back to linear scores.
No model-provided values or authorization are accepted.
All online modes execute chosen transactions against the actual
bounded ledger, with a fresh cache for each of search, check and
replay, cap eight per engine. Scheduler feature/cost extraction,
linear scoring, recurrent vector updates and output scoring are
charged in coarse units; ordinary Python control/bookkeeping,
training, exact-teacher menu construction and final external audits
are outside the ledger.

All 320 online runs contain the exact full-depth scalar optimum,
respect the operation cap and pass fresh selected-transaction replay.
The offline direct teacher has privileged full-menu information and
an uncharged computation cost; it supplies an attainable bound for
this cold transaction model, not an online speed baseline.

Mean certified gap across the 16 evaluation roots:

| Budget | Exact direct teacher | Optimistic | Linear | RNN | Gated RNN | Shortlist |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | .239653 | .316519 | .416791 | .388867 | .416791 | .390758 |
| 256 | .115615 | .225767 | .376103 | .363215 | .376103 | .316519 |
| 512 | .109202 | .173951 | .281999 | .333579 | .281999 | .199089 |
| 1024 | .066821 | .094430 | .125360 | .135161 | .133189 | .116937 |

At budget 1024, online milliseconds summed over 16 roots:
optimistic 41.57, linear 131.73, RNN 114.83, gated RNN 128.38,
shortlist 60.18. Mean actual regret respectively .059438, .073834,
.080674, .078703, .072112. Shortlisting cuts overhead relative to
full-slate learning but does not improve decision quality over the
optimistic baseline. At this budget the RNN and gated RNN spend
3900 and 3168 charged recurrent units across 16 roots; shortlist
spends 1464. The conservative affordability gate leaves budget
unused. Mean work at 1024: optimistic 1024, linear 903.8125,
RNN 907.8125, gated 883.8125, shortlist 887.0625. The learned
models use less work partly because they stop earlier, not because
they have achieved tighter certificates. Keep optimistic as default.

## 67. Exact warm-cache history teacher

Enumerate strictly increasing per-query depth histories; at each
transaction carry the three ordered bounded memo tables, each produced
by its own exact engine. Merge histories only if depth vector and
all ordered memo contents agree, retaining minimum spent cost.
For a fixed problem the future transaction dynamics and cost depend
only on this state, so lower spent cost dominates higher spent cost.
Enumerate every permitted upgrade, including apparently dominated
queries that may prime a cache. A failed transaction leaves prior
receipts and caches unchanged. A closed root cannot improve the
objective by spending extra work. The search is exact for the
declared strictly monotone, successfully admitted transaction
schedules if its state cap is not exceeded. Repeating equal/lower
depths merely to prime caches, retaining incomplete transactions,
and arbitrary general warm histories are outside the model.
The oracle explicitly rejects widths >4, horizons >3, and state-cap
overflow. Offline enumeration and precomputed value-menu costs
are not charged to the compared budget.

Twelve width-four, horizon-two instances (four priors, budgets
32/64/128, cap four per engine) and one width-three, horizon-three
conjunction (budget 128, cap 16) complete exactly, visiting 1975
distinct states summed across the 13 cases. All exact warm plans
replay, and their optimal objective agrees with the cold direct
teacher on these cases. The deeper oracle visits 919 states and
certifies zero gap at cost 103. An additional fixed width-four
horizon-three trace, ((0,3),(1,3),(2,2)), with cap 32, costs 257
warm vs 275 cold: 18 units saved (6.5%). This demonstrates real
cache-dependent work without establishing an improved optimal
warm allocation in the tested cases.

An independent unmerged history enumeration in the unit tests
matches the memoized history oracle at three budgets. Arithmetic
and replay use the same trusted recurrence family. No polynomial
warm-cache theorem or general scalability claim.

## 68. Baby Goblin first-action qualification kit

The sandbox has no model checkpoint or operator-provided resource-cap
wrapper. No real model was loaded, downloaded, or invoked. The
preflight checks only whether the operator's checkpoint file and
executable wrapper exist; even if both exist it returns
operator_review_required, never a qualification result.

Add an offline packet exporter and independent response audit with
16 public first-action tasks (families as above, separate seeds 81/82,
budgets 128/256). The packets expose only the candidate query/depth
and 18 causal features. The required response list contains objects
with exactly id, query, depth. The audit rejects duplicate or unknown
IDs, malformed rows, boolean/noninteger or out-of-range choices,
and records missing or exhausted responses. It executes legal
proposals with the transaction ledger and independently checks their
bounds and positive recovery witnesses. The first-action baseline
is optimistic query zero at depth one. The audit deliberately reports
inference_cost_charged=false, checkpoint_identity_verified=false,
real_checkpoint_qualified=false. It does not constitute a real
checkpoint qualification or a full recurrent trajectory evaluation.

The existing GDK research_loop lane now allowlists surgeon_packets
and surgeon_audit as offline, nonpromotion recipes. These recipes
do not launch models. For a live qualification, an operator must
generate responses using the local checkpoint under their hard
resource-cap wrapper, record model identity and measured inference
cost/resource telemetry, then submit responses to the audit.
No operator wrapper was executed; full GDK service execution is
not locally verified.

Offline CLI:
```sh
python -m datagoblin.environments.surgeon_qualification packets --out /tmp/surgeon-packets.json
# Operator-capped local model writes /tmp/surgeon-responses.json.
python -m datagoblin.environments.surgeon_qualification audit --responses /tmp/surgeon-responses.json --out /tmp/surgeon-audit.json
```

## Receipt

Local Python 3.13.5, NumPy 2.3.5, one BLAS thread. Final campaign
exit zero, 3.89 s elapsed, 102156 KiB peak RSS. Fit/calibration
0.639 s. Four focused pytest tests pass in .85 s, covering
18 exact transaction charge comparisons and one-unit-short
interruptions, three unmerged warm oracle comparisons, state-cap
failure, actual recurrent loss reduction and equivariance, 15
online mode/budget runs with malformed model scores and original
receipt replay, and 16 fixture proposals through the offline
qualification audit. Fixture proposals are not inference.

Git blobs of locally tested files:
- surgeon_allocation.py a75903f46c5dc8246d46c97b8bf46f806c041b96
- surgeon_qualification.py bac9e574e1662a9cc50bc42959acad1272341338
- test_surgeon_allocation.py 63ddd0dfc52fe7f77a9cd7a62960a25fa2c1b02a

Dependencies match surgeon_teacher.py e2bac24c250fdf5edfad2d54f6ecc3657222d0a7
and surgeon_jump.py 99507184b5d93edb2c6ea8d5fd49e9ee322f5704.
Previous repository CI run 46382007884 recorded 799 passing tests
and 14 skips; Ruff RUF007 corrected using pairwise in surgeon_jump.py.
The full repository checkout, local Ruff and Lean remain unavailable;
new repository-wide CI is a separate check. GDK allowlist JSON
was parsed and validated structurally before commit.

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_allocation
python -m pytest tests/unit/test_surgeon_allocation.py
```

Recommendation: keep optimistic priority. Focus further model work
on reducing actual inference overhead and use the exact teacher to
export training-only allocation examples. Real model qualification,
mechanical Lean verification, broader warm-cache optimal scheduling
and blinded evaluation remain open.
