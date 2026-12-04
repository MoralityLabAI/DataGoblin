# DG-SURGEON-38: incremental alternative certification

Public CPU-only abstract weighted recovery campaign. This module separates retained
state records from screened query summaries. No actual kernel operations, external
model inference or privileged execution authority.

## Partial alternative intervals

For a state with positive mass M, horizon h, and base certified interval [L0,U0],
screen a legal query by evaluating the base bounds of its two outcome states,
without retaining either child. With penalty a/b, its utility-mass bounds are

    Lq = Lleft + Lright - a*M
    Uq = Uleft + Uright - a*M.

A screened query retains only its aggregate interval. A query may later be admitted
into the shared proof DAG, retaining its child records and using their refined bounds.
Every unseen alternative retains the parent base upper bound U0. Consequently

    L = max(0, max screened Lq)
    U = min(U0, max(0, max screened Uq, U0 if any query remains unseen)).

For nonterminal states, induction on horizon and validity of the base bounds
establishes L <= optimal scalar utility mass <= U. The lower witness either halts
or chooses the maximizing screened/admitted query; screened-only child witnesses
use the base recovery-or-halt policy. Every admission preserves monotonicity of
the interval, and child updates propagate to ancestors. The checker reconstructs
the legal alternative set, all screened base pairs and admitted child intervals.
It never treats an omitted alternative as eliminated. Original-domain policy replay
checks the lower witness independently of the interval search. The checker shares
trusted domain/count primitives with the planner.

The implementation screens unseen queries in ascending coordinate order, then
admits and refines an optimistic alternative. Each successful step is a screen or
an admission. It stops on the requested normalized gap, step limit, state-record
limit or summary limit. Both capacity limits may grow to resume the existing DAG.
It does not evict proofs, learn a scheduler, or skip expensive legal-query enumeration.

Record count and query-summary count are separate resource measures, not byte or
RSS limits. The admitted-edge and reverse-dependency structures, temporary query
enumeration, staged children, count/schedule caches, certificate export and checking
all require additional memory. In particular, one retained state and 64 summaries
does not mean constant total memory or constant-time proof construction.

## Executed campaign

Four public factor-domain fixtures, record caps 8/32/128, target gap 0.10,
penalty 1/20. Full-expansion comparator allows up to 12 expansions; incremental
allows up to 128 screen/admission steps and 512 retained query summaries. These
are different work units, so this is a record-cap comparison, not a matched
compute comparison. Each arm uses a fresh domain and planner. Verification
includes independent certificate extraction/checking and original-domain replay.
Matched full scalar DP supplies the optimum. All 24 intervals and lower policies
pass the audit.

| Graph | Width | h | Record cap | Full gap | Incremental gap | Incremental records | Screens | Admissions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Proxy | 8 | 3 | 8 | .387500 | .162500 | 7 | 26 | 3 |
| Proxy | 8 | 3 | 32 | .162500 | .062500 | 15 | 46 | 7 |
| Proxy | 8 | 3 | 128 | .145000 | .062500 | 15 | 46 | 7 |
| Chain | 8 | 2 | 8 | .348651 | .106955 | 7 | 31 | 3 |
| Chain | 8 | 2 | 32 | .106955 | .082862 | 17 | 66 | 8 |
| Chain | 8 | 2 | 128 | .082862 | .082862 | 17 | 66 | 8 |
| Ladder | 16 | 2 | 8 | .228800 | .067787 | 3 | 17 | 1 |
| Ladder | 16 | 2 | 32 | .228800 | .067787 | 3 | 17 | 1 |
| Ladder | 16 | 2 | 128 | .067787 | .067787 | 3 | 17 | 1 |
| Chain | 64 | 1 | 8 | .450372 | 0 | 1 | 64 | 0 |
| Chain | 64 | 1 | 32 | .450372 | 0 | 1 | 64 | 0 |
| Chain | 64 | 1 | 128 | .450372 | 0 | 1 | 64 | 0 |

Incremental reaches tolerance in 10/12 arms vs 2/12 full-expansion arms.
The 64-field chain has a zero scalar optimum at horizon one with these action
predicates; the exact certificate proves that no query can improve on halt.
A separate regression test certifies a positive one-query recovery utility
with one retained state and one screened summary.

The ladder cap-8 incremental arm takes 107.35 ms including checking/replay vs
428.55 ms full DP (3.99x in this run), with zero actual regret and a .067787
certified gap. The full-expansion cap-128 comparator obtains the same gap using
63 records and 136.82 ms including checking/replay. The 64-field cap-8 arm
takes 1108.79 ms including checking/replay vs 555.29 ms full DP; eliminating
retained child records trades space for recomputation. The count-call totals
for ladder cap-8 and chain64 cap-8 incremental are 166 and 388 respectively.
Single-run timings do not establish a general speedup. The 64-field result
is at horizon one, and all fixtures are public development cases.

## Receipt

Local campaign completed in 7.34 s process elapsed, peak RSS 98,972 KiB.
Five focused pytest tests passed in 6.08 s. Randomized tests cover 24 weighted
four-field problems, five horizons, two penalties and three capacity-growth
stages (720 audits), against the explicit-world planner with lower-policy replay.
Additional tests cover nonzero recovery without child retention, unseen-bound
forgery, independent summary and record caps, missing admitted children, duplicate
queries, cap growth and full campaign replay.

Locally executed implementation Git blob 1f42b7771be8646e02e374ab114c05a435e425a0
and test blob 66ce5d6046639975c8c033644f75db74db8745e6 match committed files.
Previous SURGEON-33/34 CI run 46353287910 succeeded. Latest repository-wide CI
remains a separate check.

Run:

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_incremental
python -m pytest tests/unit/test_surgeon_incremental.py
```

Next: avoid repeated legal-query enumeration, bounded proof eviction and
recomputation, scheduling by predicted certified-gap reduction per unit of work,
and matched-count-budget evaluations. Lean refinement and real Baby Goblin/BPD
inference remain outstanding.
