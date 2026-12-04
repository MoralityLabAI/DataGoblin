# DG-SURGEON-47/48: incremental verifier reuse and global-gap scheduling

CPU-only public finite weighted recovery development campaign extending SURGEON-44.
No actual kernel operations, privileged execution or external model calls.

## 1. Independent verifier retention

Candidate admission continues to reconstruct each proposed root recipe and replay its positive
lower witness. The search, checker and replay engines have distinct bounded LRU caches. The
retained mode keeps checker-produced completed subproblems across admission attempts; the fresh
mode clears the verifier and replay caches at the start of each attempt. Search-produced values
and fitted scores never populate the verifier caches. All caches are scoped to one fixed trusted
problem, including its support, predicates, masses and utility penalty. The model must remain
unchanged during use. No claim about untrusted mutation of the Python objects or cross-model
cache transport is made.

An interrupted or rejected candidate does not change the admitted root receipts. The checker
may retain independently computed completed subproblems from that attempt. A work charge applies
even to cache hits. The memory limit is per-engine retained entry count, not a total byte cap.
Root receipts, temporary objects, and the three simultaneously retained caches are additional
resource considerations. The external final certificate reconstruction and policy replay are
outside the online ledger; incremental admission and replay are charged within it.

## 2. Closed-interval reuse

For fixed support S and remaining observation horizon h, the depth-limited recurrence produces
L_d <= V*(S,h) <= U_d. Its lower value is nondecreasing and its upper value nonincreasing with
backup depth d. If L_d=U_d=v, then for every d' >= d (up to h), the interval is [v,v]. A
maximizing lower witness from depth d remains feasible at depth d'. If a cached witness is a
query, replacing its child lower witnesses with their deeper versions cannot decrease its
utility, and cannot increase it above v, the true optimum. Hence the earlier query remains a
valid maximizing witness even if a different tie-breaking choice is returned by full deeper
recomputation.

ClosureEngine uses a single bounded LRU table. A closed interval is stored under (S,h,-1)
together with the sufficient backup depth and witness. Nonclosed intervals retain their usual
depth-indexed key. A deeper lookup can use the closed entry after charging one solve call;
otherwise evaluate the ordinary recurrence. This rule does not equate different remaining
observation horizons. It relies on the finite exact arithmetic and monotone recurrence
established for SURGEON-39. The checker independently computes these entries, and replay
still checks the recovery leaves. It is not a mechanical Lean theorem.

## 3. Global-gap regression

Fit 15 ridge coefficients to the immediate decrease in the actual root interval width, normalized
by root mass and cold search/admission/replay/aggregation cost. Eight width-five training models,
horizons two and three, four seeded random refinement trajectories each. At every visited
scheduler state, label every eligible next-depth candidate using exact precomputed outcomes.
The feature vector adds root lower/upper values, candidate lower, competitor upper, relative
upper bound, fraction screened and fraction of competitors meeting the current upper bound
to the previous eight-feature representation. 2,903 examples, of which 1,008 have positive
immediate gap reduction. This is supervised regression of immediate global reward, not RL
or multi-step optimal scheduling. Labels do not charge feature inspection/scoring, and use
cold transaction costs, which can differ from retained online cache costs. Online feature
extraction, global feature calculation and scoring are charged to the ledger.

Evaluation: twelve public width-six/seven changed-predicate models, horizon three, cache caps
8/32, budgets 256/1024/4096; compare optimistic, prior learned and global learned with fresh
and retained verification. 432 configurations. Fresh optimistic/prior learned reproduce
SURGEON-44 receipts, result and ledger use exactly. All 432 audits reconstruct the final
certificate and replay the policy from capacity zero, with exact-optimum containment.

Mean results across twelve models (cap 32, retained verification):

| Budget | Scheduler | Mean gap | Mean regret | Online ms summed |
|---:|---|---:|---:|---:|
| 256 | Optimistic | .251489 | .187648 | 7.02 |
| 256 | Prior learned | .186742 | .122901 | 6.74 |
| 256 | Global learned | .251489 | .187648 | 6.98 |
| 1024 | Optimistic | .041823 | 0 | 27.73 |
| 1024 | Prior learned | .041823 | 0 | 27.59 |
| 1024 | Global learned | .060256 | .000275 | 26.45 |
| 4096 | Optimistic | .027057 | 0 | 93.95 |
| 4096 | Prior learned | .041823 | 0 | 96.22 |
| 4096 | Global learned | .027594 | 0 | 98.52 |

At horizon three, mean gap/regret are identical between fresh and retained checker arms
for each mode/budget/capacity in this run. Additional hits often replace terminal evaluations
that cost one unit anyway. Immediate global reward is sparse and did not improve on the
earlier local scheduler; delayed multi-step effects are a hypothesis for follow-up rather
than an experimentally isolated causal explanation.

## 4. Deeper verifier ablation

Six additional public models at horizon four, caps 32/128, budgets 4096/16384,
optimistic scheduling, fresh/retained/closed verification: 72 additional audits.
All 72 certificates and lower policies verified against the exact optimum.
Aggregated across six models:

| Cap | Budget | Verifier | Mean gap | Mean regret | Check+replay units | Checker hits | Online ms |
|---:|---:|---|---:|---:|---:|---:|---:|
| 32 | 4096 | Fresh | .035303 | .022156 | 12375 | 1642 | 58.83 |
| 32 | 4096 | Retained | .035303 | .022156 | 12375 | 1801 | 58.29 |
| 32 | 4096 | Closed | .035303 | .022156 | 12375 | 1805 | 65.04 |
| 32 | 16384 | Fresh | .006814 | .000526 | 58511 | 10108 | 198.06 |
| 32 | 16384 | Retained | .006814 | .000526 | 58499 | 10287 | 200.41 |
| 32 | 16384 | Closed | .006814 | .000526 | 58499 | 10291 | 200.54 |
| 128 | 4096 | Fresh | .021806 | .009397 | 12186 | 2548 | 53.68 |
| 128 | 4096 | Retained | .021806 | .009397 | 11952 | 3139 | 57.37 |
| 128 | 4096 | Closed | .021806 | .009397 | 11952 | 3240 | 57.16 |
| 128 | 16384 | Fresh | .004955 | 0 | 57954 | 16067 | 183.55 |
| 128 | 16384 | Retained | .004926 | 0 | 57660 | 17130 | 185.38 |
| 128 | 16384 | Closed | .004926 | 0 | 57660 | 17242 | 191.87 |

At cap 128 / budget 16384 the fresh verifier admits 123 refinements and the retained/closed
verifiers each admit 124. Total work respectively 88170, 88026 and 88026 units; some runs
finish below the allowed budget. Ordinary retention reduces verification/replay work by only
0.5%. Closed reuse produces 370 cross-depth hits in this cell but no additional reduction in
charged work. The targeted nonterminal regression does demonstrate a depth-one exact recovery
value reused at depth three with only one charged operation. The present benchmark does not
establish an end-to-end advantage for either retention or closure caching. Single-run timings,
coarse operation budgets rather than CPU/FLOP equivalence.

## 5. Verification receipt

Local campaign: 5.21 s process elapsed, 99212 KiB peak RSS, exit zero, Python 3.13.5 and one
BLAS thread. Four focused pytest tests passed in 4.76 s. The closure test compares 4,860
state/horizon/depth/cache combinations on twelve random weighted problems, including zero
mass worlds, against the previous recurrence and replays positive query witnesses. Tests
also cover exact shallow closure, malformed candidate rejection under retained cache, and
zero-capacity transactional admission. 504 campaign audits and all ledger checks passed.
Module blob 1d1789e89ded4a7562089407160ffd78e34a14ac and test blob
37f28522759b48952ce4b5df0daca8328a9e12bd match locally executed files.
Dependencies matched the committed recipes blob 6f30d31acd087140bb229651f8810f2e41e2bdbd
and total blob 128f0088a00c7b5fd1dbfdb35df0fdfa955c4560.
Previous SURGEON-44 CI run 46361201290 succeeded. Full repository checkout and local
Ruff/Lean remain unavailable; new full CI is separate.

Run:

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_reuse
python -m pytest tests/unit/test_surgeon_reuse.py
```

Next: train against delayed global returns or potential-shaped rewards, prioritize expensive
nonterminal certified entries rather than terminal cache hits, and integrate the proposer
into a resource-capped real recurrent controller. No real Baby Goblin, BPD, factor-domain
recipe integration, or Lean compilation was exercised here.
