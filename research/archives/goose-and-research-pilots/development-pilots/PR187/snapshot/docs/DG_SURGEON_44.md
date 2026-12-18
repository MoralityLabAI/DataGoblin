# DG-SURGEON-44: verification-inclusive scheduling

Public CPU-only finite weighted recovery experiment. This extends the replayable recipe
planner (SURGEON-39/41) with transactional admission and a shared work ledger.

## Shared budget and admission

The planner, candidate verifier and lower-policy replay use a common integer work
ledger. Charge one unit for each engine solve call (including hits), alternative
evaluation, scheduler candidate inspection, initial feature extraction, score,
root aggregation, and replay-node visit. Charge two setup units for the base
and legal query set. Static feature components are cached per root query.
A feature-vector extraction or score is one coarse unit regardless of its
primitive arithmetic cost. Cache maintenance, copying, ordinary Python
bookkeeping, fixture creation, offline fitting, and the external benchmark
audit are not individually charged. This is a deterministic operation budget,
not an exact FLOP or wall-time budget.

For each proposed refinement:
1. Evaluate the proposed next-depth recipe with the bounded search cache.
2. Recompute its interval using a fresh verifier cache; if the lower value
   is positive, regenerate its policy with a separate fresh replay cache
   and check the original-support terminal predicates.
3. Charge aggregation and commit the completed immutable recipe. The root
   interval is recomputed from all admitted receipts and the base upper bound
   for unseen alternatives.

Every interrupted transaction leaves the previously admitted certificate
unchanged. An exhausted budget cannot admit an unchecked candidate. This
maintains the interval invariants of SURGEON-39; the external audit also
rechecks the final certificate and lower witness. That audit is separate from
incremental admission and is deliberately outside the online ledger. The
checker and search share trusted recurrence and arithmetic code, so this
is not independent verification of the implementation itself.

The per-engine cache capacity is bounded. During admission the search cache
and a verifier cache may coexist; the replay cache may also coexist with
both. The cap is not a single global cache-entry limit or a byte/RSS cap.
Root recipes, scheduler features and temporary objects consume additional
memory.

## Cost-aware learned scheduling

Compare round robin, optimistic upper bound, the previous SURGEON-41 ridge
ranker, and a new ridge ranker trained on local interval-width reduction per
charged search + fresh checker + replay unit. Both learned arms use eight
features and 200 labels from eight public width-five training models. The
new label denominator does not include scheduling or aggregation, and
uses cold candidate caches; online work may differ. Neither ranker is a
recurrent neural controller.

Evaluation uses 12 public width-six/seven changed-predicate models, horizon
three, cache capacities 8/32, and total budgets 256/1024/4096. All four
policies use the same charged work rules. This gives 288 root audits.
Every run respected its total ledger, contained the full-depth optimum,
and passed independent final recipe reconstruction and lower-policy replay.

Results averaged across the 12 models at capacity 8 (times summed):

| Total budget | Scheduler | Mean certified gap | Mean actual regret | Online ms |
|---:|---|---:|---:|---:|
| 256 | Round | .251489 | .187648 | 8.29 |
| 256 | Optimistic | .251489 | .187648 | 10.43 |
| 256 | Prior learned | .186742 | .122901 | 8.21 |
| 256 | Total-cost learned | .251489 | .187648 | 7.34 |
| 1024 | Round | .041823 | 0 | 31.05 |
| 1024 | Optimistic | .041823 | 0 | 29.69 |
| 1024 | Prior learned | .041823 | 0 | 32.54 |
| 1024 | Total-cost learned | .041823 | 0 | 29.61 |
| 4096 | Round | .041241 | 0 | 99.65 |
| 4096 | Optimistic | .027057 | 0 | 101.48 |
| 4096 | Prior learned | .041823 | 0 | 100.45 |
| 4096 | Total-cost learned | .027267 | 0 | 103.48 |

The mean gap/regret results at capacity 32 are identical to capacity 8.
Each row consumes exactly 12 times its stated total budget. At budget 256,
prior learned priority reduces the mean gap by 25.7% and regret by 34.5%
relative to optimistic priority. The advantage does not persist at the
larger budgets. The new total-cost model fails to improve the low-budget
result and approaches optimistic priority at budget 4096. This is negative
evidence for the particular local cost-aware regression target.

Charged work breakdown, capacity 8 and budget 256, summed over 12 roots:

| Phase | Optimistic | Prior learned | Total-cost learned |
|---|---:|---:|---:|
| Search | 1242 | 748 | 864 |
| Candidate check | 1008 | 686 | 726 |
| Positive-witness replay | 0 | 156 | 0 |
| Candidate inspection | 702 | 648 | 648 |
| Static features | 0 | 78 | 78 |
| Learned scoring | 0 | 642 | 642 |
| Root aggregation | 96 | 90 | 90 |
| Setup | 24 | 24 | 24 |
| Total | 3072 | 3072 | 3072 |

At this budget the prior learned scheduler spends 720 units on feature
extraction and scoring, and achieves better decision quality despite that
charge. The optimistic and total-cost arms have not found a positive lower
witness in this cohort, explaining their zero replay work. No general
wall-clock superiority is established by these small single-run timings.
The large verification share motivates admission-check reuse across
depth increments, with explicit proof-dependency validation.

## Verification receipt

Local full campaign: 2.44 s process elapsed, 97556 KiB peak RSS,
OPENBLAS_NUM_THREADS=1, exit zero. Four focused tests pass (1.81 s):
64 increasing-budget/policy/cache cases, 400 randomized support/budget
cases, exact cache-hit charging, tampered-recipe rejection, and replay
of all 288 campaign configurations. Local module blob
128f0088a00c7b5fd1dbfdb35df0fdfa955c4560 and test blob
95e4486b5fc18062bf86fadae6d8e8267af6f2e4 match the committed files.
Dependency surgeon_recipes.py blob 6f30d31acd087140bb229651f8810f2e41e2bdbd
also matches. Tests use local matching standalone modules, not a full
repository checkout. Previous SURGEON-39/41 CI run 46360183523 succeeded.
New full-repository CI is a separate gate.

Run:
```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_total
python -m pytest tests/unit/test_surgeon_total.py
```

Next: use global certified-gap reduction (rather than local width shrinkage)
as the scheduling reward; reuse admitted proof fragments in the verifier
under an explicit dependency and memory ledger; integrate a resource-capped
real recurrent proposer. Factor-domain recipes, sealed family evaluation,
Lean refinement and real Baby Goblin/BPD inference remain outstanding.
