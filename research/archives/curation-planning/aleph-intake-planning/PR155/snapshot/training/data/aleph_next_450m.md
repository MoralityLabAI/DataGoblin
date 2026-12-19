# Aleph next 450M: rolling continuation intake

29 November 2026. Target 450M additional nonpadding processed positions
(400M–500M acceptable only after operator review of actual release).
Planning contract: [aleph_next_450m.json](aleph_next_450m.json).
This is a new candidate mixture, not a claim of available or admitted
450M tokens. It proposes bringing formal and procedural lanes forward
relative to the active 10B schedule; reconcile actual parent-lane debits
and remaining stage budgets before a versioned release. Do not rewrite
the currently running stage.

## First action: actual consumed corpus and checkpoint

Recover the actual last durable native checkpoint and current in-flight
batch manifest from the local/Colab runner. Bind the original tokenizer
digest, model/recipe, absolute positions, optimizer step, LR clock, RNG,
cursor and all consumed corpus manifests. The previous reported 100M
checkpoint is historical evidence, not today's assumed cursor. Reserve
the complete in-flight root set in dedup even if it has not finished.
Record a precise absolute start and end only after reading the receipts.
Never reset optimizer, schedule, cursor or model. The old source manifest
remains immutable.

## Collection queue

| Lane | Proposed positions | Priority |
| --- | ---: | --- |
| All owned Lean/formal data | 50M | P0 |
| All owned gameplay and procedural data | 75M | P0 |
| Frontier research traces incl. authorized Fable candidates | 125M | P1 conditional |
| ResearchTaste | 50M | P1 conditional |
| Titrated synthetic reasoning | 30M | P1 conditional |
| Native research trajectories and verified repairs | 20M | P0 |
| General educational/scientific/math anchor | 100M | P0 |
| Total | 450M | |

Start each P0 intake concurrently, CPU-only. Use local credentials already
configured for the authorized operator. Do not leak tokens or request paid
teacher calls. Inventory existing private Hugging Face datasets and all
local owned game and Lean archives, including the reported private
dg-lean01-verified-corpus and user's gameplay corpus. Exact game URI and
actual complete consumed manifest are missing from the public receipts;
recover locally and report. Never assume a named release is available.

### Lean

Read owned_corpus_catalog.json and formal_game_catalog.json. Refresh all
authorized pinned Git checkout inventories and prior verified corpus.
The historical broad tree scan counted 1,219 Lean files / 84,889,171 bytes
including 7 giant certificate files; neither the byte count nor the older
35-checkout inventory is an Aleph token count. Reconcile instead of adding
them. Include every distinct, rights-cleared, unused eligible train root:
MathCan, EvalMath, LoopedTransformers, BPD, Compactification-Theory,
other owned formal projects and checked DG imports. Split by theorem
lineage, not by file window. Exclude held-out tasks and generated duplicate
certificates. Keep giant raw numeric certificates separately and count
only useful verified representations after inspection; do not use them
as quota filler. Preserve theorem/assumptions, proof-state/tactic pairs,
successful and failed attempts, kernel results, and actual replay costs.
External LeanDojo/mathlib are fallback candidates if owned supply is low.
Report exact frozen tokenizer counts and root coverage.

### Games

Recover user-owned game archives and distinct scenario roots: AICourt,
Storyworld/TRMStoryworld, Control-Harness, TheySing, EvalMath,
procedural logic and RLT verified repair exports. AICourt prior 2,000
heuristic episodes estimate ~37.65M cl100k serialized tokens; Control-Harness
40,029 transitions ~5M whitespace units; TRMStoryworld manifest 2,089 rows.
These are different units, not additive Aleph tokens. Re-tokenize and
remove repeated state dumps and overlapping cohorts. Preserve legal
observations/action sets, chosen action, transition, reward, independent
counterfactual and cost. No privileged state in policy input. Include all
admissible unseen owned train roots. If owned Lean/game sources exceed
soft targets, transfer discretionary quotas while keeping total within
400–500M; if even that is insufficient, report overflow for next release.
No repeats to fill shortfalls.

### Fable and research taste

Prioritize the already filtered research-relevant Fable candidate pool
and exact recent campaign inventory (see manifest URIs). PR 131 reports
916,829 output/thinking provider tokens from 46 successful requests,
PR 136 reports 15/16 verifier successes, PRs 144/146/150 define new
research portfolio/mechanism work. These are research-only or planned
artifacts, not training releases. Do not ingest their raw or restricted
derivative records. Explicitly verify intended-use rights, origin,
provider terms, lineage custody and permission before admitting any
Fable material. Do not treat teacher reasoning as ground truth.
Fallback to independently cleared OpenMathReasoning, OpenScienceReasoning-2,
OpenThoughts3 and other nonbenchmark research-relevant reasoning.
Deduplicate aggregates and count actual accepted Aleph tokens.

ResearchTaste stage_100m has 65.18M staged train tokens, with only 15.17M
reported v1 open-license tier and 50.01M pending upstream review.
No independent RT02 admission yet. Run PR 154's local preflight with
original private stage and steward receipts; no fabricated approvals.
Use admitted 2048 raw text and, only with verified source-event context,
causal decision views. Respect original source rights and all holdouts.
If review is slow, release other lanes first; never block the next
checkpoint on unapproved data. Use rights-cleared scientific/reference
or math substitutions and report the realized mixture.

### Titrated synthetic sets

Read papers/synthData/RANKINGS.md and SYNVAL reports. Existing symbolic
proxy experiments support initial dense intermediate supervision,
a uniform family floor, and modest experimental soft routing. They do
not demonstrate a universal next-token LM allocation. The measured
SYNVAL-05 soft-transfer gain is small (+0.969 percentage points vs uniform
at L8); the larger-budget shared GRU in SYNVAL-04 favors uniform over
hard gap routing. Gradient-dot scoring failed as a finite-horizon
predictor in SYNVAL-06. Use these as testable priors, not promotion gates.

Register 30M positions across fresh independent train roots:
15M full checked traces, 7.5M random intermediate plus endpoint,
7.5M endpoint/repair views. This is an unvalidated proposed mix. Inventory
actual local titrated sets and identify their exact manifests, generator
versions and train roots. Do not automatically turn proxy experiment
logs or dev/assessment roots into LM targets. If pre-existing eligible
sets are smaller, use verified fresh procedural/EvalMath generators or
explicit shortfall substitution. Keep matched trial variants separate;
do not count two views of the same root as unique source tokens. Maintain
at least a uniform floor across families; assess family gap and coverage
on the real checkpoint before changing weights. No paid inference.

### Native and general

Join unused verified native research gym train records, model atlas,
Lean/game repair records (assigned to one lane only), proof outcomes,
approved research decisions and evidence revisions from recent projects.
Historical BPD V3 is archive-only pending remediation. Quarantine
restricted teacher archives and all sealed/dev/test lineages. Optional
scrubbed personal AI conversations need permission/secret/PII screening
and third-party rights; do not upload private chat logs to GitHub.
The broad anchor is 65M new education/reference + 25M scientific prose
+ 10M informal math: sample permitted fresh FineWeb-Edu, FinePDFs-Edu,
DCLM, Cosmopedia, peS2o, Common Pile and FineMath sources. Check overlap
with consumed educational and scientific data. No generic code lane
in this increment.

## Build and release

1. Reconstruct source-bound consumed and in-flight root/passage index,
   pinned dataset/file revisions, intended-use rights receipts and reserved
   evaluation lineage. Fail closed on unresolved rights and custody.
2. Count all candidate/accepted unique source tokens and actual packed
   nonpadding/loss-bearing positions separately with exact SmolLM2
   tokenizer SHA-256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c.
   No approximate counts for admission. Retain root and source IDs,
   exact and near/passage duplicate evidence, source/exclusion totals.
3. Use qualified native document-isolated 2048 packing and actual shifted
   label conventions; mask context/tool/unknown outcome as appropriate.
   No cross-root labels or split leakage. Default zero repeated roots
   in release, existing four-presentation maximum across all static
   root views and cumulative exposures. No forced quota fill.
4. Materialize ordered ~50M-position CPU-verified immutable shards,
   preferably nine for 450M. Each shard is a fresh increment; shuffle
   eligible roots reproducibly while preserving source mix and separate
   source-conditional eligibility. Keep exact hashes, lane debits,
   actual position/label counts and root custody. Write receipts as shards
   complete. Treat earlier completed shards as consumed only when the
   trainer confirms actual exposure. Hold any final tail until approved.
   For any shortfall, refill with new permitted math/science/general
   sources after owned coverage; document substituted lane debits. Target
   450M; minimum 400M, maximum 500M; if below 400M report HOLD or request
   smaller release. Do not delay a qualified existing run.
5. Stage locally/Drive under a new versioned immutable manifest. Suggested
   private repo name AlephFunk/aleph-next-450m-v1 is proposed only; publish
   only with authorization and redistribution rights. No raw data to Git.
6. Deliver actual GO/HOLD, per-shard URIs and SHA-256, token counts by
   source/family/objective and parent lane, prior overlap exclusions,
   unresolved shortfall, and checkpoint handoff identity. Qualify native
   runner restore/save parity before any approved paid compute. No training
   launch or paid inference authorized by this plan.

Use available CPU collection and packing processes only; avoid competing
with the current accelerator job. Keep the current batch and prior
checkpoint unchanged. No claimed new admitted tokens until actual receipts.
