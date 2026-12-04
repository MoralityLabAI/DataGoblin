# CATLOOP verified rewrite intake

CATLOOP contributes exact symbolic rewrite demonstrations and failed attempts to
DataGoblin. Its independent verifier lives in the paired LoopedTransformers
checkout at `research/catloop/gym.py`. The caller supplies that file's reviewed
SHA-256. Intake replays every task before exporting a training candidate.

The paired source is pinned at
[`66506064a07a5fcd537d6edb3e6701e45105ce09`](https://github.com/MoralityLabAI/LoopedTransformers/tree/66506064a07a5fcd537d6edb3e6701e45105ce09/research/catloop),
with [PR #456](https://github.com/MoralityLabAI/LoopedTransformers/pull/456)
containing the implementation and executed receipts. `source.lock.json` records
the reviewed verifier hash. The CATLOOP intake workflow checks out that exact
source and reproduces fixture generation through curation.

## Run through the existing hill-climb app

The `research_loop` lane now exposes `catloop_fixture`, `catloop_import`, and
`catloop_tiny_pilot`. These run at the offline tier. Set
`DATAGOBLIN_CATLOOP_ROOT` to the LoopedTransformers checkout if it is outside the
usual sibling location. The lane records diagnostics and has no promotion metric.

`catloop_fixture` creates public fixtures with distinct expression-context depths
for train, dev and test. Give `catloop_import` its resulting
`run:<run-id>/trajectories.jsonl` and the inspected verifier SHA-256.
The importer produces `curated/admitted.jsonl` through DataGoblin's existing
curation function. `training_ready` remains false until the training lane's gate
accepts the candidate set. Failed attempts stay in `failure_attempts.jsonl` and
never enter successful-answer SFT rows.

## CLI replay

```bash
PYTHONPATH=src python -m datagoblin.catloop.ingest \
  --input /path/to/trajectories.jsonl \
  --catloop-root ../LoopedTransformers \
  --verifier-sha256 REVIEWED_GYM_SHA256 \
  --out /path/to/new/intake
```

The intake rejects changed source, invalid record hashes, altered fixture
custody, split collisions and duplicate train roots. Proposed verifier flags have
no role in admission. Three matrix rewrite rules are checked symbolically and
replayed over exact integers; tied parameter contributions use every visit.
The scheduling task enumerates a declared integer slot model. Executable
checkpoint memory results belong to the separate LoopedTransformers benchmark.

## Training scope

The CPU pilot learns a 50-parameter routing policy from verified train tasks,
then chooses a symbolic action through a fixed executor. It compares a fixed
uniform curriculum with an acquisition rule driven by development loss. Both
arms get identical update and example budgets; public test fixtures never guide
acquisition. The subprocess enforces 2 GiB address space and 60 CPU seconds.
This is a toy student result. A Baby Goblin checkpoint fit requires an existing
checkpoint, its operator resource wrapper, and a separate training-lane run.

Live proposer captures use the existing documented Inkling-2-Mini free route or
an explicitly configured local Inkling endpoint. With neither configured the
capture reports `blocked_missing_inkling_route` and zero calls. Public structural
oracle demonstrations retain their origin label throughout curation.

## Follow-up evidence: CATLOOP-09 and CATLOOP-10

The [alignment diagnostic](https://github.com/MoralityLabAI/LoopedTransformers/blob/1eb5e3652bc3fd7d803f0060b740ca303aed7999/research/catloop/ALIGNMENT.md) uses a shared-weight recurrent classifier without an oracle executor at inference. Goal-gradient acquisition increased longer-word accuracy by 4.69 percentage points over uniform acquisition in five paired synthetic pilots, while ordinary accuracy stayed near chance. No confirmatory claim.

The [process-supervision diagnostic](https://github.com/MoralityLabAI/LoopedTransformers/blob/664221c22f8ea27071f96a05d120122b95c9460c/research/catloop/PROCESS.md) uses a deliberately structured ten-parameter stochastic two-state transition model. Random prefix labels and terminal-only labels consume equal target-label budgets; teacher-transition supervision also uses oracle preceding states. The exact rational reachability verifier reports certified compositional depth for the quantized model separately from sampled accuracy. Counterexamples at the first failing depth are retained.

These are separate public development receipts, not new training-ready CATLOOP v1 trajectories. Keep the original verifier pin and curator unchanged. For a follow-up intake schema, record operator, prefix, exact state label, supervision mode, distinct root lineage, target-label count, teacher-state-input count, certificate scope, and counterexample separately. Freeze source-family splits before using these examples for a real checkpoint fit.

The sibling [CAD-01](../categorical_adjoint/README.md) measures recurrent attention adjoints and residual bounds. CATLOOP measures symbolic acquisition and finite transition behavior. Combine their contracts at the recurrent-training interface, keeping gradient parity, approximation error, empirical task success, and exact finite certificates as distinct evidence classes.

## CATLOOP-11: finite counterexample acquisition

[Source-pinned experiment](https://github.com/MoralityLabAI/LoopedTransformers/blob/f05b752fae50080aff1f26426e5962749b9c94c0/research/catloop/COUNTEREXAMPLE.md) compared four curricula on eight paired synthetic model/corpus seeds. Counterexample acquisition reached certified depth 64 in all eight seeds, versus mean 1.625 for length/label-yoked random and 37.375 for matched hard mining. The cap is finite, and acquisition effort differs. Each arm received 4,096 selected labels; the yoked arms match selected tokens. Public post-training failures remain development-only, never train candidates. The original source pin, curator and promotion gate are unchanged.

Run `catloop_counterexample_audit` in the offline research_loop lane with the pinned `counterexample_summary.json` receipt. Its independent Python integer implementation verifies final depths and shortest failure witnesses. It checks reported token yoking but does not independently reproduce training or prove acquisition-cost equality. The separate LoopedTransformers CI replays training.

## CATLOOP-15: supervision information audit

[Source-pinned study](https://github.com/MoralityLabAI/LoopedTransformers/blob/3d8cc9af8b192c1a28b19724f1a8de372d9b3f3a/research/catloop/INFORMATION.md). Its 120 synthetic CPU fits compare clean, corrupted, inverted, random-projection and shuffled auxiliary labels. The clean versus 50%-flip primary long-word accuracy gain is 9.288 pp across twelve paired student units nested in six teacher clusters. This is public development evidence. The `catloop_information_audit` recipe independently recomputes empirical conditional MI and hidden-state agreement from contingency counts, checks target and token budget equality, and recomputes primary accuracy from raw outcome bits. The pinned input is `research/catloop/information_summary.json`. Receipt replay verifies arithmetic and recorded fields, not independently generated predictions or gradient estimates. Do not use development or test outputs as training rows; no promotion or training readiness.

## CATLOOP-17: retrospective temporal valuation

[Source-pinned study](https://github.com/MoralityLabAI/LoopedTransformers/blob/49ae13798ca61d32e64a15a9cc9edca75abf5b29/research/catloop/VALUATION.md). Its leave-one-teacher-out H4 ridge forecast has 0.004902 nats more regret than H16, narrowly within the descriptive 0.005 tolerance; fixed clean and MI-only are nearly as effective and cheaper. Full work counters show more recurrent visits despite fewer optimizer updates. The offline `catloop_valuation_audit` recomputes stored predictions and regret and checks declared teacher fold custody. It does not independently fit models, retrain students, verify timing or establish statistical noninferiority. No promotion.

## CATLOOP-TG-01: continuous-learning research gym

The [six-family tail gym](https://github.com/MoralityLabAI/LoopedTransformers/blob/133c93c0b00778eae02daf91aaf3107281ab6e7e/research/catloop/TAIL_GYM.md) covers cost-constrained task-relevant information, shortest distinguishing suffixes, minimal observable quotients, rounded inductive invariants, exact depth counterexamples, and conservative temporal selection. CATLOOP-18–20 found a 10.43 pp mean goal-weighted improvement from relevance selection over a uniform tie among full-MI channels in a public oracle-supervised pilot. That is not native model evidence.

The source-pinned offline `catloop_tail_fixture`, `catloop_tail_stage` and `catloop_tail_import` recipes keep the original legacy verifier default unchanged. For the tail, use `--verifier tail` and reviewed SHA-256 `5e184bb96ee112af169cbefb04a20e1da881cd95d2be7a52dbf044cf344f2aca` at LoopedTransformers commit `133c93c0b00778eae02daf91aaf3107281ab6e7e`. The tail default is 1,152 roots and 3,456 attempts; the independent curation replay expects 384 admitted train roots, 768 successful dev/test rows excluded and 2,304 rejected controls. External unattested proposals may be scored but cannot self-attest model provenance for intake. The original curator and training gate remain unchanged. No native checkpoint fit or paid rollout.

## TG-01 Inkling-2-Mini intake

The live TG-01 bundle contains the submitted train trajectories, the reviewed
verifier intake outputs, the one-per-root curated set and a provenance index.
The provenance index binds each admission to the exact task, provider response,
prompt, verifier and any rejected parent proposal used for repair. The receipt
binds the train, development and test root manifests. Only train rows enter
the DataGoblin import. Candidate rows carry `training_ready=false`.

The [train-only bundle](https://github.com/MoralityLabAI/LoopedTransformers/blob/a1509cde4e1343df4e17a0f7f39a3d1f8c9dbd13/research/catloop/results/tg01/datagoblin-train.tar.gz) is pinned to the LoopedTransformers results commit.
The [export receipt](tg01-export-receipt.json) records file digests and the
independent intake decision counts.
