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
