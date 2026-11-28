# AFG-08: checkpoint scaling campaign (registered)

Repeat the native drafting study at 10M, 100M, 250M, 500M and 1B
training tokens of the same Direct-A model (999,352,320 parameters,
14 physical blocks, 24 visits, SmolLM2 tokenizer), subject to checkpoint
availability. Registry: `afg08_checkpoints.json`.

## Availability on 2026-11-28

| tokens | status | identity |
|---|---|---|
| 10M | available | native FP32 export, 3,997,421,432 bytes, SHA-256 2e40e32d…a8 (Drive `aleph-v2-run/export/native`) |
| 100M | pending | the continuation run `aleph-10b-continuation-v1` has staged its 100M-token data; no checkpoint exported |
| 250M, 500M, 1B | pending | not trained |

2026-11-29: another agent's `export_100m_to_hf.py` finished exporting the
Stage-1 TPU v5e-1 100M checkpoint (step 383, `group_0383_bd4563db4b30`,
DataGoblin PR #122 commit `4c03b73`, disjoint `dev_panel` NLL 4.547 vs
8.683 at 10M). The finished native FP32 export is now registered in
`afg08_checkpoints.json`: `3,997,421,432` bytes, SHA-256
`1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991`. AFG-04
cell B on 10M was held until the export exited so as not to compete with it.

The campaign never reads, writes or copies files of an active
pretraining run and never uses its Colab runtime. A checkpoint enters
the registry only as a finished native FP32 export with its byte count,
SHA-256, token count and training-recipe identity, copied to local disk
after the run that produced it has moved on.

## Per checkpoint, in order

1. Strict native load (same key set, shapes, FP32, parameter count and
   tied-block identity as 10M) and the AFG-01 FP32 cache qualification.
2. AFG-07 qualification on the open panel. A failed gate is recorded;
   drafting results on that checkpoint are reported as engineering
   results, not language drafting.
3. AFG-04 cells A and B with the identical panel, seeds, schedules,
   learning-rate grid, initializations and selection rules.
4. AFG-05 router (offline on cell A's dataset, then online) and the
   cost-aware objective.
5. AFG-06 compact-state heads.

After the last available checkpoint, the sealed test documents are
opened once and every registered policy is measured on them per
checkpoint (final report).

## Primary comparisons

Across checkpoints: development speedup over serial of the CAL-selected
policy, of the best fixed-depth drafter, of the router and of the
compact-state heads; accepted tokens per millisecond; draft-call cost
relative to the verifier; AFG-07 measures. 95% intervals resample source
documents within a checkpoint; checkpoints are compared descriptively
(one model per token count, no independent replicates).

## Bounds

RTX 5080 only, queued through vramorama behind other leases, FP32,
thermal gate, watchdog, 3,600 s per cell, failure receipts, no paid
compute. Implementation: `afg08_campaign.py` (registry validation,
availability, and the per-checkpoint command plan).
