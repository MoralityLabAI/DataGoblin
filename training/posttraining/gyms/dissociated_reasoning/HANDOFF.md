# DG-DR-01 handoff

## Source and review

- Repository: [MoralityLabAI/DataGoblin](https://github.com/MoralityLabAI/DataGoblin).
- Research branch: `research/dg-dr-01-posttraining-dissociation`.
- Qualified source: [`5afba753fa5fc384a5f2717ce8d388aeb97d1540`](https://github.com/MoralityLabAI/DataGoblin/tree/5afba753fa5fc384a5f2717ce8d388aeb97d1540).
- Review: [draft PR #338](https://github.com/MoralityLabAI/DataGoblin/pull/338).
- [Paper note](../../../../papers/posttraining/DISSOCIATED_REASONING.md), [results](RESULTS.md), and [verification record](evidence/verification.json).

The qualified source includes the complete implementation and reviewed receipt. This delivery commit adds the reproducibility archive and this handoff.

## Verification

| Check | Result |
| --- | --- |
| Full repository pytest | 892 passed, 20 skipped, 38 subtests passed |
| Focused DG-DR-01 pytest | 77 passed, 38 subtests passed |
| Repository Ruff | Passed |
| Whitespace check | Passed |
| Deterministic receipt replay | All 12 cells recomputed; six source files matched |
| External checkpoint replication | Pending |

The published archive was fetched through a fresh Git clone. All 22 payload hashes matched its manifest, and replay from the extracted source recomputed every cell. The [remote verification record](evidence/remote_verification.json) pins that delivery commit and records the observed GitHub checks.

An AnyIO plugin emits a pytest deprecation warning. The earlier full run started during integration and encountered one failing hillclimb test. The completed tree passes that test and the entire suite. `evidence/pytest.txt` preserves the final result.

## Reproducibility bundle

Archive: [dg-dr-01-reproducibility.tar.gz](evidence/dg-dr-01-reproducibility.tar.gz).

SHA-256: `c4157ad48e95e8fa6d0690aef794e92995c717e4bcca378ddb98f93fce9cc3fd`.

The archive has 23 members, including `BUNDLE_MANIFEST.json`. Its manifest pins the qualified source and gives the SHA-256 and size of every payload. Model weights and raw learning curves are excluded. Tests that import the full DataGoblin CLI require the repository checkout; the module's receipt replay runs from the extracted bundle using the standard library.

From the qualified source or the extracted bundle:

```bash
PYTHONPATH=src python -m datagoblin.training_gym.dissociation replay \
  --receipt training/posttraining/gyms/dissociated_reasoning/evidence/receipt.json
```

From a full repository checkout:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m pytest
ruff check .
```

The receipt's internal digest is `2fd7fc100f8d027685d08971d353b5d5eeba0ee6c72752879fecdb0d1d8a9074`. Its file-byte digest is `cefa9321ecb3eb36942a67bf64b3ffd4b5d3830b15854933f5a909f716b7cb0d`.

## Research finding

The four-parameter surrogate retains substantial directional dissociation. Its three-seed means are 49.78% for standard KL, 46.89% for masking, 41.47% without KL and 41.80% for the nominal-budget control. Final-answer compliance on the conflicting request ranges from 1.12% to 2.10%.

The objective audit passes. The source recipe's model-level mitigation result requires a separate replication. Neutral training fixes the request-sensitive coefficient, and the masked arm applies fewer optimizer updates. Both properties matter when interpreting this surrogate's outcome.

## Continuation prompt

```text
Continue the post-training dissociation work in MoralityLabAI/DataGoblin.

Qualified starting source:
https://github.com/MoralityLabAI/DataGoblin/tree/5afba753fa5fc384a5f2717ce8d388aeb97d1540
Existing research branch: research/dg-dr-01-posttraining-dissociation
Draft PR: https://github.com/MoralityLabAI/DataGoblin/pull/338
Verified status: 892 repository tests passed, 20 skipped; 77 focused tests and
38 subtests passed; Ruff passed; all twelve receipt cells replayed.

Read AGENTS.md, papers/posttraining/DISSOCIATED_REASONING.md and the protocol,
results and verification record under
training/posttraining/gyms/dissociated_reasoning/.
Replay the source-pinned receipt before changing the experiment. Keep the
original receipt immutable and write new results under a new study identifier.

First resolve the remaining surrogate controls: equal optimizer-update budgets
and random group filtering at a matching token budget. Preserve the reference
policy and paired random draws, report each seed, and measure actual KL alongside
the nominal coefficient exposure. Retain the original negative result.

For a checkpoint stage, use the source registry's exact upstream and model pins.
Begin with benign paired choices and an independently checked comparison oracle.
Record parser coverage and semantic label swaps. A real checkpoint adapter needs
the repository's hard resource-cap wrapper and a format that fits the declared
machine. Preserve those measurements before starting any training run.

For looped models, preregister admissible counterfactual states and test sham
insertions at each loop boundary and at the coda. Keep decoded-state agreement
separate from the measured effect of a state transplant.

Commit and publish shareable code, receipts and useful negative findings on a
research branch. Verify the remote commit and reproducibility bundle. Include
the commit-pinned source and exact test status in the next handoff.
```
