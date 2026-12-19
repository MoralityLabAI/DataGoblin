# HOL-01 through HOL-04: authenticated runner handoff

## What is ready

- HOL-01: 8 basic mechanics; 512 training examples committed in its pilot.
- HOL-234 v1: 16 constructive/advanced families, 3 difficulty tiers; 768 training examples committed. Its 12,288-row scale run detected topology saturation in two low-tier cells.
- HOL-234 v2: randomized topology size and density, maximum one row per exact family-specific structural signature. 24,576 training rows, 768 dev, 768 test generated; 126,482 assertions passed; 16,145,566 training text characters and 1,871,736 whitespace-delimited words. Read the pinned scale receipt. This full run was generated in memory, not published. Exact Aleph tokens remain unmeasured.
- Design theory: DESIGN_RESEARCH.md and the HOL-01 research note contain original conceptual extensions with worked examples.
- CLI wrappers executed with virtual filesystem/process shims and passed serialization, word counting, deterministic replay, and opt-in eval export checks. Real Node filesystem smoke is still required.

## Minimal CPU-only materialization

Run from the root of PR #208 checkout, with Node 18+ and a private output directory outside the checkout.

    node pre-train/data-sets/game-design/hol-01/generate.mjs --per-family 64 --eval-per-family 8 --seed 20261130 --out ../hol01-run --include-eval
    node pre-train/data-sets/game-design/hol-234/generate-v2.mjs --per-cell 512 --eval-per-cell 16 --seed 20261201 --out ../hol234-run --include-eval

Use only train-*.jsonl and the original HOL research notes for admission. Never concatenate scale runs or old pilot copies automatically: different quotas affect the RNG stream and related roots can recur. Keep all dev/test outputs in exclusion custody, not in training uploads. Public deterministic split diagnostics are not sealed benchmarks.

## Native tokenization and admission

Reuse the actual Aleph intake scripts and frozen SmolLM2 tokenizer; verify SHA-256 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c against the tokenizer file. No model weights or teacher inference needed.

Map each candidate to the existing intake schema using its text field as the sole text payload. Preserve root_id, shape_id, family, stage, difficulty, provenance, original-synthetic rights, and exact-check verification status in metadata. Treat original essays as unverified authored research analysis rather than exact-computationally-verified rows. Do not double-serialize answers into the training payload.

Load full train and eval custody for all previous releases, including the nine next450m shards, the new game-design intake, other newly prepared releases, and the HOL generated dev/test roots. Apply the native exact-key, lineage, root cap and sampled-window policies; do not replace them with an incompatible document hash. Also dedup HOL shape IDs across batches; the local structural signatures are not semantic or graph-isomorphism canonical. Record near-duplicate rejection rates per family and tier. Stop generating more numeric variants if novelty or admission collapses. Confirm no reserved roots in the resulting train payload.

Measure raw/unique/admitted Aleph token counts. Publish admitted original synthetic rows only, in standalone JSONL shards <=100,000,000 bytes. Suggested new HF dataset: AlephFunk/aleph-hol-design-v1. Use existing authenticated Hub session, pin revision, verify uploaded shard hashes and count rows/positions. Keep third-party source text and credentials out of the upload.

The previous 26M-token target is a planning ceiling. Neither the target nor the generated character counts are new scheduled training positions. Further expansion requires new structural motifs, not just more seeds. Preserve the immutable release ledger; do not repack or train.

Write one final receipt with measured per-family counts, rejected reasons, shard SHA-256s, Hub revision and link, commit/PR, and blockers. Validate then merge PR #208 if approved by repo policy. No paid inference or GPU.
