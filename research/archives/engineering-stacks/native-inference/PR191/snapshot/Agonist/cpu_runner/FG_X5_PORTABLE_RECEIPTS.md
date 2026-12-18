# FG-X5 portable host receipts

Pinned integrated runtime: 1ec860032c5f956f064a29f7fa0d6bfe8d52e9e2 (#185).
The integrated fixture passed 10/10 CI and 222/222 held cells; the
independent audit also accepted the upstream 144/144-cell fixture.
The current hosted real checkpoint access is blocked (HTTP 401).
No real-weight throughput or deployment promotion is claimed.

For a local run with authorized source or verified packed weights, use
FG_X5_10_OPERATOR.md and --frontier-study. Retain the resource watchdog,
pinned tokenizer, immutable model identities and separate fit/cal/test
panel. Run the smoke preset before spending time on full qualification.

Export the small, structured receipt set after the operation finishes:

    python -m Agonist.cpu_runner.fg_x5_receipt_bundle export runs/fg-x5-real-smoke fg-x5-real-smoke-receipt.zip
    python -m Agonist.cpu_runner.fg_x5_receipt_bundle verify fg-x5-real-smoke-receipt.zip

The exporter uses a fixed file inventory, excludes model weights, packed
caches, binaries, logs and the Markdown report, and strips the known
local-path and free-text diagnostic fields. Original file hashes and
canonical exported hashes are listed separately. A missing or truncated
receipt is explicit; the affected job cannot be reported as complete
by the exporter. The resulting ZIP is reproducible for identical input.
File-count/manifest integrity is not cryptographic authentication,
nor does it establish measurement correctness or speedup. Run the
independent receipt audit on the extracted structured receipts.

Panel token IDs and hashes, checkpoint and commit identifiers, model
labels, resource metadata and measured timings remain in the bundle.
Review these before sharing. Redaction covers the known receipt schema,
not arbitrary injected fields or a general-purpose secret scanner.
The exporter performs no upload or source modification.

Validation used the actual successful integrated and upstream artifacts:
https://github.com/MoralityLabAI/DataGoblin/actions/runs/46326249718/artifacts/15336516241
https://github.com/MoralityLabAI/DataGoblin/actions/runs/46325244837/artifacts/15335324162
Both retained all 222 and 144 held cells, respectively, under the
independent receipt audit. The failed startup artifact produced an
explicitly incomplete bundle. Four local export tests and the ten
existing independent auditor tests passed. The new CI job uses no
Torch, Rust, model downloads, GPU, or paid inference.
