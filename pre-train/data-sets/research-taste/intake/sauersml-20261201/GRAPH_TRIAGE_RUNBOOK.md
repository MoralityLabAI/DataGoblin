# Scalable SauersML graph triage

This metadata-only scanner is intended for a local, pinned Git clone. It does not change the training quota or produce tokenized training data.

```sh
node scan-math-graph.js --self-test
node scan-math-graph.js /path/to/group-approximation b4cbab68177c23556f0db49f8a45a431729f6e23 /path/to/sauersml-graph-audit
```

Optional fourth argument: baseline JSONL with normalized_sha256 values computed by the exact same normalization algorithm. Do not pass arbitrary corpus hashes.

Outputs: inventory.jsonl (provenance, graph edges, source status, flags, quarantine reasons, normalized fingerprints, family groups), near-candidates.jsonl (bounded heuristic matches), read-errors.jsonl, summary.json. No document bodies or matched credential values are emitted; metadata may itself be sensitive. Check all output for privacy before sharing; source paths and node IDs are themselves metadata. Run with a local clone holding the specified commit and Node.js 18+.

Policy: prose only; filename and size limits mirror expansion manifest; Git blob SHA independently recomputed. Supported graph fields use a narrow YAML subset. Unsupported syntax, duplicate IDs, missing dependencies, and propagated review holds require adjudication. The scanner clusters target/refutation/invalidation families and exact or candidate near-duplicates for leakage review; requires edges remain distinct. Source status is a heuristic and does not establish mathematical truth. High-frequency similarity buckets and truncated near-pair output are counted. Candidate counters are allocated per document and released after its scan to bound pair-map memory (at most 24*95 candidate neighbors before dedup). All outputs are review-only. Exact model-tokenizer accounting, legal review, manual semantic review, full-corpus dedup and split assignment are separate gates.

Fixture receipt: 12 core checks passed on 11 synthetic records in the tool runtime; Node Git streaming wrapper and real full-source scan have not run here. The scanner is a handoff for a local runner, not a completed 38k-document audit.

Memory patch fixture: 100 synthetic rows, one overfull signature bucket, one remaining near-duplicate pair; all overfull rows flagged. Passed in tool runtime. The complete Node CLI remains unexecuted.
