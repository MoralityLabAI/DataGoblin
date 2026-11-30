# Private export intake v0.1

This is a conservative candidate extractor for an authorized ChatGPT export. Keep all payloads, output, SQLite indexes, source snapshots, and credentials off public GitHub. Every retained row is private_review_only; admitted_tokens remains zero until independent privacy, rights, quality and dedup review. The heuristic screening misses names, personal narratives, obfuscated secrets, unmarked proprietary material, inline code, unsafe content and hallucinated claims. No upload or source deletion is performed.

Python 3.11+; use an already authenticated Hugging Face session on the authorized machine:

```
python -m pip install huggingface_hub ijson tokenizers
python prune.py --repo AlephFunk/GPTExport --revision main --output /path/outside/git/gpt-export-review-v01 --tokenizer-json /path/to/actual/pretrain/tokenizer.json
```

For a local export, substitute `--source /path/to/conversations.json` or the ZIP/directory. With no tokenizer specified, exact token counts remain null. A source snapshot is pinned to the resolved HF revision. Supported schemas: native mapping/current_node conversation objects and explicit messages lists; JSON array, JSONL, gzip variants, and ZIP members with conversation in the name. Directory and HF auto-discovery is intentionally narrow; review the source tree for omitted layouts or files before claiming full coverage. Unsupported formats need an adapter. Empty or malformed inputs result in an incomplete manifest. A single oversize conversation can exceed the soft shard target. The complete flag covers processed members only, not source-wide completeness. Keep a local ledger of input member names and hashes in addition to the emitted source revision.

The source is traversed along the active conversation branch. Hidden/system/tool turns and non-text content are omitted. Credentials and several personal-data patterns quarantine entire conversations before fenced code stripping. Retained user/assistant turns preserve ordering. Research vocabulary gates the first pass; research-taste gets two or more distinct research-judgment terms. Exact normalized-text hashes plus length-gated 64-bit trigram SimHash (Hamming distance <= 3) catch identical and close documents. This is approximate lexical dedup only. Cross-corpus and semantic dedup still need to run; group related threads/branches prior to train/eval splitting. Long user excerpts receive an additional rights review flag. Training claims remain unverified. Manual review must include private names, project identifiers, sensitive topics, third-party rights and contamination checks. The default shard target is 64 MiB; records preserve both flattened text and messages. Counts omit BOS/EOS and packing overhead. Never train on the review-only output directly.

Test: `python -m unittest -v` (seven synthetic tests). These tests do not exercise HF authorization, ijson streaming, or actual tokenizer counting in the current environment.

## Second pass: inventory and review gate

Use `review_gate.py inventory SOURCE PRIVATE_INVENTORY` before pruning. It hashes each local input file, inventories ZIP members and marks unsupported or explicit-review formats. It does not certify coverage or automatically extract ZIPs. Reconcile the inventory against the source revision and actual processed members before approving anything.

After `prune.py`, run:

    python review_gate.py audit PRIVATE_REVIEW PRIVATE_AUDIT /private/existing-corpus.jsonl

Supply every applicable existing corpus JSONL reference (`text` field), including evaluation holdouts. Audit uses full-document normalized hashes and content-defined sampled 24-word windows to flag repeated passages/prefixes. These are lexical checks; semantic review and reference completeness remain external responsibilities. A candidate with an overlap is blocked from admission; extract a novel, context-complete revised record and re-audit it. The queue includes candidate hashes and flags without conversation text. It remains private. Preserve claims with their evidence status; do not treat past assistant statements as verified results.

Make a private copy of `queue.jsonl` as `decisions.jsonl`. For each candidate set `decision` to `approve` or `reject`. Approval requires all eight checks explicitly true, a reviewer identifier, a shared group ID for related conversations and a `train` or `eval` split. Group IDs must not cross splits. The checks are attestations, not automated proof. Reconcile the tokenizer hash and token counts with the actual training tokenizer before approval.

    python review_gate.py admit PRIVATE_REVIEW PRIVATE_AUDIT decisions.jsonl PRIVATE_RELEASE

Admission verifies shard hashes, candidate count, queue and audit linkage, complete tokenized intake, one decision per candidate, overlap rejection, checks, split consistency and a final credential/fenced-code screen. It produces private lane/split JSONL and a hashed release manifest; no upload. This v0.2 gate does not independently re-tokenize, authenticate reviewer identity, guarantee semantic dedup, verify inventory coverage, or protect against coordinated modification of receipts. Review input files must remain immutable throughout execution. Release files are per lane/split, not yet size-bounded. Keep all generated files outside Git.

Synthetic tests: `python -m unittest -v`. Token counts in gate tests are deliberately fabricated fixtures, never reported as source results.
