# Private export intake v0.5

This is a conservative candidate extractor for an authorized ChatGPT export. Keep all payloads, output, SQLite indexes, source snapshots, and credentials off public GitHub. Every retained row is private_review_only; admitted_tokens remains zero until independent privacy, rights, quality and dedup review. The heuristic screening misses names, personal narratives, obfuscated secrets, unmarked proprietary material, inline code, unsafe content and hallucinated claims. No upload or source deletion is performed.

Python 3.11+; use an already authenticated Hugging Face session on the authorized machine:

```
python -m pip install huggingface_hub ijson tokenizers
python prune.py --repo OWNER/PRIVATE_EXPORT --revision main --output /path/outside/git/gpt-export-review-v01 --tokenizer-json /path/to/actual/pretrain/tokenizer.json
```

For a local export, substitute `--source /path/to/conversations.json` or the ZIP/directory. With no tokenizer specified, exact token counts remain null. A source snapshot is pinned to the resolved HF revision. Supported schemas: native mapping/current_node conversation objects and explicit messages lists; JSON array, JSONL, gzip variants, and ZIP members with conversation in the name. Directory and HF auto-discovery is intentionally narrow; review the source tree for omitted layouts or files before claiming full coverage. Unsupported formats need an adapter. Empty or malformed inputs result in an incomplete manifest. A single oversize conversation can exceed the soft shard target. The complete flag covers processed members only, not source-wide completeness. Keep a local ledger of input member names and hashes in addition to the emitted source revision.

The source is traversed along the active conversation branch. Hidden/system/tool turns and non-text content are omitted. Credentials and several personal-data patterns quarantine entire conversations before fenced code stripping. Retained user/assistant turns preserve ordering. Research vocabulary gates the first pass; research-taste gets two or more distinct research-judgment terms. Exact normalized-text hashes remove duplicates; length-gated 64-bit trigram SimHash (Hamming distance <= 3) flags close documents for review. This is approximate lexical dedup only. Cross-corpus and semantic dedup still need to run; group related threads/branches prior to train/eval splitting. Long user excerpts receive an additional rights review flag. Training claims remain unverified. Manual review must include private names, project identifiers, sensitive topics, third-party rights and contamination checks. The default shard target is 64 MiB; records preserve both flattened text and messages. Counts omit BOS/EOS and packing overhead. Never train on the review-only output directly.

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

## Third pass: similarity and strict admission

**Regenerate old v0.1/v0.2 candidate manifests.** Exact IDs now preserve case, line structure, and Unicode mathematical notation (NFC plus newline normalization). Privacy screening still uses a compatibility-normalized copy. Only exact duplicates are dropped automatically; lexical near-duplicates enter review with `near_duplicate_review`.

Run the local lexical audit from v0.2, then the segmented similarity audit against the same complete set of reference files. Install numpy, scikit-learn and sentence-transformers in the authorized environment and provision a vetted local encoder with at least 512-token context. No remote inference is needed.

    python semantic_audit.py PRIVATE_REVIEW PRIVATE_SEMANTIC /private/existing-corpus.jsonl --model-dir /private/models/encoder

The audit compares normalized embeddings for overlapping 80-word windows at stride 60. Defaults: cosine threshold .90, 100,000 total segments, 50 million candidate-by-all segment pairs. It fails before creating a receipt when a configured budget is exceeded; it is an exact cosine reference implementation, not a scalable ANN implementation. High similarity and numerical differences are review hints. Different windows can contain different numbers without contradicting each other. Keep distinct methods, context and results. The encoder is local-only; its files are hashed and the script refuses over-context segments. A `--lexical-baseline` mode uses character n-gram hashing and can test the pipeline without a model. Lexical and synthetic scores are ineligible for strict admission.

For each approved candidate, add `semantic_matches` to its v0.2 decision row, with one item per matched document: `kind`, `other_id`, `outcome` (`distinct_result`, `distinct_context`, or `distinct_method`), and a nonempty `reason`. Reject duplicates or revise them and re-audit. Approved matching candidates must share a group and split. All eight human checks from v0.2 remain necessary.

    python admit_strict.py PRIVATE_REVIEW PRIVATE_AUDIT PRIVATE_SEMANTIC decisions.jsonl /private/tokenizer.json PRIVATE_RELEASE

Strict admission checks the two audits cover the same reference hashes and row counts, binds the semantic queue and receipt to the review manifest, requires match adjudications, and independently re-encodes every candidate with the specified tokenizer before calling the existing admission gate. The v0.2 command is retained for compatibility; only releases with `strict_admission.json` should be queued under v0.3. The receipts are local integrity checks, not cryptographically authenticated attestations. Keep inputs immutable; inspect source inventory, reference coverage, all privacy/rights risks, eval contamination and actual tokenizer identity separately. No automatic upload.

Tests: `python -m unittest -v` (26 synthetic tests passed, including a real local lexical baseline). Sentence-transformer model execution and real tokenizer parity were not tested here; fixture receipts exercise gate behavior only. Thresholds and window sizes are initial defaults, not calibrated against source data. Corpus-scale indexed search, independent recall measurement and authenticated source execution remain pending.

## Fourth pass: corpus-scale triage and evaluation guard (v0.4)

The approximate index is a separate private **review-only** route. It stores normalized float32 vectors on disk and random-hyperplane LSH buckets in SQLite. Input text is streamed in batches; metadata contains document hashes, offsets and hashes of numerical signatures. Vectors, fingerprints and all receipts remain sensitive private artifacts. Local encoder inference requires the same local model as v0.3.

    python indexed_audit.py PRIVATE_REVIEW PRIVATE_INDEX /private/existing-corpus.jsonl /private/eval.jsonl --model-dir /private/models/encoder

Default: 12 tables, 12 bits/table, Hamming-radius-one probes, exact cosine reranking of bucket candidates, threshold .90, 80-word windows and stride 60, 2M indexed segments and a 20k neighbor cap per query. Exceeding the cap aborts without a completed receipt. A seeded sample of up to 128 candidate segments is compared exhaustively to all indexed segments; missed sample hits enter the queue. Sampled pair recall is descriptive, null when the exact sample has no positives, and is not a global guarantee. The audit records separate reranking and exhaustive sample comparison counts. Approximate receipts are deliberately ineligible for strict admission. For large corpora, use triage to identify reviewable candidates, regenerate a bounded candidate set, and run exact audits with complete reference coverage. Do not silently omit a reference shard to meet a compute budget. Index disk/RAM and wall-clock use still need real-corpus measurements.

    python calibrate.py --output /private/synthetic_calibration.json

The synthetic fixture contains 4,096 independent 96-dimensional reference vectors and 256 perturbed queries, with designed similarities .86/.91/.95/.99. At threshold .85, the default index retrieved 255/256 threshold pairs while reranking 50,995/1,114,112 possible pairs (4.58%). A narrower configuration retrieved 123/256; a wider configuration retrieved 256/256 while reranking 20.93%. These measurements are on artificial isotropic vectors, not real sentence-transformer outputs, and exclude the additional exhaustive validation comparisons from the rerank fraction. The text fixture uses actual character n-gram hashing: a changed numeric outcome scored .997549, a method paraphrase .541204. Lexical resemblance alone cannot establish duplicate research claims. `synthetic_calibration.json` contains only fixture metrics.

Evaluation holdout protection is a separate hard guard. Include the designated held-out benchmark texts in both the lexical and exact semantic reference sets, and run:

    python eval_guard.py audit PRIVATE_REVIEW PRIVATE_HOLDOUT /private/eval.jsonl

The guard checks normalized exact document and turn hashes, plus rightmost-minimum fingerprints of 16-word shingles over 16-shingle windows. A shared contiguous normalized run of at least 31 words yields a shared fingerprint, barring hash collision; shorter exact turn or document matches are checked separately. Every candidate shingle is queried against the holdout minimizers. Short embedded snippets and paraphrases may escape this lexical check. Common phrases can create conservative false positives. Above-threshold semantic matches to supplied holdout documents also block the training split. Evaluation reference completeness and semantic quality remain human review responsibilities.

    python eval_guard.py admit PRIVATE_REVIEW PRIVATE_AUDIT PRIVATE_SEMANTIC PRIVATE_HOLDOUT decisions.jsonl /private/tokenizer.json PRIVATE_RELEASE

This invokes v0.3 strict admission only after checking that both audit reference sets contain all supplied holdout files, validating the holdout queue and ID hashes, and rejecting approved training rows with lexical or semantic holdout matches. Only queue releases with `guarded_admission.json` in v0.4. Earlier admission scripts remain for compatibility, not for v0.4 production. These are local receipt checks; they cannot authenticate a malicious reviewer or prove completeness of supplied holdouts.

Local tests: 38/38 synthetic tests, including real lexical encoder calls, sampled exact retrieval, neighbor-cap failure, changed results, holdout overlap, missing reference, and receipt tampering. Actual GPT export rows, tokenizer counts and sentence-transformer execution remain untested in this environment. Source admitted tokens remain zero.

## Fifth pass: complete local inventory and resumable extraction (v0.5)

Use the new planned intake for production. Download an authorized HF snapshot at its exact commit SHA into a dedicated private source directory (a Hugging Face cache snapshot directory is suitable). For example, in an already authenticated Python environment:

```python
from huggingface_hub import HfApi, snapshot_download
repo = 'OWNER/PRIVATE_EXPORT'
revision = HfApi().dataset_info(repo, revision='main').sha
source = snapshot_download(repo, repo_type='dataset', revision=revision)
# Keep these paths and the revision in the private operator ledger.
```

    python planned_intake.py plan PRIVATE_SOURCE PRIVATE_PLAN --revision PINNED_SHA

Inspect `PRIVATE_PLAN/plan.json`. Explicitly set each entry's `decision` to `include` or `exclude` and write a nonempty `reason`. ZIP members and generic filenames are listed; exclude attachments and unrelated files after inspection. The operator must reconcile the downloaded snapshot with the remote repository tree. JSON arrays, JSONL and gzip variants, including ZIP members, use the original conversation adapters. Parquet has an optional `pyarrow` batch adapter; verify the schema before use (the optional dependency was unavailable in the test environment). Other formats need an adapter or an explicit exclusion. No automatic exclusion is considered review. The plan itself is private.

    python planned_intake.py run PRIVATE_SOURCE PRIVATE_PLAN/plan.json PRIVATE_WORKSPACE --tokenizer-json /private/tokenizer.json

The source plan and SHA-256 inventory are checked before and after extraction. Each batch of 64 rows commits candidate payload, dedup index, counts and cursor in one SQLite transaction. Re-running the same command resumes from the committed cursor, reparsing earlier records in the interrupted member; completed members are skipped. An abrupt process death leaves `RUN.lock`; remove it only after confirming the original process is dead. The private workspace stores candidate payloads twice (SQLite and review shards), so reserve disk space and restrict access. Avoid concurrent runs, changes to the source, or workspace tampering; Windows requires filesystem permissions independent of POSIX mode bits. A malformed member halts without publishing a review manifest. Schema errors make the completed review incomplete and ineligible for admission. Correct the input and start a new workspace if the plan changes. A completed `PRIVATE_WORKSPACE/review` is compatible with the lexical, semantic, and evaluation audits above. No raw rejected text is persisted by this runner. Candidate source pointers use private plan entry and row ordinals.

    python planned_release.py verify PRIVATE_SOURCE PRIVATE_PLAN/plan.json PRIVATE_WORKSPACE/review

After the existing review/audit stages, use the source-bound gate:

    python planned_release.py admit PRIVATE_SOURCE PRIVATE_PLAN/plan.json PRIVATE_WORKSPACE/review PRIVATE_AUDIT PRIVATE_SEMANTIC PRIVATE_HOLDOUT decisions.jsonl /private/tokenizer.json PRIVATE_RELEASE

Only queue v0.5 releases containing `planned_admission.json` and all underlying guarded receipts. The extra gate rehashes the source and plan, reconciles dispositions, counts and candidate source pointers. It does not independently rerun the extraction or authenticate reviewers; it is a local integrity check, not evidence against a coordinated forgery. Exclusion reasons require independent review. No source token counts, real encoder results, actual tokenizer verification, HF authorization or Parquet/ijson large-array performance have been established here. No source material is admitted automatically.

Tests: 50/50 synthetic tests, including interruption/resume parity, source mutation, generic filenames, nested compressed ZIP members, unsupported dispositions, malformed input and tampered provenance. Default batch size is provisional; resume replays the interrupted member and the database adds write amplification.

## Sixth pass: bounded standard-library ingestion and compressed checkpoints (v0.6)

The planned intake now reads UTF-8 JSON arrays incrementally using `stream_records.py`, without an `ijson` dependency or whole-file read. The JSONL adapter also applies the per-record bound. Malformed separators, trailing content, nonstandard JSON constants, invalid UTF-8, and oversized records abort extraction. The default limit is 64 Mi decoded characters **per record**, not a total member size or a RAM guarantee. Change it deliberately with `--max-chars`; this option applies to JSON/JSONL (including gzip/ZIP streams), not to the optional Parquet adapter. A large record still requires memory to decode and process. Parquet remains optional and untested in this environment. The legacy `prune.py` runner retains its old parser; production should use `planned_intake.py`.

    python planned_intake.py run PRIVATE_SOURCE PRIVATE_PLAN/plan.json PRIVATE_WORKSPACE_V06 --tokenizer-json /private/tokenizer.json --codec zlib

Zlib level 3 compresses the transactional SQLite candidate payloads by default. Dedup indexes and final review JSONL remain uncompressed. Compression does not encrypt data. A v0.5 plan can be reused unchanged after source hash validation, but **use a fresh v0.6 workspace**. The resume binding now includes parser version, maximum record characters and storage codec, so a v0.5 checkpoint or a checkpoint created using different settings cannot be silently resumed. Use `--codec plain` for uncompressed diagnostic runs. The final review manifest, shard hashes and source coverage are identical across codec choices on the synthetic fixture, including interrupted and resumed runs.

    python benchmark_streaming.py --output /private/synthetic_streaming_benchmark.json

On a synthetic 82,070,001-byte array of 10,000 repetitive records, the standard-library parser read all rows. A separate 2,048-conversation fixture retained 1,281 private review candidates; the compressed workspace was 4,851,910 bytes versus 8,796,358 bytes uncompressed (44.84% less total workspace, 64.54% less SQLite storage). Timings and peak process memory in `synthetic_streaming_benchmark.json` describe a single local run without tokenization. Source distributions, lengths, disk utilization and memory will differ. No real GPTExport rows, Parquet parser execution, tokenizer counts or embedding inference have been obtained here. The authenticated snapshot inventory and human review are still required; source admission remains zero.

Tests: 57 synthetic tests pass (including Unicode and escape sequences across small chunks, malformed and truncated arrays, JSONL bounds, randomized decoder parity, codec/resume parity and incompatible checkpoint rejection). Run `python -m unittest -v`. The parser benchmark measures parsing only, separately from the full intake benchmark.
