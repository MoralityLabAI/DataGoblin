# ML-RT-01 / ML-RT-02 — MoralityLabAI research taste intake

2026-12-01. Non-destructive corpus staging; source repositories are unchanged.

## Intake receipts

| Item | Count |
| --- | ---: |
| Accessible repositories | 36 |
| Complete pinned public repository tree inventories | 32 |
| Additional complete recent research PR heads | 12 |
| Path-filtered documents in pinned base trees | 4,494 |
| Exact duplicate base paths | 287 |
| Unique base Git blobs | 4,207 |
| Novel PR-head blobs | 83 |
| Combined unique blobs | 4,290 |
| License, upstream, version and session-artifact holds | 172 |
| Content-screen queue | 4,118 |
| Queue bytes (raw source, before content filtering) | 30,162,497 |
| Source-bound editorial decision cards | 37 |
| Card experiment families | 32 |
| Card prompt/response/lesson characters | 25,339 |
| Automatically scrubbed source prose review candidates | 9 |
| Extracted prose characters | 10,396 |
| Total staged text records | 46 |
| Approved pretraining tokens | 0 |

Four private repositories remain excluded. Keyword-discovery queues are preserved as historical intake evidence. Full pinned-tree inventory is complete for the public repositories; the additional twelve PR heads are a selective history pass, not complete branch history.

## Manifest and queues

- `manifest.json`: current authoritative machine-readable inventory, queue references, source dispositions, pilot receipts.
- `tree_intake/receipt_000.json` through `receipt_003.json`: complete pinned base tree accounting.
- `tree_intake/canonical_*.jsonl`: exact blob-deduplicated base metadata; `duplicate_aliases.jsonl` preserves alternate source paths.
- `tree_intake/pr_heads_*.jsonl`: novel blobs from twelve pinned PR heads.
- `tree_intake/screen_queue_*.jsonl`: five active metadata-screening queues.
- `tree_intake/policy_holds.jsonl`: excluded or provenance-held pointers with reasons.
- `tree_intake/license_screen.json`: eight distinct root licenses read; fourteen repositories have root-license evidence. Eighteen require original-rightsholder and per-file provenance review. AI_Diplomacy is excluded from extraction because of explicit AI/ML dataset restrictions; VPD and param-decomp remain upstream provenance holds.
- `shards/decision_cards_*.jsonl`: source-bound editorial questions, responses, research lessons. Later shards add tempting incorrect decisions and EvalMath-style rejection rationales.
- `shards/research_prose_000.jsonl`: selected research paragraphs from permissive-root sources with preserved license notices in `licenses/`.

## Pruning and admission policy

Prefer original hypotheses, protocols, failed experiments, counterexamples, decision revisions, mathematically valid reductions, matched controls, bounded claims, verification, resource allocation and independently checked results. Preserve the original verdict and distinguish exploratory, retrospective, registered, synthetic and learned-model evidence.

Exclude code from the research-taste text lane, secrets and personal information, raw session and tool logs, instruction files, chat exports, raw or sealed benchmark items, answer keys, hidden evaluator details, third-party mirrors, checkpoints and routine implementation chatter. Keep licenses, attribution and provenance. Public visibility alone is insufficient proof of redistribution or training rights. Apply source dispositions to all derivatives, including older decision cards; no VPD or param-decomp derivative may be released until upstream rights and origin are resolved.

The 37 cards are editorial candidates, not independently reviewed labels. The nine prose records are automatically selected paragraphs, not manually verified clean documents. One attempted prose source failed its exact-blob read check and was excluded. Never treat a metadata path, root license, source excerpt or scrub score as automatic training approval.

## Local metadata screening

Python 3.9+ and Git. Supply existing public clones named by repository basename. Run from any directory:

    python research/research_taste/ml_rt01/prune_candidates.py --root /path/to/MoralityLabAI --out ml_rt02_screened.jsonl

Optional: `--seed-hashes prior_normalized_hashes.jsonl`. The runner uses the manifest's five active queues. It reads immutable Git objects, verifies the recorded blob identity, caps sizes, checks common secret patterns, skips restricted and upstream-held repositories before reading, emits metadata and hashes, and detects normalized exact duplicates. It does not export raw prose or approve training rows. Origin matching is an integrity check, not proof of ownership.

Exact committed runner blob `49d4a8f7ada67926c8d891fbafe8d6551778abc5` passed local synthetic Git fixtures: sixteen original rows plus three added policy rows. Read-back validation passed for the 4,118 unique queue blobs and all 46 staged packet IDs. Real-corpus execution was blocked because this runtime cannot resolve github.com and has no mounted source clones. Connector-native reads and tree scans succeeded.

## Remaining admission gates

1. Run the full content screen and verify every source blob, per-file rights, nested notices, personal data and benchmark leakage. Preserve rejection receipts.
2. Deduplicate semantically against the entire DataGoblin corpus, including earlier imported repos and PR variants. Maintain shared program and experiment-family groups across cards and prose; reserve genuinely fresh sealed families for evaluation.
3. Independently audit the research annotations and prose. Use evidence scope, original success gate, comparator adequacy, measurement cost, possible confounding and next falsifiable experiment as review dimensions.
4. Count actual nonpadding tokens with the Baby Goblin pretraining tokenizer. The byte and character counts above are not tokenizer counts.
5. Emit final content-addressed shards only for explicitly approved records; keep review candidates out of training until all gates pass.


## ML-RT-03 connector-native wave 01

8 documents attempted; 8 exact Git blobs verified by independent SHA-1 recomputation and byte check; 6 new review-only prose records (5400 characters). See `tree_intake/connector_wave_01_receipt.json` and `shards/research_prose_001.jsonl`. The targeted pilot bypasses clone DNS through connector reads. Per-file rights, scientific review, contamination audit, full cross-corpus deduplication and exact token counts remain pending.

### Wave 01 editorial review

All six source reports read in full; 5 prose candidates trimmed and retained, 5 new source-grounded research cards staged, one evaluator excerpt quarantined and its generalized card held by exposed family. Baseline plus this wave: 56 active records, 42060 characters. Concurrent content_screen_03 candidates are excluded from these counts pending overlap reconciliation. Same-assistant editorial review only, all admission remains false.
