# Aleph AI research corpus

Corpus acquisition only. No additional gyms are generated. The first pass targets at most 314M measured candidate positions before cross-source dedup: 8 x 35M full-paper positions, 4 x 6M research repository/ gym documentation positions and 10M site positions. These caps are neither yield estimates nor training credit.

* The 197 curated repository seeds are combined with the earlier 49 and 215 seed registries, deduplicated by repository name and partitioned into four workers. Resolve Git HEAD, fetch pinned bounded archives, check root license and nested notices, strip fenced code, preserve source attribution, hold eval/test/answer/gold/static-task paths. Existing registry members can yield previously unseen docs only; the reducer checks prior canonical identities and hashes. A software license does not necessarily cover documentation or embedded third-party material.
* Common Pile filtered arXiv full-text: eight compressed members, immutable dataset revision and LFS SHA-256 pins, per-row author and declared CC BY/CC0 gate, topical filtering and actual frozen-tokenizer counts. Full papers are a separate representation from the prior abstracts; require passage-overlap/representation reconciliation. The more recent t14n arXiv corpus is discovery-only until its license/category join is audited.
* Distill, Gwern and Onur Solmaz: audit explicit site policy, authorship and source digests; hold unlicensed pages, quotes and disclosed AI-assisted Solmaz posts. Additional independent-site seeds are discovery/rights-review only.
* The reducer validates the SHA-256 of all first-tranche manifests, compares exact roots and digest fields, checks later selected-file and selected-paper manifests present on this branch, and screens the new candidates with content-defined 13-word bottom-96 shingle similarity (threshold .78, minimum 16 shared). This is approximate document-level near-duplicate screening, not complete passage or semantic deduplication. Prior manifests lack shingle sketches. Private history, evaluation payloads, later sibling PRs and earlier abstract/full-text overlap remain admission gates.
* CI persists candidate pointers and receipts in bounded regular Git shards. Local replay retrieves pinned sources, verifies text SHA-256 and frozen token counts, and writes 20M-position review shards. Web snapshots may change; replay fails closed on source changes. For a reproducible local acquisition with mutable site content, retain private payloads using the worker option and materialize selected rows using the reducer. No source code execution, paid inference, training or schedule changes.

After the reconciled index is committed, run from the repository root:

```sh
python -m pip install 'tokenizers==0.22.2' 'huggingface_hub==0.36.0' numpy pyarrow zstandard beautifulsoup4
python pre-train/data-sets/next-1150m/replay_ai_research_corpus.py --index-dir pre-train/data-sets/next-1150m/ai-research-corpus-index --out /private/aleph-ai-research-review
```

The receipt must show exact replay parity. Keep review payloads separate from the training release; apply the private admission gate and preserve attribution. Do not add the candidate cap to the pretrain ledger.
