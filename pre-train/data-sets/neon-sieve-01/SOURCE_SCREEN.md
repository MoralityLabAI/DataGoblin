# NEON-SIEVE-01A: source-screen receipt, 2026-12-08

## Source-card observations (no document downloads)

| Family | Public card | First target | Constraint |
|---|---|---|---|
| Common Pile | https://huggingface.co/datasets/common-pile/python_enhancement_proposals_filtered | All 655 advertised filtered PEP rows | Source-level public domain claim does not replace record review; verify provenance |
| Nemotron CC-Code | https://huggingface.co/datasets/nvidia/Nemotron-CC-Code-v1 | Technical passages with source WARC IDs | Phi-4 processed, not organic code; no quality-3 config assumed |
| FinePhrase | https://huggingface.co/datasets/HuggingFaceFW/finephrase | Original plus completed tutorial/table/math/FAQ derivatives | Group by original WARC/document ID; separate synthetic from organic |
| Dolmino | https://huggingface.co/datasets/allenai/dolma3_dolmino_pool | Math Meta-Reasoning (1.05B), Code Meta-Reasoning (1.27B), Program-Verifiable (438M) | Resolve actual shard paths and component terms before use |
| Longmino | https://huggingface.co/datasets/allenai/dolma3_longmino_pool | Original LC-s2pdf 8–16k and 16–32k (144B and 115B published tokens) | Dataset viewer reports Arrow type mismatch; use native shard reader with explicit normalization |
| Nemotron CC-Math | https://huggingface.co/datasets/nvidia/Nemotron-CC-Math-v1 | 4plus and 3; 4plus_MIND separate | NVIDIA Open Data License and Phi-4 downstream terms require review |

Published token counts are source estimates. No immutable revision, actual shard inventory, document yield, or Aleph token count was recovered. DNS for huggingface.co and github.com failed in the execution container (temporary failure in name resolution). Web-readable dataset cards were inspected separately. No raw documents were acquired or admitted. All six source families remain candidates. No bulk collection or model training occurred.

## Offline tool

census.py consumes an already normalized, finite local JSONL inventory, one source/stratum per invocation. Each record requires string fields source, revision (40 lowercase hex), id, root, text, rights_status, custody. Use one consistent record per source/revision/id; conflicting duplicate identities must be reconciled upstream. The current sampler retains the first occurrence of each eligible ID and assumes duplicate IDs are identical. Its selection is order-independent for unique IDs. Only review-cleared train records enter the sample. Pre-review acquisition and actual rights/root verification are external to the tool; it trusts supplied labels. The lexical signal score is a screening proxy, not the evidence-span human rubric. It is length-sensitive. Exact duplicate text is counted once within the sample only; cross-source and near-duplicate detection still require the existing custody workflow.

Run after freezing seed and local source inventory and clearing relevant records:

```sh
cd pre-train/data-sets/neon-sieve-01
python -m pytest -q test_census.py
python census.py --input /private/reviewed-peps.jsonl --out /private/pep-census.json --seed <frozen-seed> --limit 655 --tokenizer /private/tokenizer.json --tokenizer-sha256 <verified-aleph-tokenizer-hash>
```

The tokenizer hash in next-1150m/campaign.json is 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c; verify the actual file. No tokenizer supplied means token count is null. Output is aggregate only, exclusive-create; no raw text or evaluation labels are emitted. Input inventory size and memory are operator-bounded (the ID set scales with inventory size; the heap is capped at 2,000 documents, up to 262,144 characters each). Long documents exceeding the cap are counted as oversize. No claim of representative global dataset sampling; acquisition needs a frozen shard sample first.

Targeted fixture tests in isolated scratch directory: 4 passed. Local Git blob IDs: census.py 42e0c47f4b539d9464eb8d361f2ef455ed8c13b4; test_census.py 9299ff2058f1cd8cdf1fb65de5f0a543731b00f9. Full checkout, repository pytest and Ruff unavailable locally (DNS failure; Ruff absent). Next gate: source pinning, manifest freeze, native acquisition on the operator host; 655 PEPs before large-source sampling. Review evidence spans independently; do not promote on lexical scores.

No changes to the scheduled training corpus.
