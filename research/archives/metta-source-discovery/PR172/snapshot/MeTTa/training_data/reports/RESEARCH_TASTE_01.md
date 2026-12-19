# MeTTa ResearchTaste-01: discovery ranking and source probe
2026-11-29

## Executed work

All 28 pinned discovery manifests were read and their 10,369 paths classified, covering 698,009,099 indexed bytes (gross). The preceding exact Git-blob-deduplicated census reports 692,996,326 bytes; the new classification sums path occurrences and must not be mistaken for unique corpus bytes or tokens.

| Review lane | Indexed bytes | Paths |
| --- | ---: | ---: |
| Graph substrate | 353,479,015 | 25 |
| Language/load fixtures | 135,278,917 | 73 |
| Generated symbolic material | 65,408,031 | 157 |
| Reasoning priority | 26,071,884 | 1,094 |
| General review | 117,771,252 | 8,993 |
| Empty | 0 | 27 |

Of the reasoning-priority lane, 744 paths / 9,693,504 indexed bytes belong to repositories with MIT or Apache-2.0 labels; 350 paths / 16,378,380 bytes need separate repository-rights review. Repository labels are not clearance of imported data. Path heuristics route review, not acceptance or rejection.

The full-text probe fetched 18 selected pinned blobs via GitHub, matching the indexed blob identities. Across 1,472,913 indexed source bytes it identified 27,029 lexical top-level forms, 64 author assertions and 308 candidate spans. The lexical scanner has synthetic fixtures for comment/string handling, assertion/import detection, duplicate form shapes and malformed parentheses. No MeTTa runtime execution or source-assertion verification was performed.

The probe found:
- S-tier CeTTa agenda and indexed proof search: separate proof checking from bounded search control.
- S-tier algorithmic abduction: uncertainty intervals and complexity priors; robust ranking requires separated intervals.
- A-tier symbolic combinators and goal-policy fixtures, plus research assistant and autocatalysis interfaces.
- 11,617 typed/fact forms in four graph blobs; these are evidence substrates rather than complete reasoning episodes.
- 14,789 unigram ground equations in the language fixture; zero candidate spans.
- One generated 229,478-byte expression; zero candidate spans.
- Inference-control and concept-refinement examples warrant research review, but have unresolved license status.

## Reproduce the next full content pass locally

From repository root with Node installed:

```sh
node MeTTa/training_data/scripts/rank_discovery.cjs MeTTa/training_data/discovery_index runs/metta_ranked.json
node MeTTa/training_data/scripts/screen_research_sources.cjs runs/metta_ranked.json /path/to/checkout-map.json runs/metta_screened.jsonl
```

The checkout map is a JSON object mapping indexed repository full names to local Git checkout paths containing the indexed commits/blobs. Ensure output directory exists. CLI output paths must be new. The content scanner retrieves blobs by immutable object identity, recomputes the Git hash and byte count, tracks aliases, and emits metadata-only candidate offsets. It never executes upstream code. Missing blobs/checkouts are recorded. The CLI itself remains untested in a local Node environment; its lexical core was exercised against the real probe and synthetic fixtures.

For graph and generated files, keep a distinct factual/structural substrate lane; do not promote raw dumps or automatically generated forms as supervised decision traces. Preserve original source and dependency context for small rules. Build separately versioned executable tasks only after runtime isolation and license review: bounded proof search with checker receipts, counterfactual inference-control policies, uncertainty-aware abduction, graph retrieval and verified rule induction. Store failures and cost as observed outcomes. Freeze root-level splits and deduplicate against consumed and existing MeTTa corpora before any release.

## Status

No new exact SmolLM2 token count, new accepted training tokens, cleared component licenses, independent assertion replay or 500M-token release. The existing 636,487 o200k source-token receipt is historical and uses another tokenizer. The bulk Git source collection was not downloaded in full; only the 18-file probe was read. Exact tokenization and full local corpus execution are outstanding. No paid inference, training or accelerator use.
