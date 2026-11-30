---
language:
- en
task_categories:
- text-generation
- text-retrieval
tags:
- game-design
- interactive-storytelling
- corpus-provenance
- aleph-pretrain
pretty_name: Aleph Game Design Corpus & Source Index v1
configs:
- config_name: corpus
  data_files:
  - split: train
    path: data/gptstoryworld_admitted_*.jsonl
- config_name: metadata
  data_files:
  - split: train
    path: source_index.jsonl
---

# Aleph Game Design Corpus & Source Index v1

Cleared game-design pretraining shards (`<=100 MB` each) plus recursive reference index for The Game Design Forum (TGDF) and Chris Crawford's Erasmatazz.

## Token & Document Accounting

- **Tokenizer**: Frozen Aleph SmolLM2 (`sha256: 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)
- **Custody Baseline**: Full 850.625M scheduled corpus (`prior/index`: 400.08M + all 9 `next-450m` shards: 465,174,043 pool positions; 44,613,264 train windows, 176,005 eval windows, 759,078 exact keys, 664,438 roots).

| Source | Crawled / Scanned | Raw Tokens | Unique Tokens | Newly Admitted Tokens | Rights |
|---|---:|---:|---:|---:|---|
| Patrick Holleman / TGDF | 104 URLs (96 HTTP 200) | 0 (ref only) | 0 | 0 | Copyrighted reference-only |
| Chris Crawford / Erasmatazz | 1525 URLs (1512 HTTP 200) | 0 (ref only) | 0 | 0 | Copyrighted reference-only |
| MoralityLabAI/GPTStoryworld (`e98dc60a611c`) | 8,010 docs | 185,196,512 | 185,051,673 | 46,246,966 | `owned:MoralityLabAI` |

### GPTStoryworld Breakdown by Category

| Category | Raw Docs | Raw Tokens | Unique Tokens | Admitted Docs | Admitted Tokens |
|---|---:|---:|---:|---:|---:|
| `design_doc` | 310 | 1,928,690 | 1,928,651 | 251 | 1,539,895 |
| `research_doc` | 4 | 11,741 | 11,741 | 4 | 11,741 |
| `structured_world` | 274 | 177,066,707 | 176,941,674 | 129 | 44,372,803 |
| `symbolic_rules` | 25 | 182,437 | 182,369 | 21 | 181,253 |
| `trajectory` | 7,397 | 6,006,937 | 5,987,238 | 70 | 141,274 |

## Shards (`<=100 MB`)

- `data/gptstoryworld_admitted_0000.jsonl`: 294 docs, 16,217,571 tokens, 89,677,055 bytes, `sha256:74c46d93ce4e6ad29aee65eabb07316f857ff0d282b04b7f5a716a542530879e`
- `data/gptstoryworld_admitted_0001.jsonl`: 99 docs, 17,114,038 tokens, 94,764,724 bytes, `sha256:8505f3df1dcea63fe474e99e537bb5e9d9df392d5f6572f55f6c84c8b24343d2`
- `data/gptstoryworld_admitted_0002.jsonl`: 82 docs, 12,915,357 tokens, 74,826,374 bytes, `sha256:10514d2c5a876069466fd0903454320a7aedd90a080e8ee12f4127d2831c8f40`
