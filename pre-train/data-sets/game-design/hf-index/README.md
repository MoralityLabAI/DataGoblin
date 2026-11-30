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

Cleared owned game-design pretraining shards (`data/gptstoryworld_admitted_*.jsonl`, `<=100 MB` each) plus full metadata index (`source_index.jsonl`) covering TGDF, Chris Crawford's Erasmatazz, and MoralityLabAI/GPTStoryworld. Third-party full text (TGDF & Erasmatazz) is stored strictly in local research storage and is **not** redistributed on Hugging Face; `source_index.jsonl` records copyright, attribution, provenance, training-rights status, and deduplicated token counts.

## Token & Document Accounting

- **Tokenizer**: Frozen Aleph SmolLM2 (`sha256: 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)
- **Custody Baseline**: Full 850.625M scheduled corpus (`44,613,264` train windows, `176,005` eval windows, `759,078` exact keys, `664,438` roots) + 475 admitted GPTStoryworld documents.

| Source | Crawled / Scanned | Raw Tokens | Unique Tokens | Usable Unique Candidate Tokens | Training-Rights Status |
|---|---:|---:|---:|---:|---|
| Patrick Holleman / TGDF | 104 URLs (96 fetched) | 285,209 | 250,683 | 250,683 | `copyrighted_third_party_local_research_only` |
| Chris Crawford / Erasmatazz | 1525 URLs (1510 fetched) | 2,180,595 | 2,169,102 | 2,124,009 | `copyrighted_third_party_local_research_only` |
| MoralityLabAI/GPTStoryworld (`e98dc60a611c`) | 8,010 docs | 185,196,512 | 185,051,673 | 46,246,966 | `owned:MoralityLabAI` (admitted to HF shards) |
| **Total** | **1629 URLs + 8,010 docs** | **187,662,316** | **187,471,458** | **48,621,658** | Mixed (apply legal requirements before training) |

### GPTStoryworld Breakdown by Category

| Category | Raw Docs | Raw Tokens | Unique Tokens | Admitted Docs | Admitted Tokens |
|---|---:|---:|---:|---:|---:|
| `design_doc` | 310 | 1,928,690 | 1,928,651 | 251 | 1,539,895 |
| `research_doc` | 4 | 11,741 | 11,741 | 4 | 11,741 |
| `structured_world` | 274 | 177,066,707 | 176,941,674 | 129 | 44,372,803 |
| `symbolic_rules` | 25 | 182,437 | 182,369 | 21 | 181,253 |
| `trajectory` | 7,397 | 6,006,937 | 5,987,238 | 70 | 141,274 |
