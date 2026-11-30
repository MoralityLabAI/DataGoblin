---
language:
- en
task_categories:
- text-retrieval
tags:
- game-design
- interactive-storytelling
- corpus-provenance
- metadata-only
pretty_name: Aleph Game Design Source Index
configs:
- config_name: default
  data_files:
  - split: train
    path: source_index.jsonl
---

# Aleph Game Design Source Index

Metadata-only source discovery and editorial topic annotations for the DataGoblin / Aleph research corpus. This index contains 39 unique source records (30 external discovery or reference entries and nine pinned GPTStoryworld documents). The train split name is a Hub dataset-viewer convention; the index is not a pretraining payload. Every row is held from training and has zero admitted positions.

## Provenance

- The Game Design Forum: public reference links, no licensed full text supplied.
- Erasmatazz: public reference links and selected collection indexes, no licensed full text supplied. One discovered URL returned HTTP 406 and is explicitly marked unverified.
- MoralityLabAI/GPTStoryworld at e98dc60a611c7d4b335a82bb9155e6f25746cbbd: ten fetched Markdown documents, one exact duplicate removed by Git blob SHA and normalized full-content equality checks. The nine retained records contain 7,258 whitespace-delimited words; no Aleph token count was measured.

The labels describe the intended research use of each source. They are editorial, not replay or theorem-verification results. Collection records may contain child references: they should never count as full-text training documents themselves.

## Custody

Use the DataGoblin master corpus ledger and the pinned continuation release to exclude all previously allocated train and eval material. In particular, the current release already contains 9,443,197 positions in the combined local Storyworld/TheySing and HF Storyworld sources. This metadata release did not compare candidate text against the custody fingerprints and must not be treated as evidence of incremental tokens.

Source audit: https://github.com/MoralityLabAI/DataGoblin/blob/95103b5573c9c02143af72ace1148c4127d71257/pre-train/data-sets/game-design/manifests/source_index.jsonl

## Rights

Original metadata and editorial tags only. Underlying works retain their respective rights. Obtain source-specific clearance, audit third-party material, and deduplicate against prior train and held-out evaluation records before any text is admitted or published.

