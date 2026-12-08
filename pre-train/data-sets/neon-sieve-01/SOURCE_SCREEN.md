# NEON-SIEVE-01 Source Screening Ledger

**Run:** `NEON-SIEVE-01A` (CPU-only, candidate census only)  
**Admitted Positions:** `0` (`pre-train/data-sets/next-1150m/campaign.json` quotas unchanged; no GPU/TPU training)  
**Pinned Tokenizer:** Aleph `SmolLM2-135M` (`vocab_size=49152`, `context=2048`, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)

## 1. PEP Pilot Screening First (`common-pile/python_enhancement_proposals_filtered`)

- **Pinned revision:** `582170907dd303c207770fceacd38e6abf133edc` (`peps-dolma-0000.json.gz`, `3,723,467` bytes / `3.551 MiB`, `3.24 s`, `1.096 MiB/s`)
- **Scanned / Admitted / Quarantined:** `655` scanned -> `653` unique candidate documents (`11,243,321` chars, `2,786,716` tokens, `distinct_roots=653`) -> **`2` quarantined** (`PEP 0654` & `PEP 0657`, `holdout_overlap` against `eval_dev_panel_gold.jsonl`, `18,137` unadmitted tokens).
- **License audit:** All `655` PEPs carry `metadata.license == "Public Domain"`. Only `PEP 0009` contains `"Open Publication License"`, strictly as a bibliographic link (`[3] http://www.opencontent.org/openpub/`) while explicitly placing `PEP 0009` in the public domain.
- **Length confound finding:** `census.py` `signals()` correlates strongly with document byte length rather than mechanistic density (`lex=0`: `n=10`, median `1,536` chars vs `lex=10`: `n=22`, median `41,145` chars; mean PEP lexical score `5.90`).

## 2. Full 16-Entry Catalog & Quarantine Status

| Priority | Registered Source | Resolved HF Repo / Ref | Pinned Revision | Native Shards | Native GiB | Custody / Rights Status |
|---|---|---|---|---:|---:|---|
| P1 | `nvidia/Nemotron-CC-Code-v1` | `nvidia/Nemotron-CC-Code-v1` | `0fc8e1c9e8a9f4eef5bb70a724edfd075bc927cf` | 167 | 524.51 | **Quarantine**: HTTP `403`, `gated=manual` |
| P1 | `HuggingFaceFW/finephrase` | `HuggingFaceFW/finephrase` | `78cf4a5ed0099214979c094c963e699c19163838` | 27,104 | 4,807.16 | Cleared (`odc-by`), organic + synthetic linked via WARC `root` |
| P1 | `allenai/dolma3_dolmino_pool` | `allenai/dolma3_dolmino_pool` | `3709fcfe38eb55bd7507b2434f5c2f310c43d113` | 85,048 | 3,852.50 | Cleared per stratum (`odc-by`), holdouts quarantined |
| P1 | `allenai/dolma3_longmino_pool` | `allenai/dolma3_longmino_pool` | `564e991b38d7114db554b608a256b7e027a027a1` | 36,775 | 729.07 | Cleared per doc (`odc-by` minus Dolma PII & copyright rejects) |
| P1 | `nvidia/Nemotron-CC-Math-v1` | `nvidia/Nemotron-CC-Math-v1` | `f0fd1110231866c0b74b45b7d372994a019cae12` | 193 | 242.09 | **Quarantine**: HTTP `403`, `gated=auto` |
| P1 | `common-pile` | 63 org repos (5 audited filtered subsets) | See `catalog.json` | 13,126 | 5,049.91 | Cleared per audited subset (`PEPs`, `StackV2-Edu`, `SE`, `LibreTexts`, `peS2o`) |
| P2 | `HuggingFaceTB/finemath` | `HuggingFaceTB/finemath` | `e92b25a616738fe95dc186b64dfb19f9c8525594` | 289 | 139.18 | Cleared (`odc-by`), per-doc corruption & holdouts quarantined |
| P2 | `HuggingFaceTB/stack-edu` | `HuggingFaceTB/stack-edu` | `eeec5caac5cc3758a18f1d3ba4416837a9ba814c` | 42 | 16.27 | **Quarantine**: SWH `blob_id` metadata-only (`license_type=no_license`, no code bytes) |
| P2 | `mlfoundations/dclm-baseline-1.0-parquet` | `mlfoundations/dclm-baseline-1.0-parquet` | `817d6752765f6a41261085171dd546b104f60626` | 27,938 | 6,910.10 | Cleared (`odc-by`), web control |
| P2 | `HuggingFaceFW/fineweb-edu` | `HuggingFaceFW/fineweb-edu` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | 3,036 | 5,434.96 | Cleared (`odc-by`), web anchor |
| P2 | `HuggingFaceFW/finepdfs-edu` | `HuggingFaceFW/finepdfs-edu` | `9cfabe2127faca99b3d5c4dc6d1fcb397399ebde` | 577 | 685.08 | Cleared (`odc-by`), per-doc LID/OCR/holdout screened |
| P2 | `nvidia/Nemotron-Pretraining-Code-v1` | `nvidia/Nemotron-Pretraining-Code-v1` | `787db8abd5d5383d760641ffe25bbbabb8143311` | 1,530 | 229.28 | **Quarantine**: HTTP `403`, `gated=manual` |
| P2 | `EleutherAI/proof-pile-2` | `EleutherAI/proof-pile-2` | `901a9273a770e9d4138c5ddd91802f9c5c6cdc4b` | 482 | 47.57 | **Quarantine**: `unresolved_rights` (card does not alter underlying source terms) |
| P3 | `bigcode/the-stack-v2` | `bigcode/the-stack-v2` | `e565caa3a78c2423bd374333a472b049eb090e47` | 917 | 397.65 | **Quarantine**: HTTP `403`, `gated=auto` |
| P3 | `nvidia/Nemotron-CC-v2` | `nvidia/Nemotron-CC-v2` | `5db43b848111945d2bee21c77b66f72dfea1526c` | 8,971 | 9,623.36 | **Quarantine**: HTTP `403`, `gated=manual` |
| P3 | `https://arxiv.org/abs/2602.00747` | `lucius1022/DeMix_Corpora` | `82a2effc58eb79bec691280a4e4fc50be0968b1e` | 20,040 | 4,982.41 | **Quarantine**: `unresolved_demix_component` (repackaged Mix components lack per-doc provenance/license) |

## 3. Shareable Receipts & Artifacts

- `catalog.json`: Pinned HF commit hashes, shard counts, byte totals, audited `common-pile` subsets, and `rights_status` (`admitted_positions: 0`).
- `receipts/pep_census.json`: Aggregate census and Aleph token count for `common-pile/python_enhancement_proposals_filtered`.
- `receipts/source_census_summary.json`: 23-stratum census, ancestry split, per-stratum rejection counts, 41 cross-stratum overlap pairs, upstream quarantined repos, and byte/wall-time transfer telemetry.
- `receipts/evidence_agreement_receipt.json`: Blinded 100-item double-review vs lexical proxy comparison (`0` verbatim span verification failures).
- `receipts/quarantine_manifest.json`: Consolidated quarantine ledger across blocked upstream repos, unresolved-rights pools, and per-document filters.
- `NEON_SIEVE_01A_REPORT.md`: Complete quantitative and methodological findings report.
