# DG-ResearchTaste-100M CPU-Only Staging & Admission Review Report

Date: `2026-11-29` | Status: `staged_pending_admission_review` | `training_ready: false` | `raw_payload_commit: false`
Plan spec: [research_taste_100m.md](../data/research_taste_100m.md) | [research_taste_100m.json](../data/research_taste_100m.json) | Active curriculum (unchanged): [aleph_10b_mix.json](../data/aleph_10b_mix.json)

## 1. Execution Constraints & Verification
- **Compute**: `0` GPU VRAM, `0` paid inference credits, `synthetic_augmentation: false`.
- **Frozen Aleph Tokenizer**: `HuggingFaceTB/SmolLM2-135M`, rev `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, `tokenizer.json` SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`, vocab `49152` (verified programmatically).
- **Custody & Dedup**:
  - Cross-corpus exact + `zlib.crc32` 64-hash MinHash LSH (`Jaccard >= 0.80`) audit against `45,892` existing curated rows across 7 local AlephFunk Parquet shards (`0` cross-corpus collisions; `10` intra-corpus near-duplicates removed: `1` eLife, `9` AI-Researcher).
  - Connected-component Union-Find split custody (`seed: "dg-research-taste-v1"`, 80/10/10 target, 4-presentation cap per root, whole-topic holdout for `Stanford AI-Researcher`). Zero split-component overlap across `train` / `dev` / `test` in all 4 stages.
  - Union of `Daoze/ReviewRebuttal` official test sets (`reviews_test` 1,000 ∪ `rebuttals_test` 500 = `1,460` unique `paper_id`s) hard-excluded from train/dev, catching `460` overlapping papers in `reviews_train` and `4,349` overlapping rebuttal threads in `rebuttals_train`.
  - External evaluation benchmarks (`Into the Unknown` 15 roots / 135 runs, `PaperBench`, `ScienceAgentBench`, `BLADE`, `ResearchBench`, `ResearchClawBench`, `SciMuse`) strictly excluded.
- **Unit Tests**: `8/8` passing (`tests/unit/test_research_taste_100m.py`), covering XXE/entity XML rejection, official test-root union exclusion, missing rights quarantine, consent denial, chronological ordering & post-decision masking, 4-presentation cap, PII/secret redaction, unknown budget/outcome (`null`, never `0`), and tokenizer SHA-256 verification.

## 2. Source-Specific Intake, Yields & Exclusions (Full Deduplicated Pool: `118,296` roots / `371,931,900` SmolLM2 tokens)

| Priority Source | Family (Parent Lane) | Pinned Revision | Fetched Bytes | Candidate Rows | Pre-Dedup Roots | Key Exclusions | Rights Tier |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| [Daoze/ReviewRebuttal](https://huggingface.co/datasets/Daoze/ReviewRebuttal) | `peer_review_revision` (`scientific_papers`) | `0171bacee24a9d405792a32231dabcdb3788b365` | 368,732,086 | 71,940 | 18,452 | `official_test_union_overlap_rebuttal=4,349`, `official_test_union_overlap_review=460`, `secret_or_credential=2`, `too_short/empty=12` | `card_permissive_upstream_review` (card Apache-2.0; OpenReview terms pending review) |
| [math-ai/StackMathQA](https://huggingface.co/datasets/math-ai/StackMathQA) (MathOverflow + Stats + Physics) | `research_math` (`informal_math`) | `5a3e18f6fa122652e1959c3cc3e714758778fdad` | 1,049,336,314 | 310,987 | 80,831 | `filtered_low_signal_mo=11,485`, `no_substantive_answer=901`, `filtered_low_signal_stats=90,136`, `filtered_non_methodological_stats=10,941`, `filtered_low_signal_physics=102,429`, `filtered_non_methodological_physics=14,264` | `card_permissive_upstream_review` (card CC-BY-4.0; upstream CC BY-SA 4.0 URL/post_id kept, author handles absent) |
| [elifesciences/elife-article-xml](https://github.com/elifesciences/elife-article-xml) | `scientific_evidence` (`scientific_papers`) | `ec6df58ee67da664ca6383d2ae02b69eb3e2f051` | 1,361,202,646 | 41,767 | 18,876 | `elife_no_peer_review_or_assessment=12,359`, `elife_restrictive_license=121`, `elife_missing_license=1`, `intra_near_dup=1` | `cleared_open_license` (per-XML verified CC-BY / CC0) |
| [NoviScl/AI-Researcher](https://github.com/NoviScl/AI-Researcher) | `expert_idea_judgment` (`scientific_papers`) | `e5dd05a90bcadb436c07283c2f429367c6e525d3` | 1,069,092 | 518 | 147 | `consent_denied_ideation=1`, `ai_assisted_review_excluded=2`, `intra_near_dup=9` | `cleared_open_license` (MIT repo + per-row `consent=='yes'`) |

## 3. Staged Delivery Summary (Unique Tokens, Processed Positions & Decision-Target Tokens)

All stages enforce `presentation_index == 1` (zero repeats), so `accepted_train_processed_positions == accepted_train_unique_tokens == accepted_train_ntp_loss_bearing_tokens`. Decision-target tokens (`text[pre_decision_char_end:]`) are tracked separately for masked supervision.

| Stage | Train Unique Tokens | Train Decision-Target Tokens | Dev Unique Tokens | Test Unique Tokens (Local Only) | Total Roots (Tr / Dv / Te) | `cleared_open_license` Train Tokens | `card_permissive_upstream_review` Train Tokens |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `stage_pilot` (100 roots/fam) | 1,616,462 | 929,112 | 111,267 | 231,192 | 400 (316 / 35 / 49) | 965,023 | 651,439 |
| `stage_1m` | 1,070,015 | 507,417 | 192,116 | 210,793 | 336 (240 / 44 / 52) | 313,917 | 756,098 |
| `stage_10m` | 9,952,306 | 4,729,285 | 1,285,177 | 1,265,335 | 2,669 (2,126 / 268 / 275) | 2,444,201 | 7,508,105 |
| `stage_100m` (priority scale) | **65,181,379** | 30,398,622 | **8,179,492** | **8,152,497** | 20,348 (16,233 / 2,038 / 2,077) | **15,172,115** | **50,009,264** |

### Stage 100M Family Breakdown & Honest Shortfall Accounting

| Family | Parent Lane | Plan Ceiling | Achieved Train Unique | Shortfall | Roots (Tr/Dv/Te) | Mean / p95 Tokens | Notes |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `peer_review_revision` | `scientific_papers` | 30,000,000 | 30,006,128 | 0 | 2,922 / 376 / 389 | 10,177 / 20,289 | ReviewRebuttal joined threads; 3,370 disagreement + 3,730 outcome labels |
| `research_math` | `informal_math` | 20,000,000 | 20,003,136 | 0 | 12,588 / 1,573 / 1,590 | 1,588 / 3,550 | MathOverflow + methodological Stats/Physics SE |
| `scientific_evidence` | `scientific_papers` | 15,000,000 | 15,011,799 | 0 | 609 / 79 / 84 | 24,323 / 49,161 | eLife multi-version CC-BY/CC0 reviews; 761 importance & 759 evidence labels |
| `expert_idea_judgment` | `scientific_papers` | 2,000,000 | 160,316 | 1,839,684 | 114 / 10 / 14 | 1,504 / 3,210 | Natural unique cap across 138 deduped AI-Researcher roots (all 43 executed ideas paired); zero repeats |
| `research_essays` | `educational_reference` | 10,000,000 | 0 | 10,000,000 | 0 | — | Deferred discovery-only family |
| `collaborative_discovery` | `informal_math` | 10,000,000 | 0 | 10,000,000 | 0 | — | Deferred discovery-only family |
| `research_trajectories` | `open_reasoning` | 8,000,000 | 0 | 8,000,000 | 0 | — | Deferred discovery-only family (eval benchmarks excluded) |
| `replication_failures` | `scientific_papers` | 5,000,000 | 0 | 5,000,000 | 0 | — | Deferred discovery-only family |
| **Total** | — | **100,000,000** | **65,181,379** | **34,818,621** | **16,233 / 2,038 / 2,077** | **4,006 / 15,930** | Proposed parent debits if admitted: `scientific_papers=45,178,243`, `informal_math=20,003,136` |

## 4. Canonical Staging URIs (Admission Review)
- **Private HF Staging Repo (train/dev Parquet shards + full receipts; `restricted_test.jsonl` excluded)**:
  - Dataset card: `https://huggingface.co/datasets/AlephFunk/dg-research-taste-100m-staging`
  - Pinned commit: `https://huggingface.co/datasets/AlephFunk/dg-research-taste-100m-staging/commit/a9bf3dc3fe50053fa72a0edab2b73221ca0d713d`
- **Metadata-Only Repo Receipts Index**: [staging_uri_manifest.json](../data/research_taste_100m_receipts/staging_uri_manifest.json)
