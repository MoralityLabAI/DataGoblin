# NEON-SIEVE-01A Execution Report

**Execution Scope:** `NEON-SIEVE-01A` (CPU-only, starting from pinned bundle commit `c9ae52addf82bffa89d23bbd073c83fbc617e94c`)  
**Admitted Training Positions:** `0` (`pre-train/data-sets/next-1150m/campaign.json` quotas unchanged; zero GPU/TPU training)  
**Retokenizer:** Aleph `SmolLM2-135M` (`vocab_size=49152`, `context=2048`, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)

---

## Executive Summary

1. **Immutable Source Resolution & Quarantine:** Resolved exact 40-character Hugging Face revisions and native shard inventories across all 16 catalog entries (`63` repositories under `common-pile`, totaling `13,126` shards / `5,049.91 GiB`, plus arXiv `2602.00747` resolved to `lucius1022/DeMix_Corpora` at `82a2effc58eb79bec691280a4e4fc50be0968b1e`). Six upstream repos (`11,820` shards, `10.775 TiB`) were quarantined without fetching bulk data: five returned HTTP `403` on range probes (gated access), and `HuggingFaceTB/stack-edu` proved to contain only Software Heritage `blob_id` metadata (`license_type=no_license`) with no code bytes.
2. **PEP Pilot Audit First:** Acquired and normalized all `655` filtered Python Enhancement Proposals (`peps-dolma-0000.json.gz`, `3.551 MiB`, `3.24 s`). All `655` PEPs declare `Public Domain` metadata (`PEP 0009` cites the Open Publication License only inside an external link); `2` PEPs (`0654`, `0657`) matched the eval holdout guard and were quarantined, leaving **`653` candidate PEPs (`2,786,716` tokens)**.
3. **23-Stratum Acquisition & Retokenization:** Across `23` acquired strata (`898.185 MiB` / `548.67 s` sequential CPU transfer), **`44,355` documents** were scanned, yielding **`32,821` stratified candidate samples** (**`79,573,773` SmolLM2-135M tokens**, `311,261,014` characters) and **`5,752` quarantined documents** (`4,800` at source-pool level for unresolved rights in `EleutherAI/proof-pile-2` and `lucius1022/DeMix_Corpora`, plus `952` rejected per-document). Organic vs synthetic ancestry (`FinePhrase`, `Dolmino`) was strictly separated, and `FinePhrase` synthetic pairs matched `100%` against `finephrase_organic_parent` WARC roots (`2,600` distinct organic roots; `624` FAQ, `636` Table, `599` Math, `618` Tutorial pairs).
4. **Lexical Proxy vs Blinded Double-Review (`n=100`):** Two blinded independent reviewers achieved strong inter-rater reliability (`pearson_r = 0.8814`, per-axis linearly weighted $\kappa_w \in [0.5489, 0.7165]$, `100%` within-1 agreement on 4/5 axes, `96%` on `state`, **`0` verbatim span verification failures**). Against consensus human/rubric evidence, the lexical regex proxy (`census.py` `signals()`) correlated weakly (`r = 0.4772`, `MAE = 0.2295` on `[0, 1]`), exhibited twice the log-length bias (`length_corr_lexical = 0.6131` vs `length_corr_evidence = 0.2810`), produced a `37.9%` high-lexical false-positive rate (`11/29` items with `lex >= 7/10` scored `<= 4/10` on evidence), inflated long web prose (`dclm_baseline` `lex=0.429` vs `ev=0.107`; `fineweb_edu_10bt` `lex=0.417` vs `ev=0.083`), and systematically penalized concise reasoning (`common_pile_stackv2_edu` `lex=0.386` vs `ev=0.614`; `dolmino_program_verifiable` `lex=0.450` vs `ev=0.738`).

---

## 1. PEP Pilot Screening (`common-pile/python_enhancement_proposals_filtered`)

- **Shard & Revision:** `582170907dd303c207770fceacd38e6abf133edc`, `peps-dolma-0000.json.gz` (`3,723,467` bytes, `3.24 s`, `1.096 MiB/s`).
- **Yield & Holdouts:** `655` scanned -> `653` candidate unique documents (`11,243,321` chars, `2,786,716` tokens, `distinct_roots=653`). Two PEPs (`PEP 0654`, `PEP 0657`; `18,137` unadmitted tokens) hit the 16-word minimizer holdout check against `eval_dev_panel_gold.jsonl` and were routed to quarantine.
- **Monotonic Length Confound in `signals()`:** Grouping the `653` cleared PEPs by lexical score (`0..10`) shows median character length climbing monotonically by `26.8x`:
  - `lex=0` (`n=10`): median `1,536` chars (`min=177`, `max=4,353`)
  - `lex=3` (`n=47`): median `7,399` chars
  - `lex=5` (`n=88`): median `8,796` chars
  - `lex=7` (`n=105`): median `15,327` chars
  - `lex=10` (`n=22`): median `41,145` chars (`min=13,400`, `max=84,584`)

---

## 2. Source-Specific Yield, Ancestry & CPU Acquisition Cost

All strata below were normalized privately with `admitted_positions: 0`. Synthetic strata in `Dolmino` and `FinePhrase` remain quarantined from organic pools; `FinePhrase` preserves exact WARC document IDs in `root` for `100%` of its synthetic FAQ (`624/624`), Table (`636/636`), Math (`599/599`), and Tutorial (`618/618`) pairs against the `2,600`-root organic parent pool.

| Stratum | Ancestry | Scanned | Quarantined | Sampled | Distinct Roots | SmolLM2 Tokens | Mean Lex | MiB Transferred | Wall Sec | MiB/s | Primary Rejection Reasons |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `common_pile_peps` | `organic` | 655 | 2 | 653 | 653 | 2,786,716 | 5.90 | 3.551 | 3.24 | 1.096 | `holdout_overlap` (2) |
| `common_pile_libretexts` | `organic` | 2,300 | 2 | 2,000 | 38 | 5,499,683 | 3.53 | 8.375 | 36.21 | 0.231 | `oversize` (1), `too_short` (1) |
| `common_pile_pes2o` | `organic` | 2,300 | 1 | 2,000 | 2,000 | 13,721,881 | 6.39 | 20.750 | 41.27 | 0.503 | `secret_detected` (1) |
| `common_pile_stackexchange` | `organic` | 2,300 | 0 | 2,000 | 2,000 | 2,282,467 | 1.66 | 3.500 | 7.66 | 0.457 | — |
| `common_pile_stackv2_edu` | `organic` | 2,300 | 45 | 2,000 | 2,000 | 1,756,781 | 1.10 | 2.250 | 6.20 | 0.363 | `too_short` (36), `missing_doc_license` (9) |
| `finephrase_organic_parent` | `organic` | 2,600 | 0 | 2,000 | 2,000 | 1,935,020 | 2.08 | 7.549 | 54.54 | 0.138 | — |
| `finephrase_faq_pair` | `synthetic` | 650 | 26 | 624 | 624 | 285,883 | 0.96 | 1.945 | 13.59 | 0.143 | `too_short` (26) |
| `finephrase_table_pair` | `synthetic` | 650 | 14 | 636 | 636 | 161,804 | 0.51 | 1.787 | 14.29 | 0.125 | `too_short` (14) |
| `finephrase_math_pair` | `synthetic` | 650 | 51 | 599 | 599 | 150,510 | 0.96 | 1.742 | 13.66 | 0.128 | `too_short` (51) |
| `finephrase_tutorial_pair` | `synthetic` | 650 | 32 | 618 | 618 | 230,882 | 1.40 | 2.075 | 13.01 | 0.160 | `too_short` (32) |
| `dolmino_organic_code_cc` | `organic` | 2,300 | 8 | 2,000 | 2,000 | 3,285,123 | 3.38 | 6.500 | 34.74 | 0.187 | `too_short` (5), `oversize` (3) |
| `dolmino_code_meta_reasoning` | `synthetic` | 2,200 | 2 | 2,000 | 2,000 | 3,388,879 | 6.32 | 4.750 | 23.90 | 0.199 | `holdout_overlap` (2) |
| `dolmino_math_meta_reasoning` | `synthetic` | 2,200 | 0 | 2,000 | 2,000 | 2,165,872 | 3.87 | 2.500 | 7.73 | 0.323 | — |
| `dolmino_program_verifiable` | `synthetic` | 2,200 | 0 | 2,000 | 2,000 | 3,908,696 | 3.10 | 2.625 | 18.70 | 0.140 | — |
| `longmino_science_pdfs_8k_32k` | `organic` | 2,400 | 709 | 1,691 | 1,675 | 19,407,200 | 7.65 | 30.089 | 60.96 | 0.494 | `too_short` (362), `pii_classifier_flagged` (284), `publisher_copyright_restriction` (63) |
| `finemath_3plus` | `organic` | 2,300 | 3 | 2,000 | 2,000 | 3,544,198 | 2.65 | 10.117 | 16.73 | 0.605 | `control_char_corruption` (1), `oversize` (1), `too_short` (1) |
| `finemath_4plus` | `organic` | 2,300 | 5 | 2,000 | 2,000 | 3,354,900 | 2.56 | 8.681 | 13.76 | 0.631 | `control_char_corruption` (2), `holdout_overlap` (1), `oversize` (1), `replacement_char_corruption` (1) |
| `dclm_baseline` | `organic` | 2,300 | 0 | 2,000 | 2,000 | 2,754,955 | 2.34 | 232.889 | 37.11 | 6.275 | — |
| `fineweb_edu_10bt` | `organic` | 2,300 | 0 | 2,000 | 2,000 | 2,355,500 | 2.25 | 12.115 | 11.94 | 1.014 | — |
| `finepdfs_edu_eng` | `organic` | 4,000 | 52 | 2,000 | 2,000 | 6,596,823 | 2.98 | 31.528 | 43.71 | 0.721 | `non_english_lid` (31), `oversize` (11), `too_short` (5), `truncated_ocr` (3), `holdout_overlap` (2) |
| `proof_pile_2_algebraic_stack` | `organic` | 1,200 | 1,200 | 0 | 0 | 0 | — | 2.750 | 2.46 | 1.119 | `unresolved_rights` (1,200; `3,568,947` unadmitted tok) |
| `proof_pile_2_open_web_math` | `organic` | 1,200 | 1,200 | 0 | 0 | 0 | — | 3.125 | 1.67 | 1.869 | `unresolved_rights` (1,200; `2,482,411` unadmitted tok) |
| `demix_corpora_pool` | `mixed_third_party` | 2,400 | 2,400 | 0 | 0 | 0 | — | 496.991 | 71.59 | 6.942 | `unresolved_demix_component` (`nemo-cc-high-syn`: 800, `nemo-math-4plus`: 800, `nemo-sft-code`: 800; `1,518,719` unadmitted tok) |
| **Total (23 strata)** | — | **44,355** | **5,752** | **32,821** | — | **79,573,773** | — | **898.185** | **548.67** | — | **7 holdout matches caught across 4 strata** |

**Acquisition Cost Diagnostics:** Streaming `.json.gz`/`.jsonl.zst` and single-column Parquet shards used `1.7–31.5 MiB` per stratum, whereas `demix_corpora_pool` (`496.991 MiB`, **`55.3%`** of total transfer) and `dclm_baseline` (`232.889 MiB`, **`25.9%`**) dominated network IO due to wide Parquet row-group layout without text-first column pruning on large shards.

---

## 3. Cross-Stratum Overlap (`41` Shared-Minimizer Pairs)

No exact full-document SHA-256 duplicates occurred across strata, while 16-word minimizer fingerprinting (`doc_window_keys`) detected `41` cross-stratum overlap pairs:

| Stratum A | Stratum B | Shared 16-word Minimizers | Interpretation |
|---|---|---:|---|
| `finemath_3plus` | `finemath_4plus` | 902 | Shared boilerplate/source domain slices across quality tiers |
| `finephrase_organic_parent` | `finephrase_faq_pair` / `table_pair` / `math_pair` / `tutorial_pair` | 460 / 369 / 121 / 34 | Expected lineage echo between organic web parent and synthetic paraphrases |
| `common_pile_libretexts` | `finemath_4plus` / `proof_pile_2_open_web_math` / `finemath_3plus` | 335 / 73 / 50 | Open textbook pages redistributed across OpenWebMath & FineMath |
| `finemath_3plus` / `4plus` | `proof_pile_2_open_web_math` | 271 / 188 | Substantive web-math overlap between FineMath and quarantined Proof-Pile-2 |
| `common_pile_pes2o` | `longmino_science_pdfs_8k_32k` | 102 | Shared open-access scientific literature across peS2o and olmOCR Longmino |
| `common_pile_stackv2_edu` | `proof_pile_2_algebraic_stack` | 63 | Shared formal proof / mathematical code snippets |
| `demix_corpora_pool` | `finemath_4plus` / `finemath_3plus` / `proof_pile_2_open_web_math` | 15 / 11 / 9 | Confirms third-party DeMix components partially mirror FineMath / OpenWebMath |

---

## 4. Lexical Proxy vs Blinded Double-Reviewed Evidence (`n = 100`)

A deterministic stratified panel (`n=100`, `20` cleared strata, `81` organic / `19` synthetic, `17` short / `42` medium / `41` long, lexical scores `0..9`) was blindly double-scored against `text_excerpt` alone (zero source labels or proxy scores visible). Both reviewers achieved **`0` verbatim span verification failures** across all positive ratings.

### Inter-Rater vs Lexical Agreement Per Axis (`0/1/2`)

| Axis | Inter-Rater Exact | Within-1 Agreement | Cohen's $\kappa$ | Weighted $\kappa_w$ | Consensus Evidence Mean | Lexical Mean | Lexical vs Consensus $\kappa_w$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `state` | 0.69 | 0.96 | 0.5114 | 0.5489 | 0.695 | 1.120 | **0.1750** |
| `dependency` | 0.81 | 1.00 | 0.6721 | 0.7165 | 0.965 | 0.690 | **0.2286** |
| `verification` | 0.77 | 1.00 | 0.5862 | 0.6399 | 0.525 | 0.630 | **0.1629** |
| `repair` | 0.73 | 1.00 | 0.5680 | 0.6484 | 0.705 | 0.440 | **0.2782** |
| `composition` | 0.75 | 1.00 | 0.5544 | 0.6108 | 0.525 | 1.180 | **0.0916** |

### Aggregate Validation & Systematic Bias Diagnostics

- **Inter-rater vs proxy correlation:** Reviewer-A vs Reviewer-B Pearson `r = 0.8814`, whereas lexical score vs consensus evidence drops to `r = 0.4772` (`MAE = 0.2295` on normalized `[0, 1]`; `mean_proxy_inflation = +0.0645`, `lexical_mean = 0.406` vs `evidence_mean = 0.3415`).
- **Length confound confirmed (`2.18x` correlation inflation):** `Pearson r(log(1 + char_len), lexical) = 0.6131` vs `Pearson r(log(1 + char_len), evidence) = 0.2810`.
  - `short` (`<2k` chars, `n=17`): `lex=0.082`, `ev=0.168` (`-0.085` under-scoring).
  - `medium` (`2k–16k`, `n=42`): `lex=0.424`, `ev=0.408` (`+0.015`).
  - `long` (`>=16k`, `n=41`): `lex=0.522`, `ev=0.345` (`+0.177` severe inflation).
- **Ancestry inversion:** On `organic` items (`n=81`), `lex=0.426` over-predicts `ev=0.330` (`+0.096`), whereas on `synthetic` items (`n=19`), `lex=0.321` under-predicts `ev=0.392` (`-0.071`), driven by compact `dolmino_program_verifiable` (`lex=0.450` vs `ev=0.738`).
- **Stratum extreme divergences (panel means):**
  - High genuine density under-scored by lexical proxy: `dolmino_program_verifiable` (`n=4`: `lex=0.450`, `ev=0.738`), `common_pile_stackv2_edu` (`n=7`: `lex=0.386`, `ev=0.614`), `common_pile_peps` (`n=7`: `lex=0.429`, `ev=0.500`).
  - Low density inflated by boilerplate/prose length: `dclm_baseline` (`n=7`: `lex=0.429`, `ev=0.107`), `fineweb_edu_10bt` (`n=6`: `lex=0.417`, `ev=0.083`), `finephrase_organic_parent` (`n=6`: `lex=0.467`, `ev=0.200`), `common_pile_libretexts` (`n=7`: `lex=0.400`, `ev=0.250`).
- **High-lexical false positives & extraction defects:** **`11 / 29` (`37.9%`)** items scoring `lex >= 7/10` scored `<= 4/10` on double-reviewed evidence (e.g., `dclm_baseline` `19.1k` chars `lex=8` vs `ev=1.0`; `fineweb_edu_10bt` `19.0k` chars `lex=8` vs `ev=0.0`; `longmino_science_pdfs_8k_32k` `51.5k` chars `lex=8` vs `ev=2.5`; `finepdfs_edu_eng` `157.2k` chars `lex=8` vs `ev=3.0`). Both reviewers independently flagged `4` items as extraction-malformed (`finemath_3plus` x2, `finemath_4plus` x1, `common_pile_pes2o` x1), with `4` additional borderline flags by Reviewer-A.

---

## 5. Quarantine Ledger & Downstream Recommendation

- **Quarantined without admission (`admitted_positions: 0`):**
  - **Upstream access/payload blocks (`6` repos, `11,820` shards, `10.775 TiB`):** `nvidia/Nemotron-CC-Code-v1`, `nvidia/Nemotron-CC-Math-v1`, `nvidia/Nemotron-Pretraining-Code-v1`, `bigcode/the-stack-v2`, `nvidia/Nemotron-CC-v2` (HTTP `403` gated), and `HuggingFaceTB/stack-edu` (SWH `blob_id` metadata-only).
  - **Acquired unresolved-rights pools (`4,800` docs):** `EleutherAI/proof-pile-2` (`2,400` docs, `6,051,358` unadmitted tok) and `lucius1022/DeMix_Corpora` (`2,400` docs, `1,518,719` unadmitted tok). Note arXiv `2602.00747` evaluates mixtures over OpenCoder/SwallowCode/FineWeb-Edu/FineMath, while the public HF repo ships `nemo-sft-code`, `nemo-cc-high-syn`, `nemo-math-4plus` repackaged without per-doc license lineage.
  - **Per-document exclusions (`952` docs):** `7` holdout minimizer overlaps (`2` PEPs, `2` `dolmino_code_meta_reasoning`, `2` `finepdfs_edu_eng`, `1` `finemath_4plus`), `284` Dolma PII flags + `63` publisher copyright hits in `longmino`, `31` non-English LID + `3` truncated OCR in `finepdfs_edu_eng`, `1` private-key secret hit in `common_pile_pes2o`, `9` missing file licenses in `common_pile_stackv2_edu`, `533` short fragments (`<120` chars), `17` oversize (`>262,144` chars), and `4` character-corruption hits in `finemath` (`3` control-char, `1` replacement-char).
- **Gate outcome:** **Do not use `census.py` lexical score as a promotion threshold.** Any Phase B training admission proposal should rank candidates with evidence-span-calibrated verification (`dependency`, `verification`, `repair`, length-normalized) alongside explicit rights verification (`stackv2_edu_filtered`, `dolmino_program_verifiable`, `dolmino_code_meta_reasoning`, cleared `PEPs`, `peS2o_filtered`, `finemath`).
