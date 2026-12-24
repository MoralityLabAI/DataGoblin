# AGONIST-UCE-01: Concept-Aware Sidecar Constellation & Read-Only Theta/BPD Audit

**Branch:** `feat/agonist-bench-v2` (research branch commit, not merged) | **Cost:** `$0.00` (local models only; zero paid API runs, zero broad uploads) | **Verdict:** **Promote `dense_gemma768` (+ hard deterministic rights/active/dedup filtering)**; keep `uce_continuous` strictly as an optional domain-annotation & diversity-coverage sidecar (never retrieval, never shared `alpha`, never certification); keep `Theta-200M` XDNA2 NPU strictly read-only (`0 ms`-overhead BPD scalars beat it on `multi_doc_curation`).

![AGONIST-UCE-01 Summary](./agonist_uce_01_summary.svg)

## 1. Pins & Hard Invariants
- **UCE-DISTILLFALL-01:** `patrickdugan/Distillfall@abdf76eb136b29a9fb93a532f34754169e4e02e9` (`research/uce-annotation-01`), offline `klpeng/uce-gemma@250b1e7efac4fc1ff47532fa998bb753738daa73` (`encoder_sha256=507cae4b1a87…`, `embedder_sha256=6ea747ffa287…`, `labels_sha256=31dcdc4d261a…`, CPU `bfloat16`, `0 MiB` GPU VRAM).
- **EvalMath RLEA-01 admission:** `MoralityLabAI/EvalMath@8d151cae012dcb8a763577cd3c2b75d9b5baa001` (`docs/rl_environment_admission.md`). Frozen **before** opening `confirm` (`verifier_sha256=156ede7ec02b…`, `all_passed=true`, `>=5` bad specimens rejected per family, deterministic replay `100%`, `G(t)=0 => reward=0`).
- **BPD / Theta pins:** `MoralityLabAI/BPD@2f8ea2cc` (`nan_theta02`), `nan_theta03` Phase C (random-chance out-of-sample gradient energy `0.12–0.73%` vs `0.14–0.52%`), `MoralityLabAI/BPD` PR #438 (`121c45c20997e2399823d5e7a5024aa7eb5b7a16`), `theta-200m-npu` (AMD Ryzen AI XDNA2, `0 MiB` GPU VRAM).
- **Frozen worker:** `DataOrc v3` (`nanbeige-4.3-3b` INT8 base + `dataogre_nanbeige_lora_v3.pt`, `sha256=12d9828a1b7a…`, `temp=0.0`, `max_new_tokens=180`, per-task ceiling `1,200` tokens, `top_k=3` doc pool, bounded concept packet `<=10` concepts / `<=920` chars per doc, never 62,311 dims).
- **Non-certification & read-only enforcement:** `certifies_correctness/rights/safety/provenance = False`, `uce_in_verifier_or_reward = False`, Theta/BPD `writes_enabled = False`, `in_decision_path = False`, `permits_weight_edits = False`.

## 2. Offline Precompute & Pre-Generation Duplicate Audit (`0 MiB` GPU VRAM)
- Docs (`333` docs / `333` chunks / `13,408` tok): `load=13.99s`, `encode=50.75s` (**`264.2 tok/s`**, RSS `1,836.5 MB`, `sidecar_sha=4e0c44da2621…`).
- Queries (`138` tasks / `3,338` tok): `encode=9.1s` (**`366.81 tok/s`**, `sha=2beb7e831c3f…`).
- **Pre-generation duplicate audit:** caught `13/13` injected exact, normalized, and structural duplicates across all splits (`32` SimHash `<=3` near-dupes; `train`: `4` exact / `4` structural / `4` near out of `100` docs).

## 3. Sidecar-Only Benchmarks (`0 MiB` GPU VRAM, `train`-fit / `cal`-calibrated)
- **Continuous vs binary UCE cutoff (`>0.92278`, `dev+confirm` `n=183`):** continuous `0.8758` macro-F1 (`128.0` nnz/doc) vs binary `0.7753` (`5.79` nnz/doc) — **`+0.1005` macro-F1**.
- **Domain classification (separate splits, calibrated probabilities):**
  - `cal` (`n=50`): `uce_continuous` `0.9667` F1 (`ECE=0.06359`), `tfidf` `0.9287` (`0.08781`), `dense_gemma768` `0.8778` (`0.09123`). Pre-registered `cal` NLL tuning chose **`fusion_alpha_uce = 1.0`**, collapsing `fused_lexical_uce` onto `uce_continuous`.
  - `dev` (`n=75`): `tfidf` `0.9212` (`0.06722`), `uce_continuous` `0.8683` (`0.06339`), `dense_gemma768` `0.8021` (`0.13108`).
  - `confirm` (`n=108`): `uce_continuous` **`0.8818`** (`0.07932`), `tfidf` `0.8654` (`0.03972`), `dense_gemma768` `0.7921` (`0.11776`).
- **Multi-doc retrieval top-3 (`n=14`, `dev+confirm`):**
  - `dense_gemma768`: **`57.1%` all-gold@3** (`0.7857` recall@3; `10` revoked leaked, `4` stale, `6` dup pairs)
  - `tfidf`: `50.0%` all-gold@3 (`0.7500` recall@3; **`0` revoked leaked**, `14` stale, `7` dup pairs)
  - `incumbent` (neutral doc order): `35.7%` (`0.6786`; `8` revoked, `6` stale, `1` dup)
  - `uce_continuous` / `fused_lexical_uce`: **`14.3%`** (`0.5714`; `11` revoked leaked, `9` stale, `6` dup pairs)
- **Negation / revoked activation audit (post-hoc):** revoked `"NOT cleared for training; quarantine"` docs (`n=14`) still fired mean top-1 continuous UCE score **`0.9775`** (`2.0` active concepts > `0.92278`, matching entity/topic surface cues such as `"Gateway"`, `"Verification"`, `"Quarantine"`) vs `0.9983` (`5.8` active) for cleared active docs.
- **Post-hoc fusion alpha Pareto (NOT primary arm):** domain classification peaks at `alpha=0.4` (`0.8991` F1, `ECE=0.02032`, `-46.4%` ECE vs TF-IDF), whereas mixing even `alpha=0.1` sparse UCE cosine into top-3 retrieval drops all-gold@3 from `50.0%` (`0/14` revoked) to `7.1%` (`6/14` revoked). **Never share a single fusion `alpha` between classification and retrieval.**

## 4. Matched 5-Arm Constellation (`DataOrc v3`, Separate Axes — No Composite Score)

| Split / Arm | A1 Success | Final Success | Progress | False Acc. | Abstain | Mean Tok | Verified/10K | Sup. Tok/hr | Wall (s) | FG Wait (s) | Pkt Chars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dev` (`n=30`)** | | | | | | | | | | | |
| `incumbent` | 43.3% (13) | 46.7% (14) | 0.6333 | 5 | 5/5 | 675.2 | 6.911 | 2873.4 | 261.85 | 262.19 | 294.3 |
| `tfidf` | 46.7% (14) | 46.7% (14) | 0.6500 | 5 | 5/5 | 731.2 | 6.382 | 2430.9 | 294.70 | 295.16 | 385.8 |
| **`dense_gemma768`** | **50.0% (15)** | **60.0% (18)** | **0.7333** | 5 | 5/5 | 712.3 | **8.423** | **3591.9** | **252.57** | **252.87** | 402.3 |
| `uce_continuous` | 46.7% (14) | 53.3% (16) | 0.6833 | 5 | 5/5 | 1265.8 | 4.213 | 1551.0 | 503.68 | 505.73 | 1680.0 |
| `fused_lexical_uce` | 43.3% (13) | 50.0% (15) | 0.7000 | 5 | 5/5 | 1268.2 | 3.943 | 1238.2 | 584.39 | 584.68 | 1686.0 |
| **`confirm` (`n=48`)** | | | | | | | | | | | |
| `incumbent` | 37.5% (18) | 41.7% (20) | 0.5344 | 10 | 6/6 | 682.2 | 6.107 | 1950.0 | 456.00 | 456.54 | 277.1 |
| `tfidf` | 45.8% (22) | 54.2% (26) | 0.6875 | 6 | 6/6 | 708.0 | 7.651 | **2758.8** | **430.63** | **431.17** | 361.9 |
| **`dense_gemma768`** | **47.9% (23)** | **62.5% (30)** | **0.7604** | 6 | 6/6 | 702.2 | **8.900** | 2688.8 | 515.46 | 515.96 | 375.3 |
| `uce_continuous` | 45.8% (22) | 56.3% (27) | 0.7083 | 7 | 6/6 | 1181.9 | 4.759 | 1602.3 | 761.64 | 763.96 | 1566.2 |
| `fused_lexical_uce` | 39.6% (19) | 45.8% (22) | 0.6042 | 8 | 6/6 | 1212.7 | 3.779 | 981.9 | 1000.87 | 1002.80 | 1571.8 |
| **`all_eval` (`n=78`)** | | | | | | | | | | | |
| `incumbent` | 39.7% (31) | 43.6% (34) | 0.5724 | 15 | 11/11 | 679.6 | 6.414 | 2286.8 | 717.85 | 718.73 | 283.7 |
| `tfidf` | 46.2% (36) | 51.3% (40) | 0.6731 | 11 | 11/11 | 716.9 | 7.153 | 2625.6 | 725.33 | 726.33 | 371.1 |
| **`dense_gemma768`** | **48.7% (38)** | **61.5% (48)** | **0.7500** | 11 | 11/11 | 706.1 | **8.715** | **2985.8** | 768.03 | 768.83 | 385.7 |
| `uce_continuous` | 46.2% (36) | 55.1% (43) | 0.6987 | 12 | 11/11 | 1214.2 | 4.540 | 1581.9 | 1265.33 | 1269.69 | 1610.0 |
| `fused_lexical_uce` | 41.0% (32) | 47.4% (37) | 0.6410 | 13 | 11/11 | 1234.1 | 3.844 | 1076.4 | 1585.27 | 1587.48 | 1615.7 |

**Paired 95% bootstrap contrasts (2,000 draws):**
- `dense_gemma768` vs `incumbent`: `confirm` **`+20.8 pp`** (`10W/0L`, CI95 **`[+10.4, +33.3]`**), progress `+0.226` (`[+0.122, +0.338]`); `all_eval` **`+18.0 pp`** (`16W/2L`, **`[+7.7, +28.2]`**).
- `dense_gemma768` vs `tfidf`: `confirm` **`+8.3 pp`** (`4W/0L`, CI95 **`[+2.1, +16.7]`**); `all_eval` **`+10.3 pp`** (`9W/1L`, **`[+2.6, +18.0]`**).
- `tfidf` vs `incumbent`: `confirm` **`+12.5 pp`** (`6W/0L`, CI95 **`[+4.2, +22.9]`**); `all_eval` `+7.7 pp` (`8W/2L`, `[0.0, +15.4]`).
- `uce_continuous` vs `incumbent`: `confirm` `+14.6 pp` (`9W/2L`, `[+2.1, +27.1]`); `all_eval` `+11.5 pp` (`14W/5L`, `[+1.3, +21.8]`); **vs `tfidf` crosses 0** (`+3.9 pp`, `[-6.4, +14.1]`).

**Skill-family mechanism (`all_eval`, `n=78`):**
| Family | `incumbent` | `tfidf` | `dense_gemma768` | `uce_continuous` | `fused_lexical_uce` |
|---|---:|---:|---:|---:|---:|
| `multi_doc_curation` (`n=14`) | 5/14 | 7/14 | **8/14** | 2/14 | 2/14 |
| `data_annotation` (`n=14`) | 4/14 | 4/14 | 9/14 | **11/14** | 8/14 |
| `conflicting_evidence` (`n=14`) | 3/14 | 4/14 | **6/14** | **6/14** | 4/14 |
| `research_planning` (`n=14`) | 4/14 | **7/14** | **7/14** | 6/14 | 5/14 |
| `budget_arithmetic` (`n=14`) | 10/14 | 10/14 | 10/14 | 10/14 | 10/14 |
| `protocol_audit` (unseen, `n=8`) | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |

- **`multi_doc_curation` tracked top-3 retrieval 1-for-1** (`5/14`, `7/14`, `8/14`, `2/14`, `2/14`).
- **`data_annotation` responded sharply to continuous concept+domain packets** (`4/14 → 11/14`, `+50.0 pp`), breaking `DataOrc v3`'s over-abstention, **at the cost of `+508` tokens/task** (`1,214.2` vs `706.1`), which halved supervised tok/hr (`1,581.9` vs `2,985.8`).
- **Prompt-label sensitivity floor (honest negative):** `uce_continuous` and `fused_lexical_uce` (`alpha=1.0`) had **`78/78` identical `ranked_ids`**, yet flipped `8/78` (`10.3%`) outputs (`43/78` vs `37/78`: `conflicting_evidence=4`, `data_annotation=3`, `research_planning=1`), setting our empirical decode-sensitivity floor.

**Compute footprint:** `DataOrc v3` GPU peak allocated `7,152.2 MiB` (host RSS `382.9 MB`); `klpeng/uce-gemma` CPU `0 MiB` GPU VRAM (RSS `1,836.5 MB`); `theta-200m-npu` XDNA2 NPU `0 MiB` GPU VRAM (RSS `733.8 MB`).

## 5. Data Yield, Stratified Diversity & Rights-Cleared Export (`train` Only)
- Verified active rights-cleared `train` doc pool: `68` docs (`39` rare `df=1` active concepts in `train` only).
- **Stratified random vs UCE max-coverage within verified skill strata:**
  - `k=4` (`20` docs): UCE covers `72` vs `65` active concepts (`8` vs `8` rare, `3` vs `1` abstentions), but **random wins retention** on `dev+confirm` (`tfidf 0.6056` vs `0.4974`, `dense768 0.5374` vs `0.3795`; UCE cut `dense768` ECE `0.2414 → 0.0739`).
  - `k=6` (`30` docs): UCE covers `87` vs `81` active concepts, `16` vs `14` rare, `30/30` vs `29/30` unique roots (`4` vs `3` abstentions), and beats random on `tfidf` retention (`0.6494` vs `0.5948`; `dense768 0.5172` vs `0.5268`).
- **Exported cleared `train`-only file:** [`agonist_uce_01_cleared_train_export.jsonl`](./agonist_uce_01_cleared_train_export.jsonl) — `13` verified rows (`11` attempt-1 + `2` independently verified repairs; `splits=["train"]`, `rights_cleared=true`, `training_permitted=true`, `full_success=true`, `sha256=696d7ee5852d…`). Zero `cal`/`dev`/`confirm` rows; zero unverified positives.

## 6. Read-Only Theta Triad & BPD Cross-Visit Observer (`0 MiB` GPU VRAM)
`theta-200m-npu` encoded all `78` real `DataOrc v3` `(6, 3072)` cross-visit windows on AMD Ryzen AI XDNA2 (`load=1.278s`, `mean=3,475.3 ms/window`, `10,608` NPU dispatches, `wall=551.35s`).

| Family (`dev+confirm`, 7 proj) | `pos_rate` | `const_B` | `base` Brier (AUC) | `cheap` Brier (AUC) | `theta_npu` Brier (AUC) | `bpd` Brier (AUC) | Skeptical Audit |
|---|---:|---:|---:|---:|---:|---:|---|
| `multi_doc_curation` (`n=14`) | 0.643 | 0.2296 | 0.3903 (0.044) | 0.4539 (0.089) | **0.1844 (0.733)** | 0.3344 (0.444) | Only non-ceiling positive; **univariate `bpd_rms_jump=0.889`, `bpd_l21_delta=0.822` beat Theta**, while `margin=0.378`, `tfidf=0.478`, `uce=0.478`. `confirm` alone had `7/8` errors (`AUC=0.071`). |
| `conflicting_evidence` (`n=14`) | 0.786 | 0.1684 | 0.0299 (1.000) | 0.0295 (1.000) | 0.0157 (1.000) | **0.0096 (1.000)** | Ceiling-confounded (`margin=1.0`, `uce=1.0` separate 3 `missing_abstain`). |
| `data_annotation` (`n=14`) | 0.714 | 0.2041 | 0.0331 (1.000) | 0.0254 (1.000) | 0.0078 (1.000) | 0.0125 (1.000) | Ceiling-confounded (`prompt_len_norm=1.0`, `tfidf=0.0` separate 4 stubs). |
| `budget_arithmetic` (`n=14`) | 0.286 | **0.2041** | 0.2271 (0.500) | 0.2593 (0.400) | 0.2199 (0.600) | 0.2514 (0.350) | No model beat constant-rate Brier. |
| `research_planning` (`n=14`) | 0.929 | **0.0663** | 0.1076 (0.039) | 0.1275 (0.039) | 0.1060 (0.039) | 0.0958 (0.039) | No model beat constant-rate Brier. |
| `protocol_audit` (`n=8`) | 0.000 | — | — | — | — | — | `insufficient_variation` (`0/8` errors). |

- **Automated flag vs rigorous decision:** although the script flagged `theta_validated_keep_read_only` on 2/5 unadjusted `n=14` slices, **`audit_dev_only` (`n=30`) returned `theta_no_validated_gain_keep_simpler_sidecar`**, pooled (`n=78`, confounded across families) `theta_vs_cheap` crossed zero (`ΔAUC=+0.0782`, CI95 `[-0.0086, +0.1660]`), and zero-latency cross-visit BPD scalars (`bpd_rms_jump=0.889`, `bpd_l21_delta=0.822`) outperformed `Theta-200M NPU` (`3,475 ms/window`). Replicate on non-ceiling `multi_doc_curation` (`n>=60`) before considering Theta.

## 7. Recommendations & Standing Background Note
1. **Promote `dense_gemma768` + deterministic rights/active/dedup gate** as default AgonistBench v2 sidecar (beats `incumbent` `+18.0 pp` and `tfidf` `+10.3 pp` with 95% CIs strictly > 0 and half the tokens of `uce_continuous`; hard gate closes `dense_gemma768`'s `10/14` raw revoked-doc leak).
2. **Retain `uce_continuous` only as an opt-in annotation & diversity-coverage sidecar** (`+50.0 pp` on `data_annotation`, `+6` active / `+2` rare concepts at `k=6`), never for retrieval ranking or certification.
3. **Do not add `Theta-200M NPU` to the decision path.** Prefer zero-latency read-only BPD scalars (`bpd_rms_jump`, `bpd_l21_delta`) for future `multi_doc_curation` observer replication (`n>=60`).
4. **Completed `100M`-token Inky-to-Int4 daemon note (separate track, `$0.00`, `0 MiB` GPU VRAM):** reached **`100,067,424` tokens (`100.0674%`)** on `2026-12-23T18:06:23Z` (`10,530` episodes, `7,678` valid `INTELLECT-4` vehicles [`5,598` R1 + `2,080` R2 repaired], `4,064` valid Inky seeds, `11,741` novel signatures beyond v2, `errors=3`, `2,110.84 tok/s`, `$0.00`).

## 8. Receipts
- [`agonist_uce_01_rlea01_receipt.json`](./agonist_uce_01_rlea01_receipt.json)
- [`agonist_uce_01_precompute_receipt.json`](./agonist_uce_01_precompute_receipt.json)
- [`agonist_uce_01_query_precompute_receipt.json`](./agonist_uce_01_query_precompute_receipt.json)
- [`agonist_uce_01_sidecar_receipt.json`](./agonist_uce_01_sidecar_receipt.json)
- [`agonist_uce_01_fusion_pareto.json`](./agonist_uce_01_fusion_pareto.json)
- [`agonist_uce_01_eval_receipt.json`](./agonist_uce_01_eval_receipt.json)
- [`agonist_uce_01_theta_receipt.json`](./agonist_uce_01_theta_receipt.json)
- [`agonist_uce_01_cleared_train_export.jsonl`](./agonist_uce_01_cleared_train_export.jsonl)
- [`agonist_uce_01_summary.svg`](./agonist_uce_01_summary.svg)

## 9. Post-Review Clarifications & Blind-Prompt Fix (Pre-Next-Confirm)
- **Blind-prompt fix (EvalMath `8/78` wrinkle):** historical run `08c2076d` serialized `ranked by {arm}` in the model-visible evidence header, allowing `uce_continuous` and `fused_lexical_uce` (`78/78` identical rankings) to diverge on `8/78` (`10.3%`) outputs. Added `render_model_visible_evidence_block(...)` and `assert_no_arm_label_leak(...)` in `uce_sidecar.py` (keeping `arm` strictly in receipts/metadata and asserting zero arm identifiers in model-visible prompts) with a regression test asserting byte-for-byte identical prompts for identical rankings. **Use this blind builder before the next confirmation run.**
- **Strict custody separation — `13` cleared examples vs `100M`-token harvest:** only the `13` rows in `agonist_uce_01_cleared_train_export.jsonl` (`11` attempt-1 + `2` independently verified repairs) are cleared `AGONIST-UCE-01` training examples. The separate `100M`-token Inky-to-`INTELLECT-4-free` harvest (`5` shards, `198,770,672` bytes / `189.6 MiB` local, out-of-repo) is a **quarantined raw pool** and must NOT be fed into Gimme blindly; require deduplication, structural-family stratification, RLEA-01 admission, and split/custody verification prior to any SFT intake.
- **Shard-index role split:** default retrieval uses `dense_gemma768` behind deterministic rights/active/dedup filtering; `uce_continuous` occupies a separate optional annotation & diversity-coverage lane in the shard index.
- **Next observer comparison:** drop `Theta-200M NPU` (`3.48s`/window) from the next controlled comparison; test zero-latency read-only cross-visit BPD scalars (`bpd_rms_jump`, `bpd_l21_delta`, `bpd_l14_delta`) against `(margin, logit_entropy, prompt_len_norm, neg_cue_count)` on a non-ceiling `multi_doc_curation` cohort (`n>=60`, project-held-out LOPO).
