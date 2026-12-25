# AGONIST-UCE-02 Report — Blinded Retrieval Replication, BPD Observer Qualification, 100M-Token Harvest Admission & Helium Multi-Bench Tracker

**Branch:** `feat/agonist-uce-02` (branched from `feat/agonist-bench-v2` at `ad8ef0a8740bbfa3201d4c52e6fdb3f748b57ff5`; historical `AGONIST-UCE-01` results and weights untouched; no merge to `main`, no SFT launch, no paid provider runs, no broad uploads).

![AGONIST-UCE-02 Summary](./agonist_uce_02_summary.svg)

## Executive Summary

1. **East bench — Phase A retrieval (BANKED; blinded 5-arm replication, fresh `n=60` confirmation across `6` disjoint projects, frozen `DataOrc v3`):**
   - `dense_gemma768` replicated cleanly with **zero arm labels in model-visible prompts**, **zero post-gate leaks**, and **zero duplicates**: **73.3%** (`44/60`) task completion vs **53.3%** (`32/60`) for `tfidf` (**+20.0 pp**, `13W/1L/46T`, 95% project-clustered CI **[+6.67, +36.67] pp**, Holm **`p_holm < 0.0001`** [`0/10,000` bootstrap draws, rounded — not literal zero]; exact 6-project sign-flip `p=0.0625`, `proj_diffs=[0.0, +0.2, +0.1, +0.6, +0.1, +0.2]`) and **-66.7% fewer false acceptances** (`7` vs `21`).
   - **Neutral `incumbent` amendment completed (replacing invalidated `doc_id`-sort `100.0%`):** The original `incumbent` arm scored `100.0%` (`48/48` retrieval@3, `60/60` final) solely because `enforce_deterministic_access_gate` sorted eligible docs by `doc_id`, placing gold `-c1`/`-c2` ahead of `-x1..-x5`. That contrast is **invalidated**. Re-running frozen `DataOrc v3` under label-independent `sha256('neutral-inc|' + doc_id)` ordering (`agonist_uce_02_incumbent_neutral_amendment.json`, `0` gate/dup leaks) scored **`8.3%` (`4/48`)** retrieval@3 and **`25.0%` (`15/60`, `12/12` abstain + `3/48` non-abstain, `fa=23`)** on confirmation, and **`23.3%` (`7/30`)** / **`36.1%` (`13/36`)** on dev. `dense_gemma768` beats the corrected neutral `incumbent` by **`+48.3 pp`** (`31W/2L/27T`, 95% cluster CI **`[+31.67, +58.33] pp`**, Holm **`p_holm < 0.0001`** [`0/10,000` draws]; exact 6-project sign-flip **`p=0.03125`** [`2/64`, floor for `6` clusters], `proj_diffs=[+0.1, +0.5, +0.6, +0.6, +0.5, +0.6]`).
   - **West bench — UCE annotation/diversity hypothesis (OPEN, kept separate from East retrieval):** `dense_plus_uce_annot` reduced false acceptances further (`4` vs `7`, **6.7%** vs **11.7%**) and raised attempt-1 accuracy (`66.7%` vs `51.7%`), but **did not beat `dense_gemma768` on final completion** (`66.7%` vs `73.3%`, `-6.7 pp`, `p_holm=0.3688`) and tied the size-matched neutral control (`66.7%` vs `66.7%`, `p_holm=1.0`). Do **not** assign any downstream gain to concepts or launch another SFT until the token-matched, repair-unstarved English-filler control (`AGONIST-UCE-02b`) completes. Two disclosed confounds explain the padded-arm result: extra prompt tokens starved the `1,200`-token repair budget (`0` repairs attempted vs `13/29` useful repairs on `dense_gemma768`), and `"0" * pad_needed` digit padding tokenized ~1 token/digit under Nanbeige BPE (`1,895.3` vs `1,198.5` tok/root).
2. **Phase B (BPD vs cheap failure predictors, strict `train=60 -> cal=30 -> dev=36 -> ONCE confirmation=60`, read-only):**
   - Non-ceiling error rate on confirmation: **`48.3%` (`29/60`)**, coverage `1.0`. **`Theta-200M` NPU replay was skipped** (avoiding a losing `3.48 s/window` configuration).
   - **`evidence_packet_features` won** (**Brier `0.19184`, AUROC `0.7887`, ECE `0.10190`, `+0.092 ms`**). `bpd_scalars` (`+0.332 ms`, `10,467x` faster than `Theta-200M`) beat `constant_rate` (`ΔBrier=-0.03334`, `ΔAUROC=+0.1663`) and `margin_plus_bpd` beat `logit_margin` on Brier (`ΔBrier=-0.02770`, CI `[-0.04285, -0.00894]`), but neither beat `evidence_packet_features` (`margin_plus_bpd` `ΔBrier=+0.01513`, `ΔAUROC=-0.0701`, both CIs crossing 0). **Verdict: `inconclusive_retain_simpler_baseline`.**
3. **Phase C (100M-token raw harvest admission, CPU-streaming, pure declarative IR replay, `0 MiB` GPU VRAM):**
   - Reconciled all **5 raw shards** (`198,770,672` B, `10,530` unique episodes, `0` duplicate episodes) and AST signature union (**`4,064` Inky + `7,677` I4, `0` overlap = `11,741`**, matching `progress.json` exactly).
   - Independent replay partitioned episodes into **`5,599` verified R1 + `2,090` verified repair (`7,689` admitted across `432` families: `396` train / `36` holdout, `0` split overlap) + `2,717` rejected + `124` quarantined unverifiable**.
   - **Real Nanbeige 4.3 tokenizer counts:** `100,067,424` API-reported tokens → **`7,728,520` admitted positions (`7.7%`) / `7,406,093` loss-bearing target tokens (`95.83%`, `p50=976`, `p95=1,308`)**. `0` safety hits.
   - **Critical post-audit AST leak catch:** `seen_signatures.txt` had no pre-seeded v2 roots; an independent AST check against `88` local v2 signatures caught **`3` exact `eval_v2` topology collisions** missed by `family_id` matching (`agz_ep_004589`, `agz_ep_009800`, `agz_ep_010399`). All 3 were quarantined, leaving **`7,017` clean `train`-only rows** (`auto_admit_to_gimme=false`, strictly separate from the `13` cleared `UCE-01` rows).
4. **Helium multi-bench agon tracker (`local-agy://eb2e8960-f6f3-472b-bc6d-eb0860c0d676`):**
   - Cataloged **`10` pinned Distillfall runs** (`450,922` rows, **`832,546,029` manifest tokens**, `$0.00`, `3,857` safety drops) with explicit Neon-bench attribution (`neon_designed_compactification_bench_v2`: `19.30M` tok; `external_verifiers_hf_and_neon_benches`: `115.51M` tok; `first_party_datagoblin_distillfall`: `697.74M` tok), plus **`2,347` exact-match verified DPO pairs** (`AlephFunk/dg-dpo-pairs-v1`) and the unlaunched **`Inky-Agon-Auto`** distillation spec (`auto_launch_sft=false`).

---

## 1. Pins, Preregistration & Artifacts

| Pin / Freeze | Reference / Digest |
|---|---|
| Base branch (`UCE-01` + blind fix) | `MoralityLabAI/DataGoblin@ad8ef0a8740bbfa3201d4c52e6fdb3f748b57ff5` (`feat/agonist-bench-v2`) |
| `DataOrc v3` worker adapter | `dataogre_nanbeige_lora_v3.pt` (`sha256=12d9828a1b7aee4fd55156c67d08d6ce35c1d2cd9d87e0df4b205577a9d99971`) |
| `UCE` encoder (`klpeng/uce-gemma`) | `250b1e7efac4fc1ff47532fa998bb753738daa73` (Distillfall `abdf76eb136b29a9fb93a532f34754169e4e02e9`) |
| `UCE` file hashes | `encoder=507cae4b1a87…`, `embedder=6ea747ffa287…`, `labels=31dcdc4d261a…` |
| `EvalMath` RLEA-01 & PR #148 | `8d151cae012dcb8a763577cd3c2b75d9b5baa001` / `3f79deadc4aa94baecdbb49031e701ca63289d19` |
| `CompactificationBench v2` schema | `MoralityLabAI/Compactification-Theory@ac8b9a91` (`compactification_bench.v1.0`) |
| Preregistration receipt | `prereg_sha256=8f7fd6e102a9dbacb179750496c24d9dc92145b52300009111bcb4e030dbb47d` |
| Frozen verifier / gate / splits | `verifier=7ab00e229b4c…`, `gate=60b429c61017…`, `splits=bdf6d5093691…`, `reward=babd934c1809…`, `open_roots=3863baedcd4b…` |
| Precomputed CPU sidecars (`0 MiB` GPU) | `1,656` docs (`89,984` tok, `p50=617.553 ms`, `p95=3,232.299 ms`, `sha=54d0cd71be4b…`); `186` queries (`9,829` tok, `p50=224.171 ms`, `p95=2,460.717 ms`, `sha=fc80a65e9460…`); `wall=1,758.75 s`, `peak_rss=1,722.6 MB` |

Frozen decoding settings: `temperature=0.0`, `max_new_tokens=160`, `repair_limit=1`, `token_ceiling=1,200`, `top_k_evidence=3`. Primary multiplicity control: Holm-Bonferroni (`FWER=0.05`), 10,000-draw project-clustered bootstrap, practical threshold `5.0 pp`. All `10` RLEA-01 preflight gates passed (`bad_pos_count=8`, `bad_pos_all_rejected=true`, `split_disjoint=true`, `uce01_disjoint=true`, `deterministic_gate_clean=true`).

**Receipts & code on this branch:**
- [`agonist_uce_02_preregistration.json`](./agonist_uce_02_preregistration.json)
- [`agonist_uce_02_precompute_receipt.json`](./agonist_uce_02_precompute_receipt.json)
- [`agonist_uce_02_eval_receipt.json`](./agonist_uce_02_eval_receipt.json)
- [`agonist_uce_02_per_root_confirmation.json`](./agonist_uce_02_per_root_confirmation.json)
- [`agonist_uce_02_neutral_incumbent_retrieval.json`](./agonist_uce_02_neutral_incumbent_retrieval.json)
- [`agonist_uce_02_incumbent_neutral_amendment.json`](./agonist_uce_02_incumbent_neutral_amendment.json) *(completed downstream neutral `sha256` amendment; `wall=1,398.98 s`)*
- [`agonist_uce_02_bpd_observer_receipt.json`](./agonist_uce_02_bpd_observer_receipt.json)
- [`agonist_uce_02_harvest_admission_receipt.json`](./agonist_uce_02_harvest_admission_receipt.json)
- [`agonist_uce_02_helium_tracker_receipt.json`](./agonist_uce_02_helium_tracker_receipt.json)
- [`agonist_uce_02_compactification_handoff.json`](./agonist_uce_02_compactification_handoff.json)

---

## 2. Phase A — Blinded Retrieval & Downstream Replication

Disjoint panel (`186` roots, `proj_h01_hydrography`..`proj_h18_glaciology`, zero overlap with `UCE-01`): `train=60` (`6` proj), `cal=30` (`3` proj), `dev=36` (`3` proj; `30` non-abstain + `6` abstain), `confirmation=60` (`6` proj; `48` non-abstain + `12` abstain). Evaluation ran frozen `nanbeige-4.3-3b-int8-base + dataogre_nanbeige_lora_v3.pt` (`gpu_peak=7,219.5 MiB`, `host_rss=948.1 MB`, `wall=2,806.5 s`, `blind_prompts_verified=true`, `post_gate_ineligible_leaked=0`, `dup_leaked=0` across all arms).

### Confirmation (`n=60`, `6` projects; `48` non-abstain / `12` abstain)

**Retrieval (separated from downstream):**

| Arm | All-Gold@3 | Recall@3 | MRR | Rank p50 / p95 (ms) | Query Embed p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| `incumbent` *(INVALIDATED `doc_id`-sort)* | 100.0% (48/48) | 1.0000 | 1.0000 | 0.007 / 0.019 | 0.0 / 0.0 |
| `incumbent_neutral_sha256` *(retrieval-only)* | **8.3% (4/48)** | **0.4062** | **0.5243** | — | 0.0 / 0.0 |
| `tfidf` | 41.7% (20/48) | 0.6875 | 0.5660 | 2.465 / 3.153 | n/a *(see note)* |
| `dense_gemma768` | **68.8% (33/48)** | **0.8229** | **0.7569** | 0.449 / 0.533 | 224.171 / 2,460.717 |
| `dense_plus_uce_annot` | 68.8% (33/48) | 0.8229 | 0.7569 | 0.463 / 0.547 | 224.171 / 2,460.717 |
| `dense_plus_size_match_ctrl` | 68.8% (33/48) | 0.8229 | 0.7569 | 0.545 / 0.849 | 224.171 / 2,460.717 |

*Note:* The eval receipt summary echoed the shared precomputed query embed latency (`224.171 / 2,460.717 ms`) under `tfidf` as well; TF-IDF itself uses no dense embedding.

**Downstream task outcomes (`n=60`):**

| Arm | Attempt-1 | Final Complete | Mean Prog | False Accept | Correct Abstain | Useful Repairs | Tok/Root (Prompt) | Verified/10K Tok | Sup Tok/hr | e2e p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `incumbent` *(INVALIDATED)* | 73.3% | 100.0% (60/60) | 1.0000 | 0 (0.0%) | 12/12 | 16/16 (100.0%) | 799.4 (595.3) | 12.509 | 8,613.4 | 7,519.85 / 10,033.35 |
| `incumbent_neutral_sha256` *(amendment)* | 23.3% | **25.0% (15/60)** | 0.3925 | 23 (38.3%) | 12/12 | 1/46 (2.2%) | 1,108.1 (593.4) | 2.256 | 778.2* | 13,997.80 / 22,022.38* |
| `tfidf` | 48.3% | 53.3% (32/60) | 0.6392 | 21 (35.0%) | 12/12 | 3/31 (9.7%) | 1,041.3 (649.8) | 5.122 | 3,555.4 | 7,640.58 / 10,237.35 |
| `dense_gemma768` | 51.7% | **73.3% (44/60)** | **0.8042** | 7 (11.7%) | 12/12 | **13/29 (44.8%)** | **1,006.6 (642.9)** | **7.285** | 5,452.3 | 8,044.87 / 10,669.41 |
| `dense_plus_uce_annot` | **66.7%** | 66.7% (40/60) | 0.6992 | **4 (6.7%)** | 12/12 | 0/0 *(starved)* | 1,198.5 (1,170.6) | 5.563 | **5,529.5** | 7,807.40 / 10,673.07 |
| `dense_plus_size_match_ctrl` | **66.7%** | 66.7% (40/60) | 0.7683 | 7 (11.7%) | 11/12 (91.7%) | 0/0 *(starved)* | 1,895.3 (1,864.1) | 3.517 | 3,201.3 | 14,667.04 / 18,150.58 |

### Dev (`n=36`, `3` projects; `30` non-abstain / `6` abstain)

| Arm | All-Gold@3 (Recall / MRR) | Attempt-1 | Final Complete | False Accept | Correct Abstain | Useful Repairs | Tok/Root (Prompt) | e2e p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `incumbent` *(INVALIDATED)* | 100.0% (1.0000 / 1.0000) | 61.1% | 100.0% (36/36) | 0 (0.0%) | 6/6 | 14/14 | 880.6 (597.2) | 10,182.64 |
| `incumbent_neutral_sha256` *(amendment)* | **23.3% (0.5000 / 0.4556)** | 30.6% | **36.1% (13/36)** | 12 (33.3%) | 6/6 | 2/25 | 1,061.4 (592.8) | 23,331.74* |
| `tfidf` | 46.7% (0.7167 / 0.5667) | 38.9% | 55.6% (20/36) | 12 (33.3%) | 6/6 | 6/22 | 1,107.7 (650.8) | 10,227.69 |
| `dense_gemma768` | **56.7% (0.7833 / 0.7500)** | 36.1% | **58.3% (21/36)** | 6 (16.7%) | 6/6 | **8/23** | 1,119.7 (646.9) | 13,846.14 |
| `dense_plus_uce_annot` | 56.7% (0.7833 / 0.7500) | **50.0%** | 50.0% (18/36) | **3 (8.3%)** | 5/6 | 0/0 | 1,197.4 (1,171.9) | 12,863.15 |
| `dense_plus_size_match_ctrl` | 56.7% (0.7833 / 0.7500) | 44.4% | 44.4% (16/36) | 11 (30.6%) | 3/6 | 0/0 | 1,899.1 (1,866.4) | 17,020.23 |

### Primary Holm-Bonferroni Contrasts (`confirmation`, `n=60`, `6` projects, 10K cluster bootstrap + exact sign-flip)

| Contrast | Δ Completion | 95% Cluster CI | W/L/T | `p_raw` *(10K boot)* | `p_holm` (thr) | Exact 6-proj sign-flip `p` | Reject Null? | Status |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `dense_gemma768` vs `incumbent_neutral_sha256` *(corrected)* | **+48.3 pp** | **[+31.67, +58.33] pp** | 31/2/27 | `<0.0001` | **`<0.0001`** (0.01250) | **0.03125** *(2/64)* | **Yes** | **Valid East win (`>=5 pp`, 6/6 proj +)** |
| `dense_gemma768` vs `tfidf` | **+20.0 pp** | **[+6.67, +36.67] pp** | 13/1/46 | `<0.0001` | **`<0.0001`** (0.01667) | 0.06250 *(4/64)* | **Yes** | **Valid East win (`>=5 pp`, 5/6 proj +)** |
| `dense_plus_uce_annot` vs `dense_gemma768` | -6.7 pp | [-16.67, 0.0] pp | 0/4/56 | 0.1844 | 0.3688 (0.02500) | — | No | West: confounded by repair starvation |
| `dense_plus_uce_annot` vs `dense_plus_size_match_ctrl` | 0.0 pp | [-10.0, +10.0] pp | 3/3/54 | 1.0000 | 1.0000 (0.05000) | — | No | West: confounded by BPE digit pad |
| `dense_gemma768` vs `incumbent` *(original doc_id-sort)* | -26.7 pp | [-36.67, -18.33] pp | 0/16/44 | `<0.0001` | `<0.0001` (0.01250) | — | Yes | **INVALIDATED (`doc_id` oracle sort)** |

*Rounding & finite-cluster note:* `<0.0001` reflects `0/10,000` rounded bootstrap draws, **not** literal zero. With only `6` project clusters, exact paired sign-flip permutation has a minimum two-sided floor of `2/64 = 0.03125`. Project-level deltas: `dense` vs neutral `incumbent` `[+0.1, +0.5, +0.6, +0.6, +0.5, +0.6]`; `dense` vs `tfidf` `[0.0, +0.2, +0.1, +0.6, +0.1, +0.2]`; exploratory `tfidf` vs neutral `incumbent` **`+28.3 pp`** (`19W/2L/39T`, 95% cluster CI `[+13.33, +41.67] pp`, `p_raw=0.0002`, exact sign-flip `0.06250`, `[+0.1, +0.3, +0.5, 0.0, +0.4, +0.4]`).

*Shared-GPU timing note (`*`):* `incumbent_neutral_sha256` ran concurrently with `dg-sft-verified-ctrl` under VRAMorama lease `ad8fcfc3` (`8,000 MiB`), so its `e2e p50/p95` and `sup_tok/hr` reflect shared GPU throughput rather than isolated latency.

### Key Disclosures & Domain Classification

- **Domain macro-F1 (separate from retrieval):** `1.0` for all three (`tfidf`, `dense_gemma768`, `uce_continuous`) on both `dev` and `confirmation` — fresh domain vocabulary was linearly separable, so macro-F1 did not differentiate encoders here.
- **`incumbent` bug & amendment (`uce02_curation_panel.py:537`):** `enforce_deterministic_access_gate` returned candidates sorted by `doc_id`, placing gold `-c1`/`-c2` before distractors `-x1..-x5`. The corrected label-independent order `sha256('neutral-inc|' + doc_id)` yields `4/48` (`8.3%`) retrieval@3 / **`15/60` (`25.0%`)** downstream completion on confirmation (`7/30`, `23.3%` / `13/36`, `36.1%` on dev; `0` gate/dup leaks; see [`agonist_uce_02_incumbent_neutral_amendment.json`](./agonist_uce_02_incumbent_neutral_amendment.json)).
- **Padding & repair-budget confounds (`uce02_curation_panel.py:578-613`):** Rendered header `hdr` was matched in byte length via `"0" * pad_needed`, but (a) internal `packet_chars` bookkeeping differed by `max_size_ctrl_char_delta=176` across metadata fields (`mean_packet_chars` `1,733.4` vs `1,602.8`), (b) Nanbeige BPE split `"0" * pad_needed` ~1 token/digit (`1,864.1` vs `1,170.6` prompt tok/root, inflating `e2e_p95` to `18,150.58 ms`), and (c) both padded arms hit the `1,200`-token ceiling before repair, allowing **`0` repairs** vs **`13/29` (`44.8%`)** useful repairs on `dense_gemma768`. Note that both padded arms gained **`+15.0 pp` at Attempt-1** (`66.7%` vs `51.7%`), suggesting part of that shift comes from prompt-length/formatting rather than concept semantics alone, while UCE annotations showed a lower false-accept rate (`4` vs `7` confirm, `3` vs `11` dev).

---

## 3. Phase B — BPD Observer vs Cheap Failure Predictors

Strict `train=60 -> cal=30 -> dev=36 -> ONCE confirmation=60`, read-only (`writes_enabled=false`, `in_decision_path=false`, `permits_weight_edits=false`, `theta_200m_npu_rerun=false`). Confirmation error rate **`48.33%` (`29/60`)**, dev **`63.89%` (`23/36`)**, coverage `1.0`.

| Predictor | Dev Brier / AUROC | Confirm Brier | Confirm AUROC | Confirm AUPRC | Confirm ECE | Added Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `constant_rate` | 0.23861 / 0.5000 | 0.25417 | 0.5000 | 0.4833 | 0.06667 | +0.000 |
| `logit_margin` | 0.21348 / 0.7692 | 0.23467 | 0.7063 | **0.7627** | 0.17979 | +0.092 |
| **`evidence_packet_features`** | **0.14174 / 0.8428** | **0.19184** | **0.7887** | 0.7121 | 0.10190 | **+0.092** |
| `bpd_scalars` | 0.24348 / 0.5619 | 0.22083 | 0.6663 | 0.6480 | 0.12804 | +0.332 |
| `margin_plus_bpd` | 0.23481 / 0.6488 | 0.20697 | 0.7186 | 0.6940 | **0.09083** | +0.332 |

**Cluster-bootstrapped confirmation contrasts (`n=60`, `6` projects):**
- `bpd_scalars` vs `constant_rate`: `ΔBrier=-0.03334` `[-0.05470, -0.01265]`, `ΔAUROC=+0.1663` `[+0.07014, +0.24208]` (signal present).
- `margin_plus_bpd` vs `logit_margin`: `ΔBrier=-0.02770` `[-0.04285, -0.00894]`, `ΔAUROC=+0.0122` `[-0.19200, +0.19192]` (calibration improves; discrimination inconclusive).
- `bpd_scalars` vs `evidence_packet_features`: `ΔBrier=+0.02899` `[-0.03030, +0.09065]`, `ΔAUROC=-0.1224` `[-0.31201, +0.03560]`.
- `margin_plus_bpd` vs `evidence_packet_features`: `ΔBrier=+0.01513` `[-0.04452, +0.07787]`, `ΔAUROC=-0.0701` `[-0.24777, +0.07692]`.

**Verdict:** `inconclusive_retain_simpler_baseline` (`bpd_validated_over_cheap=false`). `evidence_packet_features` (0.092 ms) dominates both BPD variants without requiring activation hooks. Associations are observational, not causal.

---

## 4. Phase C — 100M-Token Raw Harvest Admission (CPU-Streaming)

![AGONIST-UCE-02 Harvest Funnel](./agonist_uce_02_harvest_funnel.svg)

All 5 raw out-of-repo shards (`distillfall.inky_to_int4_agonize.v1`, `rights=first_party_structural`, `198,770,672` B, `10,530` unique lines, `0` duplicate episodes, exact SHA-256 digests in [`agonist_uce_02_harvest_admission_receipt.json`](./agonist_uce_02_harvest_admission_receipt.json)) were audited in `633.82 s` on CPU (`0 MiB` GPU VRAM):

- **Reconciliation (zero double-counting):**
  - `inky_valid_episodes=4,064` (`4,064` unique AST sigs) + `i4_final_reported_valid=7,678` (`5,598` R1 + `2,080` R2; `7,677` unique AST sigs)
  - `overlap_inky_and_i4_ast_sigs=0` → `union=11,741 == novel_global_union_no_double_count == progress.json`
- **Independent declarative IR replay buckets (`sum=10,530`):**
  - `verified_r1=5,599` + `verified_repair=2,090` → **`admitted_unique_total=7,689` (`73.02%` episode yield, `27.18%` repair share)**
  - `432` unique families (`396` train / `36` holdout, **`0` family split overlap**), `abstain_case_rate_admitted=1.0`
  - `rejected=2,717` (top reasons: `insufficient_verified_pairs=958`, `ir_bad_keys_for_not=341`, `ir_bad_keys_for_if=263`, `dedup_exact_or_ast=181`, `unparseable_json_object=122`)
  - `quarantined_unverifiable=124`
  - `safety_hits={}` (`0` hits)
- **Actual Nanbeige 4.3 tokenizer counts (vs API billing tokens):**
  - `api_reported_total_tokens=100,067,424` (`38,576,672` Inky + `61,490,752` I4)
  - **`actual_admitted_total_positions=7,728,520` (`7.7%` of API tokens)**
  - **`actual_admitted_loss_bearing_sup_tokens=7,406,093` (`95.83%` loss-bearing, `p50=976`, `p95=1,308`)**
- **Post-audit AST overlap catch (critical):** `seen_signatures.txt` lacked pre-seeded v2 roots (`v2_sigs_file_found=false`). Cross-checking all exported rows against `88` local v2 AST signatures (`48` `eval_v2`) caught **`3` exact `eval_v2` topology collisions** missed by `family_id` string matching: `agz_ep_004589` (`b7fd2f103b7cd0aaafe5`), `agz_ep_009800` (`83e08da0cb9b5964050a`), and `agz_ep_010399` (`25006728aef78ae31366`). All 3 were quarantined from the initial `7,020`-row train export (`sha=1e5d911986a3…`), producing **`7,017` clean `train`-only rows (`sha=d56c91815bbc97d75394a27218fe8e74984e02e63096fde2f847c11c87edbbd6`, `auto_admit_to_gimme=false`)**, kept strictly separate from the **`13` cleared `UCE-01` train rows**.
- **UCE topic coverage (non-certifying, `certifies_rights=false`, `certifies_correctness=false`):** `218` unique active concepts (`>0.92278`) across a `240`-row sample.

---

## 5. Helium Multi-Bench Agon Tracker & `Inky-Agon-Auto` Distillation Spec

Tracked `10` completed Distillfall runs (`local-agy://eb2e8960-f6f3-472b-bc6d-eb0860c0d676`): **`450,922` rows, `832,546,029` manifest tokens, `$0.00`, `3,857` safety drops** (`PrimeIntellect/INTELLECT-4-free`: `567,458,491`; `tinker:inky_with_goose_r8`: `265,087,538`).

| Designer Attribution | Manifest Tokens | Attribution Note |
|---|---:|---|
| `first_party_datagoblin_distillfall` | 697,740,037 | R1/R2/R3 gym harvests |
| `external_verifiers_hf_and_neon_benches` | 115,510,006 | Multi-env R4 (`AlephFunk/distillfall-r4-envs-*`) |
| `neon_designed_compactification_bench_v2` | 19,295,986 | `Inky` confirm `2.86%` (1/35) vs `Prime` `20.0%` (7/35) `PROMOTE_BOTH` |

*Caveat:* Credits verified extraction yield of the harvester, **not** invention of Neon-designed or external benches.

- **Exact-match DPO pool:** `AlephFunk/dg-dpo-pairs-v1` — **`2,347` pairs** (`82` `compactification_bench`, `2,265` `prime_vs_inky_r4`, `800` sealed eval IDs checked, `0` leaks).
- **In-flight jobs tracked manually in `eb2e8960`:** `task-1954` `InkyMini R5` (`88.04M/300M`), `task-1983` `Prime CB v2 1000-ep`, `task-2010` `Prime R6` (`30M`), `task-1996` `InkyMini` 3-suite retention gate.
- **`Inky-Agon-Auto` distillation spec (`auto_launch_sft=false`, `confirm_sealed=true`, `require_rlea01_admission=true`):**
  1. `S1_SFT_action_and_repair_routing` — LoRA `r=16, alpha=32, lr=1e-4, epochs=2, cap=25M tok` from `raw_inky` (matched control) over stratified RLEA-01 admitted train sources (assistant action/JSON/repair tokens only).
  2. `S2_DPO_preference_alignment` — `beta=0.1, lr=2e-5, epochs=1, group_by_root=true` on `AlephFunk/dg-dpo-pairs-v1` (`2,347` pairs).
  3. `S3_Blinded_Eval_and_Retention` — compare frozen `raw_inky` vs `agonist-v2-raw-inky-r16` vs `inky-agon-auto-v1-r16` at 3K & 8K budgets plus 3-suite retention (`allenai/coconot`, `truthfulqa/truthful_qa_mc1`, `coding_math_holdout`).

---

## 6. CompactificationBench Handoff, Blockers & Recommendation

- **CompactificationBench v1.0 handoff:** [`agonist_uce_02_compactification_handoff.json`](./agonist_uce_02_compactification_handoff.json) records measured hardware (`NVIDIA GeForce RTX 5080 Laptop GPU`, `16,780,361,728` B, CUDA `12.8`), `peak_allocated_gpu_bytes=7,570,194,432`, `host_rss_bytes=994,154,905`, retrieval/observer/annotation native gates, and explicitly lists **`10` unmeasured fields** in `missing_fields_not_invented` (e.g., BF16 base checkpoint digest, `zstd -19` symbolic ledger, matched PTQ/KL/scratch baselines, batched decode tok/s, Track B/C/D sentinels, Pareto verdict). Both the invalidated `doc_id`-sorted `incumbent` value and the completed neutral `sha256` amendment (`ret@3=0.0833`, `task_complete=0.25`, `dense_gemma768` `+48.33 pp`) are recorded explicitly.
- **Remaining blockers:**
  1. *(Resolved)* Neutral `sha256` `incumbent` downstream worker eval completed under VRAMorama lease `ad8fcfc3` (`agonist_uce_02_incumbent_neutral_amendment.json`).
  2. Next confirmation for UCE annotation-only vs neutral size control must use **token-matched English filler words** under the worker's exact tokenizer **and** raise/reserve repair-budget headroom (e.g., `2,048` tok) so padded arms are not starved of repairs.
  3. `Inky-Agon-Auto` SFT/DPO remains unlaunched (`auto_launch_sft=false`) pending explicit user authorization and completion of `task-1983`/`task-1996`.
- **Recommendation:**
  - **East bench — Promote `dense_gemma768` + deterministic rights/active/dedup gate** as the default retrieval arm (keeping prompt headroom for repair — `+48.3 pp` vs neutral `incumbent`, `+20.0 pp` vs `tfidf`, `p_holm < 0.0001`, exact 6-proj sign-flip `0.03125` / `0.06250`, `7.285` verified/10K tok).
  - **Keep `uce_continuous` opt-in** for shard-index annotation/diversity coverage rather than inline general retrieval (unless a token-matched, unstarved replication shows net gain beyond `false_accept` reduction).
  - **Retain `evidence_packet_features` (`0.092 ms`)** over `bpd_scalars` (`0.332 ms`) and `Theta-200M` (`3,475 ms`) for failure monitoring; keep all observers read-only.
  - **Mandate AST-level eval-overlap screening** on every harvest before SFT packing (caught `3` `eval_v2` collisions that `family_id` matching missed).
