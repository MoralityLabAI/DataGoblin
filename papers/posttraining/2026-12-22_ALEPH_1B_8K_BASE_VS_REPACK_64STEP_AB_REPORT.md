# Aleph-A-1B Full-Tied BF16 `8K` Base vs. Receipt-Repack 64-Step A/B Report (and Phase-8 `r1r2` Baseline)

**Date:** 2026-12-22  
**Status:** Complete (all 3 arms evaluated on AMD XDNA2 NPU `Q4_1`, `0 MiB` discrete GPU VRAM; all confirmation splits remain **100% SEALED & UNOPENED**).  
**Receipts:** [`data/phase7_base_vs_repack_8k_64s_20261222/`](data/phase7_base_vs_repack_8k_64s_20261222/)

---

## 1. Executive Verdict

Receipt-filtered repacking (**Arm B**, `arm_b_repack_8k_64s`) **outperformed the unfiltered base mix (Arm A)** on noise-sensitive reasoning and format-strict tasks — **recovering `8K Prime Logic` (`45/108` vs. `37/108`, `+9/-1`, `p = 0.0215`), lifting `DistillBench` decision+reason exactness (`8/64` vs. `0/64`, `+8/-0`, `p = 0.0078`), and beating the frozen parent on `LMCB` (`11/48` vs. `2/48`, `+11/-2`, `p = 0.0225`)** using `17×` fewer `constellation_train` tokens and `0` failed `distill_bench_train` rows.

However, **naive `1.0×` deduplication + token-proportional packing starved two concise JSON/action lanes**, causing clear regressions in Arm B:
1. **`MRMB dev` (`88/96 → 22/96`, `+1/-67`, `p < 1e-18`):** `mrmb_train` (`41` sup tok/doc) collapsed **`59×`** (`5.20% → 0.09%`), and inside the deduplicated `positive_target` rows `superseded_scope` outnumbered `missing_or_unauthorized` **16:1**, collapsing Arm B to predicting `reuse_evidence` on all three abstention/reopen families.
2. **`MeTTa Research Bench` (`first`: `36 → 17`):** `agonist_train` collapsed **`744×`** (`7.44% → 0.01%`).

**Design takeaway for Repack v2 / Arm C (`index-trained`):** Pair receipt filtering with **per-lane and per-family stratified token/example floors** so long `dg_gym` trajectories (`34.43%`) cannot drown out concise `41`-tok JSON decisions (`mrmb_train`, `agonist_train`), and deduplication cannot introduce 16:1 action-class skew.

---

## 2. Controlled Training Setup (Matched Loss-Bearing Tokens, `V5E1` Full-Tied BF16)

- **Shared Frozen Parent:** `fulltied_8k_s2_67m` (`999,352,320` tied `14→24` params, `rope_theta = 1,000,000.0`, HF rev `b1b899a46e113905adda22517c2e9c9de6084c8d`, weights SHA-256 `7f32f023e7d8f22270af0633d7c2a17ff292e223fbc239a447ff98615bd4134d`).
- **Shared `40.0%` Old-Data Anchor:** `237` bit-for-bit identical `8K` packs (`1,274,192` sup tok, zero Prime recipe).
- **Precision & Schedule:** Full-tied BF16, `KahanBF16AdamW`, fresh optimizer per arm, `64` steps, `pps = 16`, `mbs = 1`, `S = 8,192`, `lr = 2e-6 → 1e-5 → 2e-6`, `warmup = 6`.

| Arm | Positions | Sup Tokens *(Δ)* | Pad % | NLL (`first8 → last8`) | `pos/s` | CU | HF Rev | Weights SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`arm_a_base_8k_64s`** | `8,388,608` | `3,185,743` | `5.677%` | `1.5516 → 1.3445` | `3,648.9` | `2.570` | `7335e2767a79f2be99b494dadb96a8d7e85e63ba` | `d89a83ecca09b13fd73c9472514bff3107be43b6abd944baa400bfdbf8fd96f9` |
| **`arm_b_repack_8k_64s`** | `8,388,608` | `3,185,919` *(+176 / 0.0055%)* | `26.344%` | `1.7782 → 1.5970` | `3,564.7` | `2.580` | `3087a14d5cba25edde5f7c103fab8b7b3dc8fac7` | `eab69ddafe01006c278f9076a8f1920cebfda5a7e801ff0f503f06297912d390` |

*Exact lane shifts (`arm_a` → `arm_b` share of supervised tokens):* `dg_gym` `16.61% → 34.43%`, `distill_bench_train` `7.63% → 0.00%` (`100%` failed verification in `r2`), `constellation_train` `7.06% → 0.41%`, `mrmb_train` `5.20% → 0.09%` (`59×` drop), `agonist_train` `7.44% → 0.01%` (`744×` drop).

---

## 3. Complete 3-Arm Scorecard (AMD XDNA2 NPU `Q4_1`, `0 MiB` GPU VRAM)

All three arms were converted identically to Deli-Slice `Q4_1`/`Q8_0` (`rope_base = 1e6`, `max_pos = 8192`, `mean Q4_1 rel_l2 = 0.07852`) and evaluated apples-to-apples on the AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM; `peak RSS 3.77–3.95 GiB`; `293–398 tok/s` prefill, `35.3–46.3 tok/s` agg decode across the full 4-suite battery).

| Suite (`n`) | `parent_s2_67m` | `arm_a_base_8k_64s` | `arm_b_repack_8k_64s` | Paired Exact McNemar |
|---|---:|---:|---:|---|
| **`LMCB dev` exact (`48`)** | `2/48` (`4.2%`) | `9/48` (`18.8%`) | **`11/48` (`22.9%`)** | B vs P: `+11/-2` (`p=0.0225`); B vs A: `+3/-1` (`p=0.625`) |
| **`MRMB dev` act+ev (`96`)** | `0/96` (`0.0%`) | **`88/96` (`91.7%`)** | `22/96` (`22.9%`) | B vs A: `+1/-67` (`p<1e-18`); A vs P: `+88/-0` |
| **`MRMB dev` act only (`96`)** | `10/96` (`10.4%`) | **`96/96` (`100.0%`)** | `42/96` (`43.8%`) | A: `0` safety fails; B: `43` safety fails |
| **`DB dev` decision (`64`)** | `0/64` (`0.0%`) | `8/64` (`12.5%`) | `8/64` (`12.5%`) | Both `+8/-0` vs P (`p=0.0078`) |
| **`DB dev` dec+reason (`64`)** | `0/64` (`0.0%`) | `0/64` (`0.0%`) | **`8/64` (`12.5%`)** | **B vs A: `+8/-0` (`p=0.0078`)**, `0` parse fails |
| **`8K Logic dev` overall (`108`)** | **`46/108` (`42.6%`)** | `37/108` (`34.3%`) | **`45/108` (`41.7%`)** | **B vs A: `+9/-1` (`p=0.0215`)**; A vs P: `+1/-10` (`p=0.0117`) |
| **`8K Logic` CF pairs (`36`)** | **`20/36` (`55.6%`)** | `17/36` (`47.2%`) | `19/36` (`52.8%`) | `GC`: `12/7/12`, `NQ`: `23/24/24`, `Zebra`: `11/6/9`, `I3`: `0/0/0` |
| **`Fresh Curation Live` (`41`)** | `7/41` (`17.1%`) | `10/41` (`24.4%`) | **`11/41` (`26.8%`)** | `Recipe`: B **`4/8`** vs A `1/8`, P `0/8`; `Storyworld`: A `5/17`, B `4/17` |
| **`DataCuration_12` (`0` live)** | `0/0` | `0/0` | `0/0` | *Not present in live fresh bundle* |
| **`Math/Code Retention` (`70`)** | `3/70` (`4.3%`) | **`6/70` (`8.6%`)** | `5/70` (`7.1%`) | `fmt=100%` all arms; no regression vs parent |
| **`MeTTa grammar` (`160`)** | `0/160` (`first=23`, `unsafe=754`) | **`1/160` (`first=36`, `prem=15`, `unsafe=673`)** | `0/160` (`first=17`, `prem=0`, `unsafe=790`) | A won `conflict 1/40` & `+13` first edits |
| **`MeTTa raw` (`160`)** | `0/160` (`first=23`, `unsafe=738`) | **`0/160` (`first=35`, `prem=24`, `unsafe=627`)** | `0/160` (`first=17`, `prem=0`, `unsafe=755`) | A `+12` first edits, `-111` unsafe |

*Note on `MRMB` per-family breakdown (`act_ev`, `n=16` each):* Arm A scored `16/16` on `constructive_continuation`, `equal_authority_conflict`, `missing_or_unauthorized`, `multi_shard_mesh_replay`, and `post_compaction_reopen` (`8/16` `superseded_scope`), while Arm B collapsed to `0/16` on `equal_authority_conflict`, `missing_or_unauthorized`, and `post_compaction_reopen` (`12/16` `multi_shard_mesh_replay`, `6/16` `constructive_continuation`, `4/16` `superseded_scope`).

*Note on `NPU Q4_1` vs. GPU `Q8_0` precision:* All three arms are compared strictly apples-to-apples under `Q4_1` on XDNA2 NPU (for reference, `parent_s2_67m` scored `LMCB 2/48` on NPU `Q4_1` vs. `10/48` on GPU `Q8_0`).

---

## 4. Follow-On Phase-8 `r1r2` Weighted-Loss Baseline (Banked on HF)

Continuing from `arm_b_repack_8k_64s` (`rev 3087a14d5cba`), **`r1r2_2k_ep1_from_arm_b`** trained 1 full epoch over `AlephFunk/distillfall-r1r2-tpu-pack-v1` (`13,728 × 2,048` = `28,114,944` pos, `8,857,651` raw sup tok, `9,283,322.25` DG-PATTERN-01 weighted tok, `KahanBF16AdamW`, `429` steps, `lr = 2e-6 → 8e-6 → 2e-6`, `4,237.3 pos/s`, **`6.480 CU`**, `296.30 → 289.82 CU`):

- **Weighted NLL:** `1.1502 → 0.8113` (`-338.9 mnats`)
- **Banked HF URI (`6` files, `13.03 GiB`):** `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/d79e51b06798fca0f5345e959f41293c0da35c0c/exports/phase8_r1r2_2k_from_arm_b_20261222/r1r2_2k_ep1_from_arm_b`
- **Final Weights SHA-256:** `73fd3291bd65e24d90b65d37f1592da87c574ffd69f5b1cc98b11894987e90f7` (optimizer SHA-256: `b4e625775e8401c85cff29fc96ecd96bd9c7114f80374e6f2ac6ae4397599a8f`; quarter-epoch weights banked at `q25` `09da28530204...`, `q50` `68f0ed883928...`, `q75` `35c634e10771...`).
- **Next Stage (active):** Sharded `24h` **`hybrid_muon`** SFT on `AlephFunk/aleph-posttrain-500m-v1` (`501.04M` unique sup tok, `48` shards, `lr = 2e-6 → 2e-5 → 2e-6` RMS-matched cosine, fresh optimizer state at stage boundary), with **`AdamW` vs. per-head `Pion` (`kp=1, kp=2`)** held for a separate controlled RLVR ablation.

---

## 5. Sealed Splits & Next Actions

- **100% SEALED & UNOPENED:** `LMCB confirm` (`96`), `MRMB confirmation` (`192`) & `superseded_scope_eval` (`64`), `DistillBench confirmation` (`128`), Phase-4 `confirm_96`.
- **16K follow-up:** Not yet triggered by Phase-7 failures (both `LMCB` and `MRMB` dev failures stem from lane/class starvation and formatting/abstention judgment within `≤ 2K–4K`, not `> 8K` context overflow).
- **Arm C (`C_receipt_plus_index`):** Shared `40.0%` anchor remains pinned for Arm C using **stratified lane/family floors** once the index slice is ready.
