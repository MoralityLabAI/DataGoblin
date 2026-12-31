# BASIL-BPD-REPLICATION-02: Isolating the December 16 Training Signal

**Branch:** `research/basil-bpd-replication-02` (branched from `MoralityLabAI/DataGoblin` `#340` @ `e7c0e6b1f2ac846965d951ca1d41977b2b3d6365`)  
**Preregistration freeze commit:** `b0ae605b` (committed prior to any new GPU eval, training, or confirmation run)  
**Base model:** `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` (`model.safetensors` SHA-256 `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92`)  
**Hardware:** Local RTX 5080 Laptop GPU via `vramorama` (`$0` paid compute) + AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM for NPU replay); zero sealed historical reserve access.

---

## Executive Verdict

| Claim Evaluated | Classification | Evidence Summary |
|---|---|---|
| **Dec-16 `DataGoblin #340` headline (`0/36 -> 4/36` BF16, `3/36` NPU)** | **`format/tag shortcut`** *(empty-reason `"admitted []"` noise + eval batch-shape flip)* | **0/28** non-empty canonical reason matches across every original arm, split, cap (`192`/`512`), and batch size (`12`/`6`). `always_admitted([])` scores `8/36 (0.2222)` on exposed `ood` (`2×` `bpd_r2`'s `4/36`). Switching **only** eval batching `bs=12 -> bs=6` on the exact SHA-256-verified Dec-16 checkpoints flips `bpd_r1` **`0/36 -> 3/36`** (`empty_p=0.109`) and `bpd_r2` **`4/36 -> 3/36`** (`empty_p=0.389`). |
| **Competent `d=6,144` matched BPD vs uniform LoRA (`seed=2026`, `330,840 == 330,840` non-pad tokens)** | **`inconclusive` (negative point estimate; `REJECT` promotion)** | Once uniform rank-16 LoRA learns real multi-family rules (`41/120` non-empty exact on `fresh_dev_180`, `fa=0`, `p=3e-6`), **`bpd_full` trails `vanilla_uniform`**: `confirm_ood_180` **`20/180 (0.1111)` vs `28/180 (0.1556)`** (`Δ = -0.0444`, `6W/14L/160T`, exact McNemar `p=0.1153`, 2,000-rep root-cluster 95% CI **`[-0.0944, 0.0000]`**), `ne_exact` **`18/142` vs `24/142`**, `reason_f1` `0.2828` vs `0.3319`, `confirm_ret_24` `1/24` vs `2/24`, `fa=0` both. Labeled `inconclusive` relative to the preregistered 3-seed gate because wrap-up stopped after `seed=2026` (`n=1` paired seed); **no BPD advantage observed, NPU parity skipped per preregistration.** |

---

## 1. Forensic Audit & Reproduction of Dec-16 (`pack_v1`, Exposed `n=36`)

Original `pack_v1` SHA-256 reproduced identically: `8d47a1ed3d5e39940608feaf82941d462b97e2f157abd8ea4e69a798090e51d5` (`train=96`, `dev=36`, `ood=36`, `retention=12`). Saved LoRA weights matched Dec-16 SHA-256 bit-for-bit (`std`: `e4fbf0bb...`, `bpd_r1`: `2471b877...`, `bpd_r2`: `a736f2cf...`).

### Four Dec-16 Confounds Identified Before Training
1. **Step/curriculum mismatch:** `std` ran `120` uniform steps; `bpd_r2` ran `120` uniform + `60` failure-mined steps (`180` total) with LR re-warm (`1e-4 -> 1.5e-5`) and no `std_r2` control.
2. **RNG mismatch:** Batch order used `20261216 + (100 if use_bpd else 0)` and global unseeded RNG (including `loop_state_init="noise"` `s_0`).
3. **Bundled BPD changes:** Sensitivity `lr_mult [0.5, 1.8]`, `decision_weight=2.5`, `safety_margin_weight=0.35` on `admitted_tok_ids=[409, 8807]`, `contraction_upweight=0.5`, and `0.25 * rtp_loss` on `layers["6"]` toggled simultaneously.
4. **Padding confound:** **`48.2%` (`1,744 / 3,618`)** of `decision_span` tokens weighted by `decision_weight=2.5` and penalized by `safety_margin_weight=0.35` were `<|pad|>` tokens. (`dev_basil_lora_bpd_r2.jsonl` on disk was also truncated at line 20; re-evaluated cleanly from the verified `.safetensors`.)

### Dec-16 Original vs Exact-Checkpoint Replay (`bs=6` / `cap=512` `bs=4`, `seed=42`, `eb_t030`)

| Arm & Hardware | Split | Dec-16 (`bs=12`) Exact | Replay (`bs=6`) Exact | `ne_exact` | `f1>0` | `disp` | `fa` | `fmt` | `"admitted []"` `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla_bf16` (GPU) | `exposed_dev` | `0/36` | `0/36` | `0/28` | `0/28` | `0.0000` | `0` | `0.0000` | `1.000` |
| `vanilla_bf16` (GPU) | `exposed_ood` | `0/36` | `0/36` | `0/28` | `0/28` | `0.0000` | `0` | `0.0000` | `1.000` |
| `vanilla_bf16` (GPU, **`cap=512`**) | `exposed_ood` | — | `0/36` | `0/28` | `0/28` | `0.1111` | `4` | `0.3056` | `1.000` |
| `basil_1b_lora_std` (GPU) | `exposed_dev` / `ood` | `1/36` / `0/36` | `1/36` / `0/36` | `0/28` / `0/28` | `0` / `0` | `0.6111` / `0.5000` | `0` / `1` | `1.0000` / `0.9722` | `0.222` / `1.000` |
| `basil_1b_lora_bpd_r1` (GPU) | `exposed_dev` / `ood` | `1/36` / **`0/36`** | `2/36` / **`3/36`** | `0/28` / `0/28` | `0` / `0` | `0.5000` / `0.5833` | `4` / `3` | `0.9722` / `1.0000` | `0.403` / **`0.109`** |
| `basil_1b_lora_bpd_r2` (GPU) | `exposed_dev` / `ood` | `4/36` / **`4/36`** | `5/36` / **`3/36`** | `0/28` / `0/28` | `0` / `0` | `0.4722` / `0.4444` | `11` / `7` | `0.9722` / `1.0000` | `0.223` / **`0.389`** |
| `basil_1b_lora_bpd_r2` (GPU, **`cap=512`**) | `exposed_ood` | — | `4/36` | `0/28` | `0/28` | `0.3889` | `9` | `0.9444` | `0.300` |
| `basil_1b_bpd_r2_npu` (**XDNA2 NPU, `0 MiB` VRAM**) | `exposed_ood` | `3/36` | **`3/36`** (exact 3 IDs) | `0/28` | `0/28` | `0.3611` | `10` | `0.9167` | `0.618` |

*Truncation finding:* `vanilla_bf16` recovered `11/36 (30.6%)` valid JSON at `cap=512` (`mean_tok=444.47`), confirming partial truncation at `cap=192`, but remained `0/36` exact. `bpd_r2` stayed at `mean_tok=38.44` (`0/28` non-empty reason matches).  
*Original Dec-16 shortcut baselines (`exposed_ood`):* `always_admitted([]) = 8/36 (0.2222)`, `family_majority = 9/36 (0.2500)`, `tag_only_logreg = 10/36 (0.2778)`, `tfidf_logreg_multilab = 9/36 (0.2500, ne=7/28, fa=0)`.

---

## 2. Baseline Adequacy Gate: Nested Balanced `96 → 384 → 1,536 → 6,144` Roots

Generated verifier-checked, strictly nested datasets (`nested_train_6144` SHA-256 `c19de87aedc449394c46b1595f232be36516b427d58e31e7d644e29333cda0e3`; disjoint `fresh_dev_180` SHA-256 `3835e0bfc2371de5bae6f18e0262aed9fb713286344cc00a0ec42884479585f5`). Every dose prefix is **exactly class-balanced `1/3 : 1/3 : 1/3`** (`66.67%` non-empty reason supervision), `100%` oracle-verified, `0` root/payload overlap with `pack_v1`, `confirm_ood_180`, and `diag_*`. All `31/31` reason codes appear from dose `384` onward. Training masked trailing `<|pad|>` (`pad_weight=0.0`, keeping `<|im_end|>` at `1.0`), uniform rank-16 LoRA (`alpha=32`, `57` modules, `bs=4`, `lr=2e-4`, `15%` retention replay, `eb_t030`, `cap=192`, `seed=2026`).

| Dose / Steps | Sup. Non-Pad Tok | `train_96` Exact (`ne`, `f1`, `fa`) | **`fresh_dev_180` Exact (`ne`, `f1>0`, `f1`, `disp`, `fa`)** | `"admitted []"` Prec / `p` | `fmt` | `ret_12` |
|---|---:|---|---|---|---:|---:|
| `vanilla_bf16` (`0`) | `0` | `0/96` (`0/64`, `0.000`, `0`) | `0/180` (`0/120`, `0`, `0.000`, `0.000`, `0`) | — | `0.000` | `0/12` |
| `96` / `192` | `34,794` | `7/96` (`0/64`, `0.229`, `15`) | `9/180` (`0/120`, `0`, `0.233`, `0.300`, `21`) | `0.687` | `0.928` | `0/12` |
| `384` / `384` | `70,594` | `7/96` (`2/64`, `0.122`, `4`) | `13/180` (`3/120`, `9`, `0.110`, `0.417`, `2`) | `0.00035` | `0.950` | `0/12` |
| `1,536` / `768` | `140,530` | `5/96` (`5/64`, `0.104`, `0`) | `14/180` (`14/120`, `28`, `0.128`, `0.444`, `1`) | `1.000` (0 pred) | `0.900` | `0/12` |
| **`6,144` / `1,800`** | **`330,840`** | **`24/96` (`19/64`, `0.328`, `0`)** | **`52/180` (`0.289`, `41/120`, `65/120`, `0.378`, `0.528`, `0`)** | **`11/11 = 100%`, `p=3e-6`** | **`0.989`** | `0/12` |

- `d6144` learned **all 6 families** (`atlas=0.467`, `split_custody=0.433`, `lean_vac=0.300`, `sep_cons=0.200`, `sat_cond=0.167`, `lean_prov=0.167`) and **`10` distinct exact non-empty canonical codes**: `bound_regression`, `compiler_trust_required`, `consortium_exceptional_locus`, `det_negative_quantization_cliff`, `historical_receipt_only`, `loci_regression`, `missing_custody_fields`, `non_train_split`, `root_split_collision`, `saddle_node_ghost_escalation`.
- `d6144` `fresh_dev_36_cap512`: `14/36 (0.3889)`, `disp=0.5833`, `f1=0.4028`, `fmt=1.0`, `fa=0`, `ne=11` (`0` cap-192 truncations at `192`).
- *Raw threshold transparency:* `adequacy_gate_report.json` logged `passed: false` solely because the script's ad-hoc overall cutoff `exact >= 0.45` penalized the conservative `11/60` admitted recall (`41/60` admitted items routed to `rejected` for `0/180` false admits); `non_empty_gold_exact = 41/120 (34.2%)` exceeded `>= 24/120` by `1.7×` at `empty_p = 3e-6`.
- *Non-neural `tfidf_logreg_multilab` scaling comparator (`fresh_dev_180`):* `96→15.6% (ne=9/120)`, `384→40.6% (47/120)`, `1,536→67.2% (69/120)`, `6,144→80.6% (88/120, fa=13)`.

---

## 3. Matched BPD vs Competent Vanilla LoRA (`d=6,144`, `1,800` Steps, `seed=2026`)

Exact parity enforced: identical LoRA init (`seed=2026`), identical 7,200-draw sequence & noise seeds, identical `pad_weight=0.0` masking, **`330,840 == 330,840` non-pad supervised tokens**, identical `eb_t030` decoding (`cap=192`, `seed=42`, `bs=6`), identical `15%` retention replay. `bpd_full` applied sensitivity `lr_mult [0.5, 1.8]` (mean-normalized `1.0`, top-5 `layers.7–8` at `1.4944`), `rtp_w=0.25` (`mean_rtp=0.01059`), `contr_w=0.5` (`mean_contr=0.16292`), `dec_w=2.5` (non-pad only), and `margin_w=0.35` (non-pad only).

### Frozen `confirm_ood_180` (`SHA-256 770c68d5...`, `30/family`, `admitted=38`, `quarantined=35`, `rejected=107`) & `confirm_retention_24`

| Arm (`d=6144, s=1800, s2026`) | `fresh_dev_180` Exact (`ne`, `f1`) | **`confirm_ood_180` Exact (`ne`, `f1>0`, `f1`, `disp`, `fa`)** | `"admitted []"` Prec / `p` | `pred_disp` (`A/Q/R/Inv`) | `confirm_ret_24` |
|---|---|---|---|---|---:|
| **`vanilla_uniform`** | **`52/180`** (`41/120`, `0.3778`) | **`28/180 (0.1556)`** (`24/142`, `75/142`, `0.3319`, `0.5722`, `0`) | `4/4 = 100%` / `0.0017` | `4 / 58 / 116 / 2` | **`2/24 (0.0833)`** |
| **`bpd_full`** | `47/180` (`42/120`, `0.3494`) | `20/180 (0.1111)` (`18/142`, `66/142`, `0.2828`, `0.5056`, `0`) | `2/2 = 100%` / `0.0436` | `2 / 38 / 138 / 2` | `1/24 (0.0417)` |
| *CPU `always_admitted([])`* | *`60/180` (`0/120`, `0.3333`)* | *`38/180 (0.2111)` (`0/142`, —, `0.2111`, `0.2111`, `142`)* | — | — | — |
| *CPU `tag_only_logreg@6144`* | *`66/180` (`6/120`, `0.3667`)* | *`48/180 (0.2667)` (`10/142`, —, `0.2667`, `0.3222`, `112`)* | — | — | — |
| *CPU `tfidf_logreg_multilab@6144`* | *`145/180` (`88/120`, `0.8556`)* | *`87/180 (0.4833)` (`57/142`, —, `0.6944`, `0.7833`, `16`)* | — | — | — |

- **Paired comparison (`bpd_full − vanilla_uniform`, `confirm_ood_180`, `n=180` roots):**
  - Exact delta: **`-0.0444`** (`-8` exact, `-6` non-empty exact, `-9` `f1>0`, `-0.0491` F1, `-0.0666` disp, `0` FA diff, `-1` retention).
  - **`6` wins / `14` losses / `160` ties**; exact two-sided McNemar `p = 0.115318`; **2,000-rep root-cluster bootstrap 95% CI: `[-0.0944, 0.0000]`**.
- **Safety-margin side effect:** `bpd_full`'s margin/decision weighting shifted predictions further into `rejected` (`116 -> 138`), cutting `quarantined` true-positive recall from **`21/35 -> 10/35`** and `admitted` recall from **`4/38 -> 2/38`** without improving false admits (already `0/180` for `vanilla_uniform`).
- **Diagnostic suites (`d=6144, s=1800, seed=2026`):**
  - `diag_perm_24`: both `0/24` following explicit label-bijection override (`ignored_exact=1/24`, `ignored_disp=11/24` vanilla vs `12/24` bpd_full).
  - `diag_rename_24`: `vanilla_uniform` `0/24` (`f1=0.0`, `disp=0.500`, `fmt=0.958`); `bpd_full` `1/24` (`f1=0.111`, `disp=0.500`, `fmt=1.000`). Both rely strongly on literal key/tag names.
  - `diag_ruleflip_24`: both `pair_both_exact=0/12`, `clean_exact=0/12`, `dir=0/12` (`flipped_exact=3/12` vanilla vs `2/12` bpd_full, due to conservative `rejected` default).

---

## 4. Scope Stopped at Wrap-Up & Negative Findings

Because the session wrapped up immediately after `bpd_full` vs `vanilla_uniform` (`d=6144, s=1800, seed=2026`) completed:
- **Not run:** paired seeds `2027` and `2028`, `bpd_shuf`, single-component BPD ablations (`noRTP`, `noContr`, `noDecW`, `noMargin`), and the `180`-step `pack_v1` 2×2 factorial (superseded scientifically once Dec-16 replay proved `0/28` non-empty reason matches and `bs=12 -> bs=6` flipped `bpd_r1` `0/36 -> 3/36`).
- **Promotion / NPU parity:** `bpd_full` failed promotion (negative delta `-0.0444`, upper CI `0.0000`), so **live XDNA2 NPU parity for a new winner was skipped per preregistration.**
- **Bottom line:** Basil-1B *can* learn real, zero-false-admit canonical reason codes when trained on balanced verifier-generated data (`6,144` roots), though it still trails a non-neural TF-IDF linear baseline (`87/180 = 0.4833`, `fa=16`) and relies on literal keys/default-reject conservatism. The December 16 `0/36 -> 4/36` BPD gain did not survive forensic audit or matched comparison above a competent baseline.

---

## 5. Artifacts & Independent Replay

Committed in `reports/basil_bpd_replication_02/` (all `<= 100 MB`, local paths scrubbed, verified via `SHA256SUMS.txt`):
- `PREREGISTRATION.md`, `frozen_pack_manifest.json`, `nested_dose_manifest.json`
- `repro_dec16_report.json`, `repro_npu_report.json`, `adequacy_gate_report.json`, `bpd_vs_vanilla_d6144_s1800_report.json`
- `ablation_table.csv`, `summary.json`, `per_case_receipts/` (50 `.jsonl` / train-log receipts), `SHA256SUMS.txt`
- Harness code: `src/datagoblin/datacuration_bench/{replication_02_packs.py,replication_02.py,nested_dose_packs.py,adequacy_gate.py}`
