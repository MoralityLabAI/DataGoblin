# BASIL-BPD-REPLICATION-02: Complete Forensic Audit, 3-Seed Factorial, Adequacy Gate & Competent-Baseline Ablations

**Branch:** `research/basil-bpd-replication-02` (branched from `MoralityLabAI/DataGoblin` `#340` @ `e7c0e6b1f2ac846965d951ca1d41977b2b3d6365`)  
**Preregistration freeze commit:** `b0ae605b` (committed prior to any new GPU eval, training, or confirmation run)  
**Base model:** `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` (`model.safetensors` SHA-256 `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92`)  
**Hardware:** Local RTX 5080 Laptop GPU via `vramorama` (`$0` paid compute) + AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM for NPU replay); zero sealed historical reserve access.

---

## Executive Verdicts

| Evaluation Tier | Classification | Key Evidence |
|---|---|---|
| **Dec-16 `#340` headline (`0/36 -> 4/36` BF16, `3/36` NPU)** | **`format/tag shortcut`** *(empty-reason `"admitted []"` noise + batch-shape flip)* | **`0/28`** non-empty canonical reason matches across every original arm, split, cap (`192`/`512`), and batch size (`12`/`6`). `always_admitted([])` scores `8/36 (0.2222)`. Changing only eval batching `bs=12 -> bs=6` on SHA-verified Dec-16 checkpoints flips `bpd_r1` **`0/36 -> 3/36`** (`p=0.109`) and `bpd_r2` **`4/36 -> 3/36`** (`p=0.389`); live XDNA2 NPU replay matched **`3/36`** (`0/28` non-empty). |
| **`pack_v1` 3-seed `180`-step 2×2 factorial (`30` runs, exact token parity)** | **`format/tag shortcut`** | **`BPD_fm` = `0.0093` (`0.00/142` non-empty)** **significantly *underperforms*** `U_unif` (`0.0333`, `p=0.0106`), `U_fm` (`0.0426`, `p=0.00091`), and `BPD_shuf_fm` (`0.0370`, `p=0.00149`), and ties `FormatOnly_unif` (`0.0074`, `p=1.000`). Uniform `U_fm` hits `4/36` on exposed `ood` (`ne=0, fa=11`) and `BPD_shuf_fm` hits `5/36` (`ne=0, fa=10`). `exact` tracks `fa_r` linearly; **`ruleflip = 0/12` across all 30 runs.** |
| **Competent `d=6,144` 3-seed paired `bpd_full` vs `vanilla_uniform` (`n=540`, `180` roots)** | **`inconclusive` / exact null (`REJECT` promotion)** | `bpd_full` **`0.1204 (SD=0.0210)`** vs `vanilla_uniform` **`0.1241 (SD=0.0546)`** (`Δ = -0.0037`, `26W/28L/486T`, exact McNemar `p=0.8919`, 2,000-rep root-cluster 95% CI **`[-0.0259, +0.0185]`**). Lower seed SD and lower mean FA (`0.0204 vs 0.0315`), but lower `reason_f1` (`0.285 vs 0.299`), `fresh_dev` (`0.293 vs 0.315`), and `confirm_ret_24` (`0.028 vs 0.056`). New-winner NPU parity skipped per preregistration. |
| **`d=6,144` `seed=2026` shuffled & component ablations** | **Sensitivity LR hurt; RTP/Contr hypothesis flagged** | **`bpd_shuf` (`30/180`)** and **`bpd_noDecW` (`33/180`, `dev=75/180`)** both beat `bpd_full` (`20/180`, `p=0.0414` / `0.0351`), while **`bpd_noRTP` (`12/180`)** and **`bpd_noContr` (`16/180`)** dropped below `vanilla_uniform` (`28/180`, `p=0.0070` / `0.0169`) — single-seed hypothesis requiring multi-seed confirmation before claiming. |

---

## 1. Dec-16 Forensic Audit & Reproduction (`pack_v1` SHA `8d47a1ed...`, Exposed)

Four design confounds were found in Dec-16 `basil_npu_and_bpd.py`:
1. **Steps/curriculum mismatch:** `std` ran `120` uniform steps; `bpd_r2` ran `120` uniform + `60` failure-mined steps (`180` total) with LR re-warm (`1e-4 -> 1.5e-5`) and no `std_r2` control.
2. **RNG mismatch:** `20261216 + (100 if use_bpd else 0)` and unseeded global RNG (incl. `loop_state_init="noise"` `s_0`).
3. **Bundled BPD changes:** sensitivity `lr_mult`, `decision_weight=2.5`, `safety_margin_weight=0.35` on `admitted_tok_ids=[409, 8807]`, `contraction_upweight=0.5`, and `0.25 * rtp_loss` on `layers["6"]`.
4. **Padding confound:** **`48.2%` (`1,744 / 3,618`)** of `decision_span` tokens were `<|pad|>`. (`dev_basil_lora_bpd_r2.jsonl` on disk was truncated at line 20; re-evaluated from verified `.safetensors`.)

| Arm & Hardware | Split | Dec-16 (`bs=12`) | Replay (`bs=6`) | `ne/28` | `disp` | `fa` | `fmt` | `"admitted []"` `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `vanilla_bf16` (GPU) | `dev` / `ood` | `0/36` / `0/36` | `0/36` / `0/36` | `0` / `0` | `0.000` / `0.000` | `0` / `0` | `0.000` / `0.000` | `1.000` |
| `vanilla_bf16` (`cap=512`, `bs=4`) | `ood` | — | `0/36` | `0` | `0.111` | `4` | `0.306` | `1.000` |
| `basil_1b_lora_std` (GPU) | `dev` / `ood` | `1/36` / `0/36` | `1/36` / `0/36` | `0` / `0` | `0.611` / `0.500` | `0` / `1` | `1.000` / `0.972` | `0.222` / `1.000` |
| `basil_1b_lora_bpd_r1` (GPU) | `dev` / `ood` | `1/36` / **`0/36`** | `2/36` / **`3/36`** | `0` / `0` | `0.500` / `0.583` | `4` / `3` | `0.972` / `1.000` | `0.403` / **`0.109`** |
| `basil_1b_lora_bpd_r2` (GPU) | `dev` / `ood` | `4/36` / **`4/36`** | `5/36` / **`3/36`** | `0` / `0` | `0.472` / `0.444` | `11` / `7` | `0.972` / `1.000` | `0.223` / **`0.389`** |
| `basil_1b_lora_bpd_r2` (`cap=512`, `bs=4`) | `ood` | — | `4/36` | `0` | `0.389` | `9` | `0.944` | `0.300` |
| `basil_1b_bpd_r2_npu` (XDNA2, `0 MiB` VRAM) | `ood` | `3/36` | **`3/36`** (exact IDs) | `0` | `0.361` | `10` | `0.917` | `0.618` |

---

## 2. Matched 3-Seed `180`-Step `pack_v1` 2×2 Factorial (`30/30` Runs)

Strict parity enforced: identical LoRA init per seed, continuous 180-step cosine LR (`2e-4 -> 2e-5`), shared `U_unif@120` failure-mined pool (`48/48`, `43/48`, `48/48` missed across seeds `2026/2027/2028`), exact supervised token parity within every `(seed, curriculum)`: `s2026` `unif=32,652` / `fm=32,463`, `s2027` `32,638` / `32,683`, `s2028` `32,904` / `33,154`. `FormatOnly_unif` used class-prior-matched deranged labels (`55/22/19`, `avg_r=0.896`, `exact_align=0`, `reason_ov=0`).

### Frozen `confirm_ood_180` (`SHA-256 770c68d5...`, `30/family`, `A=38, Q=35, R=107`)

| Arm | Mean Exact (SD) | Range | `ne/142` | `f1` | `disp` | `fa_r` | `ret_24` | Exposed `ood` (`s26/27/28`) |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `BPD_noMargin_fm` | `0.0759 (0.0578)` | `0.011–0.122` | `0.00` | `0.110` | `0.433` | **`0.256`** | `0.042` | `[4, 1, 4]` (`ne=[1,0,0]`) |
| `BPD_noDecW_fm` | `0.0555 (0.0338)` | `0.033–0.094` | `1.00` | `0.107` | `0.485` | `0.172` | `0.028` | `[2, 3, 4]` (`ne=[0,0,1]`) |
| `BPD_noContr_fm` | `0.0463 (0.0231)` | `0.028–0.072` | `1.00` | `0.109` | `0.437` | `0.115` | `0.056` | `[1, 0, 0]` (`ne=[0,0,0]`) |
| `U_fm` *(strongest ctrl)* | `0.0426 (0.0599)` | `0.000–0.111` | `0.00` | `0.110` | `0.467` | `0.169` | `0.042` | **`[4, 1, 0]`** (`ne=[0,0,0]`) |
| `BPD_shuf_fm` | `0.0370 (0.0641)` | `0.000–0.111` | `0.33` | `0.073` | `0.480` | `0.143` | `0.028` | **`[5, 0, 0]`** (`ne=[0,0,0]`) |
| `U_unif` | `0.0333 (0.0441)` | `0.000–0.083` | `1.00` | `0.094` | `0.498` | `0.095` | `0.042` | `[0, 1, 0]` (`ne=[0,0,0]`) |
| `BPD_unif` | `0.0296 (0.0280)` | `0.000–0.056` | `0.67` | `0.084` | `0.533` | `0.072` | `0.028` | `[1, 0, 0]` (`ne=[1,0,0]`) |
| `BPD_noRTP_fm` | `0.0241 (0.0128)` | `0.017–0.039` | `0.67` | `0.086` | `0.478` | `0.074` | `0.042` | `[3, 0, 1]` (`ne=[0,0,0]`) |
| **`BPD_fm`** | **`0.0093 (0.0064)`** | `0.006–0.017` | **`0.00`** | `0.057` | `0.465` | `0.041` | `0.028` | `[1, 0, 0]` (`ne=[0,0,0]`) |
| `FormatOnly_unif` | `0.0074 (0.0032)` | `0.006–0.011` | `0.00` | `0.032` | `0.504` | `0.050` | `0.028` | `[0, 0, 2]` (`ne=[0,0,0]`) |

### Key Paired Root-Cluster Comparisons (`confirm_ood_180`, `n=540` pairs, `180` roots)
- `BPD_fm − U_unif`: **`-0.0241`**, CI95 **`[-0.0389, -0.0093]`**, `5W/18L/517T`, `p=0.010622`
- `BPD_fm − U_fm`: **`-0.0333`**, CI95 **`[-0.0556, -0.0130]`**, `5W/23L/512T`, `p=0.000912`
- `BPD_fm − BPD_shuf_fm`: **`-0.0278`**, CI95 **`[-0.0444, -0.0111]`**, `3W/18L/519T`, `p=0.001490`
- `BPD_fm − FormatOnly_unif`: `+0.0019`, CI95 `[-0.0093, +0.0148]`, `5W/4L/531T`, `p=1.000000`
- `BPD_unif − U_unif`: `-0.0037`, CI95 `[-0.0222, +0.0130]`, `12W/14L/514T`, `p=0.845019`
- `U_fm − U_unif`: `+0.0093`, CI95 `[-0.0093, +0.0278]`, `20W/15L/505T`, `p=0.499560`
- **Diagnostics:** `ruleflip_pairs_24` **`pair_both_exact = 0/12`** on all 30 runs; `cap=512` (`s2026`): `U_unif=0 (ne=0)`, `U_fm=2 (ne=0)`, `BPD_fm=0 (ne=0)`, `FormatOnly_unif=1 (ne=0)`.
- **Takeaway:** `safety_margin_weight=0.35` suppresses `"admitted []"` guesses (`BPD_noMargin_fm` `0.0759, fa_r=0.256` vs `BPD_fm` `0.0093, fa_r=0.041`), which drove the entire apparent exact-match variation at `180` steps.

---

## 3. Baseline Adequacy Gate: Nested Balanced `96 → 384 → 1,536 → 6,144` Roots

Verifier-checked nested datasets (`nested_train_6144` SHA `c19de87a...`, disjoint `fresh_dev_180` SHA `3835e0bf...`), exact `1/3:1/3:1/3` balance (`66.67%` non-empty reasons), `0` overlap with `pack_v1`/`confirm_ood_180`/`diag_*`, `pad_weight=0.0` (keeps `<|im_end|>` at `1.0`).

| Dose / Steps | Sup. Tok | `train_96` (`ne`, `fa`) | **`fresh_dev_180` (`ne`, `f1>0`, `f1`, `disp`, `fa`)** | `"admitted []"` `p` |
|---|---:|---|---|---:|
| `vanilla_bf16` | `0` | `0/96` (`0/64`, `0`) | `0/180` (`0/120`, `0`, `0.000`, `0.000`, `0`) | `1.000` |
| `96` / `192` | `34,794` | `7/96` (`0/64`, `15`) | `9/180` (`0/120`, `0`, `0.233`, `0.300`, `21`) | `0.687` |
| `384` / `384` | `70,594` | `7/96` (`2/64`, `4`) | `13/180` (`3/120`, `9`, `0.110`, `0.417`, `2`) | `0.00035` |
| `1,536` / `768` | `140,530` | `5/96` (`5/64`, `0`) | `14/180` (`14/120`, `28`, `0.128`, `0.444`, `1`) | `1.000` |
| **`6,144` / `1,800`** | **`330,840`** | **`24/96` (`19/64`, `0`)** | **`52/180` (`41/120`, `65/120`, `0.378`, `0.528`, `0`)** | **`3e-6` (`11/11`)** |

*CPU non-neural `tfidf_logreg_multilab` scaling:* `fresh_dev_180`: `96→15.6%`, `384→40.6%`, `1,536→67.2%`, `6,144→80.6% (ne=88/120, fa=13)`; `confirm_ood_180@6144`: **`87/180 = 0.4833 (ne=57/142, f1=0.6944, fa=16)`**.

---

## 4. Competent `d=6,144` (`1,800` Steps, `330,840` Non-Pad Tokens): 3-Seed Paired Comparison

| Seed | `vanilla_uniform` `dev` / **`confirm_ood_180`** (`ne`, `f1`, `fa`, `ret`) | `bpd_full` `dev` / **`confirm_ood_180`** (`ne`, `f1`, `fa`, `ret`) | Paired `Δ` (McNemar `p`) |
|---|---|---|---:|
| `2026` | `52/180` / `28/180` (`24`, `0.332`, `0`, `2/24`) | `47/180` / `20/180` (`18`, `0.283`, `0`, `1/24`) | `-0.0444` (`6W/14L`, `0.115`) |
| `2027` | `46/180` / `11/180` (`9`, `0.233`, `0`, `1/24`) | `56/180` / `19/180` (`14`, `0.279`, `7`, `0/24`) | `+0.0444` (`9W/1L`, `0.021`) |
| `2028` | `72/180` / `28/180` (`16`, `0.333`, `17`, `1/24`) | `55/180` / `26/180` (`21`, `0.294`, `4`, `1/24`) | `-0.0111` (`11W/13L`, `0.839`) |
| **3-seed Mean (SD)** | **`0.315` / `0.1241 (0.0546)`** (`16.3`, `0.299`, `0.032`, `0.056`) | **`0.293` / `0.1204 (0.0210)`** (`17.7`, `0.285`, `0.020`, `0.028`) | **`-0.0037` (`26W/28L/486T`, `p=0.892`)** |

- **2,000-rep root-cluster bootstrap 95% CI:** **`[-0.0259, +0.0185]`** (`REJECT` promotion; winner NPU parity skipped per preregistration).
- Single-seed fragility is striking (`s2027` alone looked `+0.0444, p=0.021`, reversed by `s2026` `-0.0444` and `s2028` `-0.0111`).
- Diagnostics across all 3 seeds: `diag_perm_24 = 0/24` (all 6 runs; `ignored_exact=1–3`); `diag_rename_24 = 0–1/24`; `diag_ruleflip_24` `pair_both_exact = 0/12` (all 6 runs; `dir=1/12` on `vanilla s2028`, `bpd_full s2027`).

---

## 5. Competent `d=6,144` (`seed=2026`) Shuffled & Component Ablations

| Arm (`d=6144, s=1800, s2026`) | `fresh_dev_180` (`ne`) | **`confirm_ood_180`** (`ne`, `f1`, `fa`, `p_emp`) | `ret_24` | `Δ vs vanilla` (CI95, `p`) | `bpd_full − arm` (CI95, `p`) |
|---|---:|---|---:|---|---|
| **`bpd_noDecW`** | **`75/180 (51)`** | **`33/180 (0.1833)`** (`24`, `0.350`, `8`, `0.0023`) | `0/24` | `+0.0278` (`[-0.0278, +0.0889]`, `0.458`) | **`-0.0722`** (`[-0.1389, -0.0111]`, **`0.035`**) |
| **`bpd_shuf`** | **`65/180 (46)`** | **`30/180 (0.1667)`** (`23`, `0.347`, `3`, `0.0008`) | `1/24` | `+0.0111` (`[-0.0278, +0.0556]`, `0.791`) | **`-0.0556`** (`[-0.1056, -0.0111]`, **`0.041`**) |
| `vanilla_uniform` | `52/180 (41)` | `28/180 (0.1556)` (`24`, `0.332`, `0`, `0.0017`) | **`2/24`** | — | `-0.0444` (`[-0.0944, 0.0000]`, `0.115`) |
| `bpd_full` | `47/180 (42)` | `20/180 (0.1111)` (`18`, `0.283`, `0`, `0.0436`) | `1/24` | `-0.0444` (`[-0.0944, 0.0000]`, `0.115`) | — |
| `bpd_noMargin` | `52/180 (44)` | `20/180 (0.1111)` (`12`, `0.288`, `2`, `0.0001`) | `0/24` | `-0.0444` (`[-0.1000, +0.0111]`, `0.185`) | `+0.0000` (`[-0.0500, +0.0500]`, `1.000`) |
| `bpd_noContr` | `33/180 (27)` | `16/180 (0.0889)` (`14`, `0.244`, `0`, `0.0436`) | `1/24` | `-0.0667` (`[-0.1167, -0.0167]`, `0.017`) | `+0.0222` (`[-0.0278, +0.0722]`, `0.503`) |
| `bpd_noRTP` | `29/180 (29)` | `12/180 (0.0667)` (`12`, `0.195`, `0`, `1.0000`) | `0/24` | `-0.0889` (`[-0.1500, -0.0278]`, `0.007`) | `+0.0444` (`[0.0000, +0.0889]`, `0.096`) |

**Key mechanistic takeaways (caveat: single seed `2026`):**
1. **BPD's sensitivity `lr_mult` allocation did not outperform random permutation** (`bpd_shuf` beat `bpd_full` by `+0.0556`, `p=0.0414`).
2. **Upweighting decision tokens (`dec_w=2.5`) hurt `bpd_full`** relative to uniform reasoning/decision weighting (`bpd_noDecW` `75/180` dev, `33/180` OOD, `p=0.0351`, though with `fa: 0 -> 8`).
3. **Dropping `RTP` (`12/180`, `p=0.007` vs vanilla) or `contraction_weight` (`16/180`, `p=0.017` vs vanilla) hurt on `seed=2026`** — a concrete multi-seed hypothesis (`uniform + RTP + contraction`, without `dec_w=2.5` or sensitivity `lr_mult`) for any future follow-up; **not** promoted here without 3-seed confirmation.

---

## 6. Artifacts & Verification

All receipts are `<= 100 MB` (`10.89 MB` total), local paths scrubbed, integrity-hashed in `SHA256SUMS.txt`:
- `PREREGISTRATION.md`, `frozen_pack_manifest.json`, `nested_dose_manifest.json`
- `repro_dec16_report.json`, `repro_npu_report.json`, `adequacy_gate_report.json`
- `factorial_v1_train_manifest.json`, `factorial_v1_diagnostics_report.json`, `factorial_v1_confirm_report.json`
- `bpd_vs_vanilla_d6144_s1800_3seed_report.json`, `bpd_ablations_d6144_s2026_report.json`
- `ablation_table.csv` (`56` rows), `summary.json`, `per_case_receipts/` (incl. `factorial_v1/`, `bpd_cmp_d6144/`, `bpd_ablations_d6144/`), `SHA256SUMS.txt`
- Harness: `src/datagoblin/datacuration_bench/{replication_02_packs.py,replication_02.py,nested_dose_packs.py,adequacy_gate.py}`
