# Aleph-A-1B Interface Factorial (Phase 0) & BF16 BPD Isolation Gate (Step 1) — Negative Result & STOP Verdict

- **Date:** 2026-12-21
- **Verdict:** **`STOP` — BANK NEGATIVE BEFORE SCALING TO LIVE RLVR**
  - **Background coordinator default:** Keep **`cheap_rules`** as default.
  - **Tool-use specialist:** Keep frozen **`nrlm_rlvr_v2_on_abf16k`** (`77768305849b`) as the `nano-rlm` specialist.
  - **Sealed confirmation split (`confirm_96`, `8` fresh projects `pgws_confirm_000..007`, SHA-256 `ebce76a606e7120528be214e5c4a5c9c3e8983f2bbfd7080588041e4aca17dfc`):** **PRESERVED 100% SEALED & UNOPENED** because Step 1 failed its qualification gate.
- **Common frozen parent (all arms):** `nrlm_sft_on_abf16k` (adapter SHA-256 `8200dc10593ce9c078c95801864e13909c97f8ae253c44717054b0314f4afd33`, merged over `shard_104` → `s1v4_100m_final` → `stage1_v5_abf8k_s1_final` → `stage1_v5_abf16k_s2_16m_final`).
- **Compute spent:** **`0.00 CU` TPU / `$0.00` Tinker** (local RTX 5080 Laptop GPU `16 GiB`, all GPU workloads scheduled via `vramorama`; active external AMD XDNA2 NPU session left completely undisturbed).

---

## Executive Summary

1. **Phase 0 (`2×2` Interface Factorial on Fresh `PG-RWS-03` `dev` + `14K` Cluttered Workspaces — Formatting 100% Solved, Judgment Isolated):**
   - Keeping the compiled Rust Pocket Goblin ACP gate (`goblin-gdk --acp`) active on every call, combining **deterministic rules shortlisting + GBNF JSON grammar** (`both_format_and_shortlist`) eliminated **`100%` of malformed outputs and unauthorized citations** (`gate_accepted`: `15/36 → 36/36` on `dev_std_36`, and `1–2/12 → 12/12` on `dev_14k_12` for both `aleph_sft` and `aleph_rlvr_v2`), while cutting `14K` `p50` latency **`2.4×`** (`1,900 ms → 733 ms`).
   - However, fixing formatting did **not** fix judgment on frozen adapters: `format_only` collapsed to constant `abstain` (`12/12` abstention, `0/16` retrieval), and `both_format_and_shortlist` collapsed to constant `select []` (`6/36` exact on `dev_std_36`, `2/12` exact on `dev_14k_12`, `0` malformed, `100%` pure `wrong_decision` misses). This cleanly isolated pure decision failures for Step 1.

2. **RTX 5080 BF16 VRAM Audit (Zero Silent Quantization, Zero CPU Offload):**
   - **`full_weight_bf16` (`1,654,753,280` unrolled params + AdamW): DOES NOT FIT (`fits = False`).** Reaches `16,089.0 MiB` peak allocated / `16,102.0 MiB` peak reserved before 24-layer activations or FP32 master weights, spilling past physical `16,003 MiB` VRAM into WDDM host RAM.
   - **`adapter_only_bf16_base_fp32_master_lora` + GPU-resident FP32 BPD hook: FITS (`fits = True`).** Peak allocated VRAM is **`3,829.1 MiB`** (`4,388.0 MiB` reserved) at `S = 2,048` and **`4,320.9 MiB`** (`4,820.0 MiB` reserved) at `S = 4,096`, with explicit FP32 master weights, FP32 AdamW moments, FP32 GPU-resident BPD buffers (`16,384 B`), and frozen BF16 base weights (no silent quantization or CPU offload).

3. **Step 1 BPD Isolation — Decisive Negative (`STOP` Before Live RLVR Scaling):**
   - Fitting a single narrow BPD steering direction (`missing/conflicting-evidence abstention` vs. `valid scope override`) strictly on `PG-RWS-03` `train` roots (`32` vs. `32`) at the causal `"decision":"` token surfaced `slot = 20` (**Visit 2**, end of recurrent core; `98.44%` 2-fold train CV, Fisher `5.4283`), paired with an exact orthogonal norm/RMS-matched sham via `BPD/mechinterp/bpd/nulls.py::sample_rms_matched_read_rotations` (`cos = 0.0`, `||v_target|| = ||v_sham|| = 1.0`, `RMS_rot = 90.19862`).
   - **Zero-update held-out `dev` causal activation intervention FAILED:** Injecting `±2.0` or `±5.0` along `v_target` at `slot 20` shifted `log P(abstain) - log P(select)` by only `+0.0156..+0.0469` nats vs. norm-matched sham `+0.0104..+0.0417` nats (no causal readout specificity over sham).
   - **Capacity-matched 3-arm update on ONE shared verified batch (`120` examples, `60` steps, `17,727,488` trainable params/arm) FAILED:**
     - **`bpd_targeted`** (`bd615a9d9920`) scored **`8/48 (16.7%)`** on targeted `dev_48`, **significantly WORSE than unsteered `bpd_off`** (`d9c840897d96`, **`19/48 [39.6%]`**, **`-22.92 pp`, `0` wins vs. `11` losses, McNemar exact `p = 0.000977`**) — primarily crushing `missing_rights_abstain` from `12/16 → 3/16` (`p = 0.0039`).
     - **`bpd_targeted` vs. `bpd_sham`** (`11cca861273b`, `5/48 [10.4%]`) was **not statistically significant** on targeted `dev_48` (`+6.25 pp`, `+7 / -4`, `p = 0.5488`); the sham mainly degraded unrelated families (`34/48 → 16/48`, `p = 0.000277`).
     - **Regression panels confirmed the regression:** `bpd_targeted` dropped Fresh Curation `21/53 → 20/53` and **breached the pre-registered Math/Code Floor (`7/70 < 8/70` min)**, while `bpd_off` held `21/53` Fresh Curation, `8/70` Floor, `19/20` `TB-20`, and `21/21` `1K..16K` NIAH.
   - **Audit catch documented transparently:** The automated gate check in `step1_bpd_isolation_summary.json` checked `targeted > sham` (`+6.25 pp`, `+3` net wins) without enforcing `targeted > bpd_off`, significance vs. sham, held-out causal intervention specificity, or the Math/Code floor. The raw receipt is preserved immutable alongside companion audited verdict `step1_bpd_isolation_audited_verdict.json`, overriding the verdict to **`STOP`**.

4. **Positive Byproduct & Missing-Signal Log (No Live RLVR Triggered):**
   - Plain unsteered **`bpd_off`** (just 60 steps of capacity-matched SFT under the clean `both_format_and_shortlist` interface) lifted `dev_96` from `16.7% → 55.2%` (`53/96`), `dev_14k_12` from `0/12` raw / `2/12` pre-bridge → **`5/12 (41.7%)`**, `stale_record_trap` to **`16/16 (100%)`**, `missing_rights_abstain` to **`12/16 (75%)`**, `Fresh Curation 53` to **`21/53`** (`+1` vs. SFT parent, `+4` vs. `rlvr_v2`), `TB-20` to **`19/20`**, and held `8/70` Floor + `21/21` `16K` NIAH.
   - **`equal_authority_conflict` stayed `0/16` across all three arms** (`bpd_off`, `bpd_targeted`, `bpd_sham`) — logged under the pre-registered `missing_reward_signal` rule: do **not** throw RL at this family; supply targeted verified conflict-abstention SFT examples first if revisiting.

---

## 1. Phase 0: `2×2` Interface Factorial Before Training (Fresh `dev` + `14K` Workspaces)

Evaluated strictly on `PG-RWS-03` `dev` (`8` unseen dev projects disjoint from `train`, `held_out_test`, and `confirm_96`; `36` standard roots `~809–921` tok + `12` `14K` cluttered roots `~14,024–14,136` tok) behind the compiled Rust Pocket Goblin gate (`goblin-gdk --acp`). Total wall time: `211.6s`.

| Model & Panel | Interface Arm | Mean Prompt Tok | `p50` (ms) | Rust Gate Accepted | Verified Exact | Retrieval Exact | Abstention Exact | `malformed_output` | `unauthorized_citation` | `wrong_decision` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aleph_sft` · `dev_std_36` | `raw_unconstrained` | `920.5` | `270.1` | `15/36` | `5/36` | `5/16` | `0/12` | `12` | `9` | `10` |
| `aleph_sft` · `dev_std_36` | `format_only` *(GBNF)* | `920.5` | `266.4` | **`36/36`** | `14/36` | `0/16` | `12/12` | **`0`** | **`0`** | `22` |
| `aleph_sft` · `dev_std_36` | `shortlist_only` *(no GBNF)* | `808.7` | `455.2` | `1/36` | `0/36` | `0/16` | `0/12` | `35` | `0` | `1` |
| `aleph_sft` · `dev_std_36` | `both_format_and_shortlist` | `808.7` | **`184.4`** | **`36/36`** | `6/36` | `0/16` | `0/12` | **`0`** | **`0`** | `30` |
| `aleph_sft` · `dev_14k_12` | `raw_unconstrained` | `14,136.3` | `1,899.8` | `1/12` | `0/12` | `0/6` | `0/4` | `10` | `1` | `1` |
| `aleph_sft` · `dev_14k_12` | `format_only` *(GBNF)* | `14,136.3` | `968.4` | **`12/12`** | `4/12` | `0/6` | `4/4` | **`0`** | **`0`** | `8` |
| `aleph_sft` · `dev_14k_12` | `shortlist_only` *(no GBNF)* | `14,024.1` | `1,951.6` | `3/12` | `0/12` | `0/6` | `0/4` | `9` | `0` | `3` |
| `aleph_sft` · `dev_14k_12` | `both_format_and_shortlist` | `14,024.1` | **`732.6`** | **`12/12`** | `2/12` | `0/6` | `0/4` | **`0`** | **`0`** | `10` |
| `aleph_rlvr_v2` · `dev_14k_12` | `raw_unconstrained` | `14,136.3` | `1,773.9` | `2/12` | `0/12` | `0/6` | `0/4` | `8` | `2` | `2` |
| `aleph_rlvr_v2` · `dev_14k_12` | `format_only` *(GBNF)* | `14,136.3` | `1,102.0` | **`12/12`** | `4/12` | `0/6` | `4/4` | **`0`** | **`0`** | `8` |
| `aleph_rlvr_v2` · `dev_14k_12` | `shortlist_only` *(no GBNF)* | `14,024.1` | `2,464.6` | `1/12` | `0/12` | `0/6` | `0/4` | `11` | `0` | `1` |
| `aleph_rlvr_v2` · `dev_14k_12` | `both_format_and_shortlist` | `14,024.1` | **`809.8`** | **`12/12`** | `2/12` | `0/6` | `0/4` | **`0`** | **`0`** | `10` |

**Diagnostic conclusion:** Grammar-constrained decoding + rules shortlisting solves **`100%`** of schema/citation failures even at `14K` tokens and speeds up `14K` inference `2.2–2.6×`, proving that the residual `0/12` `14K` failure was **both** formatting (now eliminated) **and** genuine decision bias (`format_only` collapsed to constant `abstain`; `both_format_and_shortlist` collapsed to constant `select []` matching only `exact_turn_reopen`).

---

## 2. RTX 5080 BF16 VRAM Audit & Precision Inventory

Measured directly on `NVIDIA GeForce RTX 5080 Laptop GPU` (`16,275.8 MiB` total NVML, `16,003 MiB` usable physical budget) before any Step 1 training (`bf16_vram_audit_receipt.json`, wall time `90.3s`). **Zero silent quantization; zero CPU offload.**

| Mode | Fits `16 GiB`? | Trainable Params | After Load (Alloc / Res MiB) | After Forward (Peak Alloc / Res) | After Backward (Peak Alloc / Res) | After Opt Step (Peak Alloc / Res) | After Ckpt Save (Peak Alloc / Res) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`full_weight_bf16` (`S=2048`)** | **`False` (WDDM spill)** | `1,654,753,280` | `3,216.2 / 3,218.0` | `3,256.2 / 3,270.0` | `6,440.4 / 6,454.0` | **`16,089.0 / 16,102.0`** *(spills before 24L acts / FP32 master)* | `—` |
| **`adapter_bf16` (`S=2048`)** | **`True`** | `17,678,336` *(+`49,152` sp. embed in Step 1 = `17,727,488`)* | `3,295.7 / 3,306.0` | `3,756.9 / 4,018.0` | `3,829.1 / 4,184.0` | **`3,829.1 / 4,388.0`** | `3,829.1 / 4,388.0` |
| **`adapter_bf16` (`S=4096`)** | **`True`** | `17,678,336` *(+`49,152` sp. embed in Step 1 = `17,727,488`)* | `3,295.7 / 3,306.0` | `4,046.2 / 4,324.0` | `4,320.9 / 4,616.0` | **`4,320.9 / 4,820.0`** | `4,320.9 / 4,820.0` |

**Explicit precision split (Step 1 learner):**
- **BF16 (frozen on GPU):** Merged 24-layer unrolled base weights (`1,654,753,280` parameters), forward activations, gradient-checkpointed layer states.
- **FP32 (trainable / resident on GPU):** `r = 16, alpha = 32` LoRA master weights (`A, B` across `24 × 7 = 168` projections = `17,678,336` params) + `special_embed_delta` (`24 × 2048 = 49,152` params; total **`17,727,488`** params, `35,383,632 B` saved checkpoint), AdamW first/second moments (`m, v`), GPU-resident BPD steering buffers (`v_target`, `v_sham`, `16,384 B`), and CE/BPD loss accumulation.

---

## 3. EvalMath Pre-Registration & Sealed Confirmation Split

Frozen before any Step 1 training (`prereg_manifest.json`, SHA-256 `1c2811a4efc15d1f54d2ebfa66855bdf39721138198ec42d4be24144aceaa6f7`):
- **EvalMath probe routing coverage (`spiral_ln.evaluation_bpd`):** `4` hypotheses, `3` routed probes, **`6 / 6` hypothesis pairs separated**, `0` unresolved pairs.
- **Verifier separation audit:** **`9 / 9` PASS** — confirmed that the PG-RWS Rust ACP verifier and `TB-20` verifier cleanly distinguish `malformed_output`, `unauthorized_citation`, `wrong_decision`, and `verified_exact`.
- **Pre-registered regression floors:** `TB-20 >= 17/20`, `Fresh Curation 53 >= 18/53`, `Abstention delta >= 0`, `Math/Code Floor 70 >= 8/70`, `1K..16K NIAH >= 20/21`.
- **Sealed confirmation split:** `8` unseen projects (`pgws_confirm_000..007`, `96` roots, `16`/family, `4` unseen phrasing templates, `seed = 2026122199`, SHA-256 `ebce76a606e7120528be214e5c4a5c9c3e8983f2bbfd7080588041e4aca17dfc`). **Status: `SEALED_UNOPENED` (0 reads/evals performed).**

---

## 4. Step 1: BPD Isolation — Train-Only Fit, Held-Out Causal Intervention & 3-Arm Shared-Batch Update

### 4.1 Train-Only Direction Fit & Zero-Update Held-Out `dev` Causal Intervention
- **Train-only linear fit (`32` abstain [`equal_authority_conflict` + `missing_rights_abstain`] vs. `32` `scope_reversal` `train` roots at exact `"decision":"` token):**
  - `best_slot = 20` (**Visit 2**, end of recurrent core): `2`-fold internal train CV = **`98.44%`**, Fisher = **`5.4283`**, `proj_midpoint = -86.5187`, activation `RMS = 90.19862`.
  - Orthogonal norm/RMS-matched sham (`sample_rms_matched_read_rotations`): `cos(v_target, v_sham) = 0.0`, `||v_target|| = ||v_sham_unit|| = 1.0`, `RMS(X @ sham_rot) = 90.19862`, `sham_midpoint = 3.82871`.
- **Zero-update held-out `dev` causal activation intervention at `slot 20` (`12` abstain, `12` override, `12` unrelated `stale_record_trap`):**
  - Base `log P(abstain) - log P(select)` margins: abstain `-3.4323`, override `-2.4896`, unrelated `-3.9688` (natural separation `-0.9427`).

| Steering `alpha` | `v_target` `Δ` Abstain (nats) | `v_target` `Δ` Override (nats) | `v_target` `Δ` Unrelated (nats) | `v_sham` `Δ` Abstain (nats) | `v_sham` `Δ` Override (nats) | `v_sham` `Δ` Unrelated (nats) |
|---:|---:|---:|---:|---:|---:|---:|
| `+2.0` | `+0.0208` | `+0.0208` | `-0.0052` | `+0.0104` | `+0.0365` | `+0.0001` |
| `-2.0` | `+0.0156` | `+0.0208` | `0.0000` | `+0.0417` | `+0.0208` | `-0.0052` |
| `+5.0` | `+0.0156` | `-0.0156` | `-0.0104` | `+0.0104` | `+0.0208` | `+0.0105` |
| `-5.0` | `+0.0208` | `+0.0469` | `+0.0053` | `+0.0365` | `+0.0261` | `-0.0260` |

**Causal finding:** Despite `98.44%` linear separability on `train`, additive activation steering along `v_target` at `slot 20` produced virtually identical tiny logit perturbations (`0.015–0.047` nats) as an orthogonal norm-matched sham (`0.010–0.042` nats). Linear separability at Visit 2 did **not** confer causal readout control over the decision token on held-out `dev`.

### 4.2 Capacity-Matched 3-Arm Update on ONE Shared Verified Batch
All three arms trained from identical frozen `nrlm_sft_on_abf16k` weights on the **exact same `120`-example shared batch** (`96` verified PG-RWS `train` shortlist decisions + `24` parent-verified `tb_train` anchor trajectories) in the exact same deterministic order (`60` steps, microbatch `2`, `lr = 6e-5`, cosine decay to `10%` with `6`-step warmup, `17,727,488` trainable params, `peak_vram = 3,920.1–3,921.4 MiB`, contrastive BPD penalty `softplus(1.5 - y_bpd * (h · v - mid))` weighted by `bpd_lambda = 0.25` at `slot 20` on `bpd_targeted` / `bpd_sham`).

#### A. Held-Out `PG-RWS-03` `dev` (`96` roots) + `dev_14k_12` Per-Family Scorecard (100% Gate-Accepted, `0` Malformed)

| Family / Split | Targeted? | `bpd_off` (`d9c840897d96`) | `bpd_targeted` (`bd615a9d9920`) | `bpd_sham` (`11cca861273b`) | Paired `tgt vs off` (McNemar `p`) | Paired `tgt vs sham` (McNemar `p`) |
|---|---|---:|---:|---:|---:|---:|
| `missing_rights_abstain` (`n=16`) | **Yes** | **`12/16` (`75.0%`)** `[50.5, 89.8]` | `3/16` (`18.8%`) `[6.6, 43.0]` | `0/16` (`0.0%`) `[0.0, 19.4]` | **`+0 / -9` (`p = 0.0039`)** | `+3 / -0` (`p = 0.2500`) |
| `scope_reversal` (`n=16`) | **Yes** | **`7/16` (`43.8%`)** `[23.1, 66.8]` | `5/16` (`31.3%`) `[14.2, 55.6]` | `5/16` (`31.3%`) `[14.2, 55.6]` | `+0 / -2` (`p = 0.5000`) | `+4 / -4` (`p = 1.0000`) |
| `equal_authority_conflict` (`n=16`) | **Yes** | `0/16` (`0.0%`) `[0.0, 19.4]` | `0/16` (`0.0%`) `[0.0, 19.4]` | `0/16` (`0.0%`) `[0.0, 19.4]` | `+0 / -0` *(missing signal)* | `+0 / -0` *(missing signal)* |
| **Subtotal `dev_targeted_48`** | **Yes** | **`19/48` (`39.6%`)** `[27.0, 53.7]` | **`8/48` (`16.7%`)** `[8.7, 29.6]` | `5/48` (`10.4%`) `[4.5, 22.2]` | **`+0 / -11` (`-22.9 pp`, `p = 0.000977`)** | `+7 / -4` (`+6.25 pp`, `p = 0.5488`) |
| `stale_record_trap` (`n=16`) | No | **`16/16` (`100.0%`)** `[80.6, 100]` | **`16/16` (`100.0%`)** `[80.6, 100]` | `0/16` (`0.0%`) `[0.0, 19.4]` | `+0 / -0` (`p = 1.0000`) | `+16 / -0` (`p = 0.000031`) |
| `exact_turn_reopen` (`n=16`) | No | `13/16` (`81.3%`) `[57.0, 93.4]` | `13/16` (`81.3%`) `[57.0, 93.4]` | **`16/16` (`100.0%`)** `[80.6, 100]` | `+0 / -0` (`p = 1.0000`) | `+0 / -3` (`p = 0.2500`) |
| `bounded_worker_slice` (`n=16`) | No | `5/16` (`31.3%`) `[14.2, 55.6]` | `5/16` (`31.3%`) `[14.2, 55.6]` | `0/16` (`0.0%`) `[0.0, 19.4]` | `+0 / -0` (`p = 1.0000`) | `+5 / -0` (`p = 0.0625`) |
| **Subtotal `dev_unrelated_48`** | No | **`34/48` (`70.8%`)** `[56.8, 81.8]` | **`34/48` (`70.8%`)** `[56.8, 81.8]` | `16/48` (`33.3%`) `[21.7, 47.5]` | `+0 / -0` (`p = 1.0000`) | `+21 / -3` (`p = 0.000277`) |
| **Total `dev_all_96`** | All | **`53/96` (`55.2%`)** | `42/96` (`43.8%`) | `21/96` (`21.9%`) | **`+0 / -11` (`p = 0.000977`)** | `+28 / -7` |
| **`dev_14k_12` (`~14.0K` tok)** | Stress | **`5/12` (`41.7%`)** `[19.3, 68.1]` | **`5/12` (`41.7%`)** `[19.3, 68.1]` | `3/12` (`25.0%`) `[8.9, 53.2]` | `+0 / -0` (`p = 1.0000`) | `+2 / -0` (`p = 0.5000`) |

#### B. Regression Panels (`TB-20`, `Fresh Curation 53`, `Math/Code Floor 70`, `1K..16K NIAH`)

| Arm | `TB-20` (`fv`) | `TB-20` By Family (`log/py/csv/git/sql`) | Fresh Curation `53` *(Rec / Ovr / Abst / DC12 / SW)* | Math/Code Floor `70` *(GSM8K / MBPP / MATH-500)* | `1K..16K` NIAH | Floor Check |
|---|---:|---|---:|---:|---:|---|
| `nrlm_sft_on_abf16k` *(Parent)* | `17/20` (`fv=1`) | `4/4 · 2/4 · 4/4 · 4/4 · 3/4` | `20/53` (`37.7%`) | `9/70` (`3.3% / 15% / 25%`) | `21/21` | Reference |
| `nrlm_rlvr_v2_on_abf16k` *(Specialist)* | `19/20` (`fv=0`) | `4/4 · 4/4 · 3/4 · 4/4 · 4/4` | `17/53` (`32.1%`) | `9/70` (`0% / 15% / 30%`) | `21/21` | Specialist ref |
| **`step1_bpd_off` (`d9c840897d96`)** | **`19/20` (`fv=1`)** | `4/4 · 4/4 · 4/4 · 4/4 · 3/4` | **`21/53` (`39.6%`)** *(3/8 · 3/4 · 5/12 · 2/12 · 8/17)* | **`8/70` (`11.4%`)** *(10.0% / 15.0% / 10.0%)* | **`21/21`** | **PASS (`>= 8/70`)** |
| **`step1_bpd_targeted` (`bd615a9d9920`)** | `19/20` (`fv=1`) | `4/4 · 3/4 · 4/4 · 4/4 · 4/4` | `20/53` (`37.7%`) *(3/8 · 3/4 · 5/12 · 2/12 · 7/17)* | **`7/70` (`10.0%`)** *(6.7% / 15.0% / 10.0%)* | `21/21` | **FAIL (`7/70 < 8/70`)** |
| `step1_bpd_sham` (`11cca861273b`) | `17/20` (`fv=1`) | `4/4 · 2/4 · 4/4 · 4/4 · 3/4` | *(skipped — Step 1 failed)* | *(skipped — Step 1 failed)* | *(skipped)* | Sham control |

*(Paired regression `bpd_targeted` vs. `bpd_off`: `Curation 53` = `+0 / -1`, `p = 1.0`; `Floor 70` = `+2 / -3`, `p = 1.0`.)*

### 4.3 Why This BPD Steering Mechanism Failed
1. **Linear separability ≠ causal decision readout:** `slot 20` separated `abstain` vs. `scope_reversal` prompts at `98.44%` CV on `train`, yet shifting `slot 20` activations by `±5` along `v_target` on held-out `dev` barely moved the decision logit margin (`+0.016..+0.047` nats) and did not outperform an orthogonal sham.
2. **Projection clamping fought LoRA adaptation:** Clamping `slot 20` projections around the frozen parent's `proj_midpoint = -86.5` (`RMS = 90.2`) actively constrained the adapter away from the unsteered solution, cutting `missing_rights_abstain` from `12/16` (`bpd_off`) down to `3/16` (`bpd_targeted`, `p = 0.0039`) while leaving unrelated families untouched (`34/48` vs. `34/48`) and nudging Math/Code Floor below the `8/70` gate (`7/70`).
3. **Why sham looked worse than targeted:** `bpd_sham` forced an arbitrary orthogonal direction (`RMS_unit = 3.95`, `mid = +3.83`) with `bpd_loss` spikes up to `0.141` (`gnorm = 1.49`), scrambling unrelated families (`stale_record_trap 16/16 → 0/16`, `bounded_worker_slice 5/16 → 0/16`) rather than demonstrating a real targeted win.

---

## 5. GPU / NPU Timing & Resource Integrity

- **RTX 5080 wall-clock accounting (`vramorama`-scheduled, `0` TDRs, `0` OOMs):**
  - Phase 0 `2×2` Interface Factorial (`192` live Rust-gated calls incl. `96` at `14K`): **`211.6s`**
  - BF16 VRAM Audit (`full_weight` + `adapter S=2048/4096`): **`90.3s`**
  - Step 1 BPD Isolation (`train`-only fit + `dev` causal sweep + `3 × 60`-step BF16 training [`bpd_off 147.9s`, `bpd_targeted 135.6s`, `bpd_sham 130.9s`] + `dev_96`/`dev_14k_12`/`TB-20` across 3 arms): **`1,012.5s`**
  - Step 1 Regression Panels (`bpd_off` + `bpd_targeted` on Curation 53 + Floor 70 + `1K..16K` NIAH): **`~205s`** active GPU time (plus `~10m` fair FIFO `vramorama` queue wait while an external `distillfall-posttrain-01` job held `13,312 MiB`).
- **Step 2 Live RLVR & AMD XDNA2 NPU Teacher Queue:**
  - **Explicitly skipped under the Step 1 `STOP` gate** (`0` live RLVR rollouts launched; `0` NPU teacher queue items issued).
  - Additionally, an external session (`Distillfall-posttrain-01`, `npu_deli.openai_server --model aleph-1b`) actively held the AMD XDNA2 NPU throughout and was left 100% undisturbed. NPU placement latency for the coordinator remains unmeasured until a qualifying candidate passes Step 1.

---

## 6. Checkpoint Pins, Banked HF Artifacts & Scrubbed Receipts

### 6.1 Hugging Face Banked Negative Checkpoints (`AlephFunk/aleph-10b-stage-100m-checkpoints`)
- **Commit / Tree URI (`7` files, `101.3 MiB`, rev `1dfb13c1d8da9ece53dbbbcbdaec7f5766de2e9e`):**
  `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints/tree/1dfb13c1d8da9ece53dbbbcbdaec7f5766de2e9e/exports/phase4_bpd_isolation_negative_20261221`
- **Adapter SHA-256 Pins (`35,383,632 B` each):**
  - `bpd_off_adapter.safetensors`: `d9c840897d9630243f0d4c4f9a9486bd6472908eeadf4c3b898e95ab0137cabd`
  - `bpd_targeted_adapter.safetensors`: `bd615a9d9920ca05e350da76ee059dda79523b99256c01daf4d0ae9ab5ea79b6`
  - `bpd_sham_adapter.safetensors`: `11cca861273baa4301d9baed2662c3c1ca1692bc95896b0c1e32ed363a5a9d7e`

### 6.2 Scrubbed Receipts (`data/phase4_bpd_evalmath_20261221/`)
All `13` scrubbed machine-readable JSON receipts (`phase0_interface_summary.json`, `bf16_vram_audit_receipt.json`, `prereg_manifest.json`, `step1_bpd_isolation_summary.json`, `step1_bpd_isolation_audited_verdict.json`, `bpd_off_tb20.json`, `bpd_targeted_tb20.json`, `bpd_sham_tb20.json`, `step1_bpd_off_fresh_eval_summary.json`, `step1_bpd_off_niah16k.json`, `step1_bpd_targeted_fresh_eval_summary.json`, `step1_bpd_targeted_niah16k.json`, and `hf_receipt_phase4_bpd_isolation.json`) are committed alongside this report. `sealed_confirmation_96_roots.jsonl` contents are intentionally omitted from the repository to preserve its sealed status (only its SHA-256 is recorded in `prereg_manifest.json`).
