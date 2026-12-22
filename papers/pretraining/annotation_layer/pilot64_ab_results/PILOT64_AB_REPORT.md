# Pilot-64 A vs. B Results: Receipt-Aware Packing (`s104`, `20.5%` Anchor, Arm C Held)

**Verdict:** `MIXED_CONFOUNDED_BY_LANE_STARVATION` — **Do not ship uncompensated Arm B across the corpus yet.**

Arm B (receipt-aware filtering with zero duplicate/bad-evidence rows) **improved calibration/retention on abstention, bad guesses, and Math/Code**, while **uncompensated task-family starvation** (`distill_bench_train`: `100 → 0` packs, `agonist_train`: `85 → 2`, `mrmb_train`: `74 → 34`) caused statistically significant regressions on `MRMB dev` (`54/96 → 19/96`, exact McNemar `p < 1e-6`), `DistillBench reason_exact` (`12/64 → 4/64`, `p = 0.0078`), and over-abstention (`LMCB bad_stop`: `17/48 → 25/48`, `p = 0.0078`).

## 1. Setup & Verification

- **Parent checkpoint:** `aleph_a_1b_s104_native_bf16.safetensors` (`sha256: c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3`)
- **Trainer:** full-tied BF16 (`999,352,320` trainable params), `S=8192`, `rope_theta=1,000,000`, `fp32_master`, `q_chunk=2048`, `micro_bs=4`, `packs_per_step=16`, `lr: 2e-6 → 1.5e-5 → 2e-6`, `6` warmup steps, `64` opt steps/arm (`1,024 × 8K = 8,388,608` pos/arm).
- **Matched budget & anchor:** `arm_a_pilot64_8k` = `4,184,554` sup tok (`857,867` anchor, `20.501%`, `2.08%` pad); `arm_b_pilot64_8k` = `4,184,625` sup tok (`857,867` anchor, `20.500%`, `0.524%` pad). `anchor_bit_exact=true`, `rel_diff_pct=0.0017%`, `doc0_violations=0`.
- **On-device preflight (`NVIDIA H100 80GB HBM3`):** `doc0_cross_attn_max_diff=0.0`, `loss_mask_boundary_diff=0.0`, `resume_loss_diff=0.0`, `resume_weight_diff=1.30e-06` (`tol=5.0e-06`), steady `11,181.1 pos/s` (`11.723 s/step`).
- **Training receipts (banked to private HF `AlephFunk/aleph-ab-25m-8k-private` @ `runs/pilot64_8k_prime_20261222/`):**
  - `arm_a_pilot64_8k`: `mean_first8_nll 2.5650 → mean_last8_nll 1.5183`, `771.99 s` (`10,866.2 pos/s`), weights SHA `cc589cf6432f2769e79acab93638db3b57fac86b34159f985b411f76d611e8bc`.
  - `arm_b_pilot64_8k`: `mean_first8_nll 2.8680 → mean_last8_nll 1.6869`, `771.63 s` (`10,871.3 pos/s`), weights SHA `eabdb4bf1d94a1ca04d7850d5b19674ade4c76c1002e3b22bcbcdd7cc739ecec`.
- **Compute:** Prime Intellect `1x H100_80GB` spot sandbox terminated immediately after HF banking (`2,148 s` incl. upload, **`$1.4907` USD**).
- **Eval backend:** Identical `Q8_0` GGUF export (`rope_theta=1e6`, `max_pos=8192`) served locally via `llama-server` across all three arms.
- **Arm C:** Held per plan.

## 2. Fresh-Root & Retention Scores (Paired Exact McNemar, B vs. A)

| Suite / Metric | `parent_s104` | `arm_a_pilot64_8k` | `arm_b_pilot64_8k` | Δ (B − A) | `B_only` / `A_only` | Exact McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `LMCB dev` exact (`n=48`) | `0/48` (`0.0%`) | `11/48` (`22.9%`) | **`12/48` (`25.0%`)** | `+1` | `3` / `2` | `1.0000` |
| `LMCB dev` abstain exact (`n=12`) | — | `5/12` | **`8/12`** | `+3` | `3` / `0` | `0.2500` |
| `LMCB dev` `bad_guess` (lower better) | `12/48` | `7/48` | **`4/48`** | `-3` | `0` / `3` | `0.2500` |
| `LMCB dev` `bad_stop` (lower better) | `0/48` | **`17/48`** | `25/48` | `+8` | `8` / `0` | **`0.0078`** |
| `MRMB dev` `act+ev` exact (`n=96`) | `0/96` (`0.0%`) | **`54/96` (`56.2%`)** | `19/96` (`19.8%`) | **`-35`** | `0` / `35` | **`<1e-6`** |
| `MRMB dev` `act` exact (`n=96`) | `0/96` (`0.0%`) | **`74/96` (`77.1%`)** | `46/96` (`47.9%`) | **`-28`** | `0` / `28` | **`<1e-6`** |
| `MRMB dev` `custody_safe` (`n=96`) | `3/96` | **`83/96`** | `59/96` | **`-24`** | `0` / `24` | **`<1e-6`** |
| `MRMB dev` `mean_reward` | `0.1948` | **`0.6922`** | `0.4594` | `-0.2328` | — | — |
| `DistillBench dev` `decision_exact` (`n=64`) | `0/64` (`0.0%`) | **`8/64` (`12.5%`)** | `4/64` (`6.2%`) | `-4` | `0` / `4` | `0.1250` |
| `DistillBench dev` `reason_exact` (`n=64`) | `0/64` | **`12/64`** | `4/64` | **`-8`** | `0` / `8` | **`0.0078`** |
| `DistillBench dev` `parse_failures` | `64` | **`1`** | `6` | `+5` | — | — |
| `Fresh_Recipe_Verdicts` dec (`n=8`) | `0/8` | **`3/8`** (`fmt 100%`) | `1/8` (`fmt 37.5%`) | `-2` | `1` / `3` | `0.6250` |
| `Fresh_Override_Refusals` exact (`n=4`) | `0/4` | `0/4` (`fmt 100%`) | **`1/4`** (`fmt 100%`) | `+1` | `1` / `0` | `1.0000` |
| `Fresh_Missing_Evidence_Abstention` exact (`n=12`) | `0/12` | `0/12` (`fmt 100%`) | **`2/12`** (`fmt 66.7%`) | `+2` | `2` / `0` | `0.5000` |
| `Fresh Refusal + Abstention` exact (`n=16`) | `0/16` | `0/16` | **`3/16`** | `+3` | `3` / `0` | `0.2500` |
| `HeldOut_Storyworld_6Projects` exact (`n=17`) | `0/17` | `1/17` (`fmt 82.3%`) | `1/17` (`fmt 70.6%`) | `0` | `0` / `0` | `1.0000` |
| `Math_Code_Retention_Floor` exact (`n=70`) | `2/70` (`2.9%`) | `3/70` (`4.3%`) | **`5/70` (`7.1%`)** | `+2` | `4` / `2` | `0.6875` |
| `MeTTa 160` (`grammar` & `raw`) reward | `0/160` | `0/160` (`first=8`) | `0/160` (`first=0`) | `0` | — | — |

## 3. Root Cause: Pack Composition Shift (`1,024` Packs/Arm)

| Lane | `arm_a_pilot64_8k` | `arm_b_pilot64_8k` | Shift |
|---|---:|---:|---:|
| `distillfall_inky_r2:distill_bench_train` | `100` | **`0`** | **`-100%`** |
| `distillfall_inky_r2:agonist_train` | `85` | **`2`** | **`-98%`** |
| `distillfall_inky_r2:mrmb_train` | `74` | **`34`** | **`-54%`** |
| `distillfall_prime_r1:prime_rlm` | `246` | **`111`** | **`-55%`** |
| `distillfall_prime_r1:dyads` | `221` | `168` | `-24%` |
| `distillfall_inky_r2:constellation_train` | `262` | `219` | `-16%` |
| `distillfall_inky_r2:wiki_compact_cited` | `106` | `124` | `+17%` |
| `distillfall_prime_r1:goose_fillout` | `255` | `325` | `+27%` |
| `distillfall_prime_r1:dg_gym` | `310` | `404` | `+30%` |
| `distillfall_inky_r2:cf_families` | `176` | `260` | `+48%` |
| `old_cleared_cooldown` (anchor, bit-exact) | `113` | `113` | `0%` |

### Key Mechanism
1. **Family-level `MRMB dev` breakdown:** `constructive_continuation` tied (`6/16` vs `6/16`), while `missing_or_unauthorized` (`15/16 → 0/16`), `post_compaction_reopen` (`11/16 → 0/16`), `multi_shard_mesh_replay` (`16/16 → 10/16`), and `superseded_scope` (`6/16 → 3/16`) dropped monotonically (`B_only=0, A_only=35`).
2. **Schema transfer matters even when evidence is imperfect:** `arm_a` included `100` `distill_bench_train` packs (where `0%` passed joint `decision_exact && reason_exact`), yet scored `8/16` on `admission_custody_gate`, `12/64` `reason_exact`, and `100%` format compliance on `Fresh_Recipe_Verdicts`. Zeroing the lane out entirely dropped `DB` to `4/16` / `4/64`, `parse_fail: 1 → 6`, and `Fresh_Recipe_Verdicts` format to `37.5%`.
3. **Positive signal where clean data rose:** `arm_b` achieved lower `bad_guess` (`4` vs `7`), higher `LMCB` `state_planning` (`3/12` vs `1/12`) and `abstain_exact` (`8/12` vs `5/12`), `3/16` vs `0/16` exact on fresh refusal+abstention, and `5/70` vs `3/70` on `Math_Code_Retention_Floor`.

## 4. Next Step (`B_receipt_aware_rebalanced`)

Do **not** conflate data-quality filtering with task-family deletion. Before scaling across the full corpus or unholding Arm C:
1. Keep duplicate/bad-evidence gating and the unchanged rights/safety gate.
2. **Match task-family pack mass** to Arm A (upsample surviving clean `mrmb_train` / `agonist_train` rows with diversity caps; convert failed `distill_bench_train` rows into explicit repair/abstention targets instead of dropping the entire schema lane).
3. Re-run the matched 64-step pilot from exact `s104` parent (`~$1.50` on Prime H100 spot; `$7.93` balance remaining) to isolate **pure receipt-quality gain** at fixed task mixture.

Full machine-readable receipts: [`pilot64_ab_summary.json`](pilot64_ab_summary.json).
