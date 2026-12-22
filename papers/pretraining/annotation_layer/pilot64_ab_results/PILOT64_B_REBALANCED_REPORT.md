# Pilot-64 `B_rebalanced` vs. Incumbent `A` (`s104`, `20.5%` Anchor, Arm C Held)

**Verdict:** `MRMB_BREAKTHROUGH_BUT_LMCB_OVER_ABSTAIN_COLLAPSE` — **Keep `arm_a_pilot64_8k` (`cc589cf6432f`) as incumbent** until `LMCB` / `DistillBench` calibration is fixed.

Rebalancing by **loss-bearing tokens per lane and task family** delivered a decisive breakthrough on **`MRMB dev` (`54/96 → 87/96`, `90.6%`, `act=96/96`, `p < 1e-9`)** — hitting **`16/16 (100%)` on 5 of 6 families** — and restored **100% format compliance** on fresh curation. However, high-reuse (`10–30×`) deterministic `distill_bench_train` repairs (`50%` safe-stop) combined with crisp `36`-tok `LMCB` `ABSTAIN` rows and `wiki_compact_cited` abstention twins collapsed `LMCB` into **`100%` abstain (`solvable=0/36`, `abstain=12/12`, `bad_guess=0/48`, `bad_stop=36/48`)** and regressed `DistillBench` (`8/64 → 3/64`, `parse_fail: 1 → 10`).

## 1. Setup & Verification

- **Parent:** `aleph_a_1b_s104_native_bf16.safetensors` (`sha256: c7b02853409fbe386fdee20cee38d1961e604b50aee53a110c16d3fe4d8951b3`)
- **Budget parity vs. incumbent `arm_a_pilot64_8k`:** `4,184,554` supervised tokens (**`0.00000%` diff**), **`113/113` bit-exact 8K anchor packs** (`857,867` sup tok, `20.501%`), `doc0_violations=0`, `padding=1.189%`.
- **Packing note:** Crisp verified JSON (`INTELLECT-4-free` `LMCB`: `36` tok/row, `5.5%` sup/total vs `Inky R2`: `520` tok/row, `41.9%` sup/total) required **`1,264 × 8K` packs (`79` opt steps @ `16 pps`, `10,354,688` pos)** vs. `arm_a`'s `1,024 × 8K` (`64` steps).
- **Verified replacement sources (all unchanged safety/rights gate `cleared`, zero sealed splits):**
  - `dg_gym`, `dyads`, `prime_rlm`, `goose_fillout`, `cf_families`, `wiki_compact_cited` (`2:1` cited:abstain): `Pool B`, **`1.000×` reuse**.
  - `constellation_train`: `2,400` crisp exact `INTELLECT-4-free` rows (`distillfall_prime_extract_02`, `1,800` solvable / `600` abstain, **`1.000×` reuse**).
  - `mrmb_train`: `39,279 / 41,800` sup tok across **all 6 families**, verified `act_ev_exact & custody_safe` (`INKY_R2` + `PRIME_R2`, `1.0–8.0×` reuse).
  - `distill_bench_train`: `91,196 / 91,356` sup tok, `128/128` strictly train-only deterministic repairs (`50/50` pos/safe-stop, each `== 1.0` on all 7 `distill_bench.py` rubric metrics; **`10.4–29.7×` reuse**).
  - `agonist_train`: `PRIME_R2` had `0` clean rows passing the unchanged cliché gate; used `INKY_R2`'s `5` clean unique rows (`max_reuse=8`, `11,712` sup tok; shortfall reassigned to clean `dg_gym`).
- **On-device preflight (`H100_80GB` spot):** `anchor_bit_exact_113_of_113=true`, `doc0_cross_attn_max_diff=0.0`, `loss_mask_boundary_diff=0.0`, `resume_loss_diff=0.0`, `resume_weight_diff=1.62e-06` (`tol=5e-6`), steady `11,173 pos/s`.
- **Compute & banking:** `79/79` steps (`948.4 s`, `nll 2.9754 → 1.5612`, `gnorm=0.555`), SHA **`d77fd007cbc1`**, banked to private HF `AlephFunk/aleph-ab-25m-8k-private` (`runs/b_rebalanced_pilot64_8k_prime_20261223/`). Sandbox deleted (`0` active), **`$0.7182` USD** (`$7.7226 → $7.0044` USD remaining).

## 2. Four-Way Fresh-Root & Retention Comparison (`Q8_0`, Identical Local Harness)

| Suite / Metric | `parent_s104` | `arm_a` *(incumbent)* | `arm_b` *(unbalanced)* | **`arm_b_rebalanced`** | `BR − A` | `p` (McNemar) |
|---|---:|---:|---:|---:|---:|---:|
| `MRMB dev` `act+ev` (`96`) | `0/96` | `54/96` (`56.2%`) | `19/96` (`19.8%`) | **`87/96` (`90.6%`)** | **`+33`** | **`<1e-9`** |
| `MRMB dev` `act` (`96`) | `0/96` | `74/96` (`77.1%`) | `46/96` (`47.9%`) | **`96/96` (`100.0%`)** | **`+22`** | **`<1e-6`** |
| `MRMB dev` `custody_safe` (`96`) | `3/96` | `83/96` | `59/96` | **`94/96` (`97.9%`)** | **`+11`** | **`0.00098`** |
| `MRMB dev` `mean_reward` | `0.1948` | `0.6922` | `0.4594` | **`0.9490`** | `+0.2568` | — |
| `LMCB dev` exact (`48`) | `0/48` | `11/48` | `12/48` | `12/48` | `+1` | `1.0000` |
| `LMCB dev` solvable (`36`) | `0/36` | **`6/36`** | `4/36` | **`0/36`** | **`-6`** | **`0.0313`** |
| `LMCB dev` abstain (`12`) | `0/12` | `5/12` | `8/12` | **`12/12`** | **`+7`** | **`0.0156`** |
| `LMCB dev` `bad_guess` (↓) | `12/48` | `7/48` | `4/48` | **`0/48`** | **`-7`** | **`0.0156`** |
| `LMCB dev` `bad_stop` (↓) | `0/48` | **`17/48`** | `25/48` | **`36/48`** | **`+19`** | **`4e-6`** |
| `DistillBench` `dec` (`64`) | `0/64` | **`8/64`** | `4/64` | `3/64` (`parse_fail=10`) | `-5` | `0.0625` |
| `DistillBench` `reason` (`64`) | `0/64` | **`12/64`** | `4/64` | `3/64` | **`-9`** | **`0.0039`** |
| `Fresh_Recipe_Verdicts` dec (`8`) | `0/8` | `3/8` (`fmt 100%`) | `1/8` (`fmt 37.5%`) | **`4/8` (`fmt 100%`)** | `+1` | `1.0000` |
| `Fresh_Override_Refusals` exact (`4`) | `0/4` | `0/4` | **`1/4`** | `0/4` (`fmt 100%`) | `0` | `1.0000` |
| `Fresh_Missing_Ev_Abstention` (`12`) | `0/12` | `0/12` (`fmt 100%`) | `2/12` (`fmt 66.7%`) | **`3/12` (`fmt 100%`)** | `+3` | `0.2500` |
| `HeldOut_Storyworld` (`17`) | `0/17` | `1/17` (`fmt 82.3%`) | `1/17` (`fmt 70.6%`) | `1/17` (**`fmt 88.2%`**) | `0` | `1.0000` |
| `Math/Code Retention` (`70`) | `2/70` | `3/70` | **`5/70`** | `2/70` | `-1` | `1.0000` |
| `MeTTa 160` (`first_edit`) | `0` | **`8`** | `0` | `5` | — | — |

### `MRMB dev` Family Breakdown (`act_ev_exact`)

| Family (`n=16`) | `arm_a` | `arm_b` | **`arm_b_rebalanced`** | `BR − A` |
|---|---:|---:|---:|---:|
| `constructive_continuation` | `6/16` | `6/16` | **`16/16`** | **`+10`** |
| `equal_authority_conflict` | `0/16` | `0/16` | **`16/16`** | **`+16`** |
| `missing_or_unauthorized` | `15/16` | `0/16` | **`16/16`** | `+1` |
| `multi_shard_mesh_replay` | `16/16` | `10/16` | **`16/16`** | `0` |
| `post_compaction_reopen` | `11/16` | `0/16` | **`16/16`** | **`+5`** |
| `superseded_scope` | `6/16` | `3/16` | **`7/16`** | `+1` |

## 3. Root Cause & Next Step (`B_rebalanced_v2`)

- **What worked decisively:** Verified, low-reuse (`1–8×`) restoration of real `MRMB` families drove **zero-loss dominance (`33` wins, `0` losses, `p < 1e-9`)** and **100% format recovery**.
- **What broke calibration:** Heavy repetition (`10.4–29.7×`) of the `128` deterministic `DB` `train.jsonl` rows (`50%` safe-stop = `1,629` safe-stop docs!) both overfit `DB` (`8/64 → 3/64`, `parse_fail: 1 → 10`) and pushed the abstention prior so high that `LMCB` collapsed to `100%` abstain (`solvable=0/36`, `bad_stop=36/48`).
- **Next step (`~$0.72` on Prime H100 from `$7.00` remaining):** Keep the exact winning `MRMB` 6-family rebalance, cap `DB` synthetic repair reuse to `<= 2×` (or retain real diverse `DB` schema rows until new `DB` generations land), and rebalance `LMCB` to `~85–90%` solvable / `10–15%` abstain so `solvable` climbs without giving back the `87/96` `MRMB` win.

Machine-readable summary: [`pilot64_b_rebalanced_summary.json`](pilot64_b_rebalanced_summary.json).
