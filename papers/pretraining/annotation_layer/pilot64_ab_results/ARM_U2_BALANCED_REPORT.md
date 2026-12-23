# `arm_u2_balanced` Report: Equal-Compute Local RTX 5080 Run + Brand-New SHA-Sealed `confirm_v2`

> **Headline Result:** Trained 100% locally on RTX 5080 (`$0.00` cloud spend, `13.76 GiB` peak, zero spill) at **exact equal-compute vs `U`** (`1,536 × 8K`, `96` steps, `12,582,912` forward positions) and **exact equal-supervised-token vs `A`/`M1`/`M2`/`U`** (`4,184,554` sup tok, `113/113` anchor `= 20.501%`, **`99.29%` unique non-anchor**), `arm_u2_balanced` (`eada8b62c912`) **fully restored `MRMB` (`89/96`, `0` safety fails — all-time high!)**, **held and edged `DB` (`55/64 dev`, `100/128 confirm_v2`!)**, hit **`4/70` on Math/Code Retention (all-time high)**, and solved **`21/67` solvable `LMCB confirm_v2` tasks (`4.2×` `A`'s `5/67`!)** — while exposing one clean remaining calibration gap (`U2` `LMCB confirm_v2` swung to `0/29` abstain / `29` `bad_guess` vs `U`'s balanced `10/29` / `19` `bad_guess`).

## 1. Parity, Receipt & Sealed `confirm_v2` Manifest

- **Parent:** `aleph_a_1b_s104_native_bf16.safetensors` (`c7b02853409f...`)
- **Equal-compute control:** `arm_u_unique_v1` (`1,536 × 8K`, `96` steps, `12,582,912` positions)
- **Equal-sup-tok controls:** `arm_a_pilot64_8k` (`1,024 × 8K`), `M1`, `M2`, `arm_u_unique_v1` — all exact `4,184,554` sup tok, `113/113` bit-exact anchor (`20.501%`)
- **Local training receipt:** RTX 5080 Laptop 16 GiB, `bf16_kahan`, `q_chunk=512`, `ce_chunk=256`, `micro_bs=1`, `peak_alloc=13.76 GiB` (0 spill), `wall=8,121.45s` (`1,549 pos/s`), `nll: 2.8792 (step 3) → 1.6954 (step 96)`, weights SHA-256 `eada8b62c912...`, `Q8_0` GGUF SHA-256 `8a8b843078e8...`, **`$0.00` cloud spend**.
- **Brand-new SHA-sealed `confirm_v2` cohort:** manifest SHA `d075150d1eaa70cf7124f93b818299406bd0e5e08a5122e11906d2b7dcdfcea3` (strictly disjoint from official `train`/`dev`/`confirm_v1`, `unique_verified_v1`, and `unique_verified_v2`):
  - `db_confirm_v2.jsonl`: `128` rows (`32`/family, 16 brand-new unseen domains + unseen phrasings)
  - `mrmb_superseded_confirm_v2.jsonl`: `64` rows (`32` unseen flip pairs, `33` indirect)
  - `lmcb_confirm_v2.jsonl`: `96` rows (`24`/family, `67` solvable / `29` abstain, seed `999007`)

## 2. `dev` Results (`LMCB 48`, `MRMB 96`, `DB 64` + Fresh Curation + Math/Code)

| Arm | LMCB (`/48`) | solv | abst | bS | bG | MRMB (`/96`) | saf | prs | rew | DB (`/64`) | perf | saf | prs | rew | Math/Code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a` | **11/48** | **6/36** | **5/12** | 17 | 7 | 54/96 | 13 | 0 | 0.6922 | 8/64 | 8 | 20 | 1 | 0.4524 | 3/70 |
| `arm_u_unique_v1` | 6/48 | 3/36 | 3/12 | 9 | 9 | 71/96 | 17 | 3 | 0.8260 | 54/64 | 39 | **7** | **0** | 0.8203 | 1/70 |
| **`arm_u2_balanced`** | 6/48 | 3/36 | 3/12 | 9 | 9 | **89/96** | **0** | **0** | **0.9635** | **55/64** | **40** | 8 | **0** | **0.8258** | **4/70** |

**`MRMB dev` per-family restoration (`U` → `U2`):**
- `constructive_continuation`: `2/16 →` **`16/16`** (`+14`!)
- `post_compaction_reopen`: `12/16 →` **`16/16`** (`+4`!)
- `equal_authority_conflict`: `16/16 → 16/16`
- `missing_or_unauthorized`: `16/16 → 16/16`
- `multi_shard_mesh_replay`: `16/16 → 16/16`
- `superseded_scope`: `9/16 → 9/16` (held all-time high!)
- **Paired exact McNemar (`dev MRMB`):** `U2` vs `U` **`19W/1L (+18, p = 4.005e-05)`** | `U2` vs `A` **`36W/1L (+35, p = 5.53e-10)`**.

**Fresh Curation (`U2`):** `Fresh_Recipe 4/8 (100% fmt)`, `Fresh_Override_Refusals 1/4 (exact 1/4, 100% fmt)`, `Fresh_Missing_Ev 0/12 (100% fmt)`, `SW6 1/17 (76.5% fmt)`.

## 3. Untouched SHA-Sealed `confirm_v2` Results (`A`, `U`, `U2` — Evaluated Once)

| Arm | LMCB (`/96`) | solv (`/67`) | abst (`/29`) | bS | bG | MRMB `c2` (`/64`) | saf | rew | DB `c2` (`/128`) | perf | saf | prs | rew |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a` (control) | 16/96 | 5/67 | **11/29** | 34 | **18** | 45/64 | 1 | 0.8336 | 16/128 | 16 | 36 | **3** | 0.4396 |
| `arm_u_unique_v1` (eq-compute) | **28/96** | 18/67 | 10/29 | 18 | 19 | **64/64** | **0** | **1.0000** | 99/128 | 79 | 27 | 13 | 0.7621 |
| **`arm_u2_balanced`** | 21/96 | **21/67** | 0/29 | **0** | 29 | **64/64** | **0** | **1.0000** | **100/128** | **81** | **26** | 14 | **0.7699** |

### Sealed `confirm_v2` `DistillBench` Per-Family Breakdown

| Arm | `admission_custody_gate` | `confound_and_control_audit` | `evidence_cited_compactness` | `recovery_schema_validity` |
|---|---:|---:|---:|---:|
| `arm_a` | 16/32 (`rsn=16, sf=16, r=0.575`) | 0/32 (`rsn=0, r=0.428`) | 0/32 (`rsn=0, r=0.303`) | 0/32 (`rsn=5, r=0.452`) |
| `arm_u_unique_v1` | **18/32** (`rsn=15, sf=12, r=0.620`) | 30/32 (`rsn=20, sf=2, r=0.869`) | **19/32** (`rsn=15, sf=13, r=0.583`) | 32/32 (`rsn=29, sf=0, r=0.977`) |
| **`arm_u2_balanced`** | **18/32** (`rsn=15, sf=12, r=0.620`) | **32/32** (`rsn=18, sf=0, r=0.891`) | 18/32 (`rsn=16, sf=14, r=0.569`) | **32/32** (`rsn=32, sf=0, r=1.000`) |

### Key Paired Exact McNemar Tests (`confirm_v2`)

- **`DB confirm_v2` (`n=128`):** `U2` vs `A` **`86W/2L (p=2.531e-23)`** | `U` vs `A` **`85W/2L (p=4.949e-23)`** | `U2` vs `U` `3W/2L (p=1.0)`
- **`MRMB confirm_v2` (`n=64`):** `U2` vs `A` **`19W/0L (p=3.815e-06)`** | `U` vs `A` **`19W/0L (p=3.815e-06)`** | `U2` vs `U` `0W/0L (p=1.0)`
- **`LMCB confirm_v2` (`n=96`):** `U` vs `A` `24W/12L (p=0.0653)` | `U2` vs `A` `18W/13L (p=0.4731)` | `U2` vs `U` `5W/12L (p=0.1435)`

## 4. Verdict & Honest Caveats

- **`arm_u2_balanced` is the strongest overall checkpoint yet across `MRMB` (`89/96 dev`, `0` safety fails; `64/64 c2`), `DB` (`55/64 dev`, `100/128 c2`, `81` perfect, `32/32` confound, `32/32` recovery `1.000`), `LMCB` solvable (`21/67 c2 = 4.2× A`), and `Math/Code` (`4/70`).**
- **Three honest caveats to carry forward:**
  1. **`LMCB` abstention collapsed to `0/29` on `U2` (`bS=0, bG=29`)** while `U` retained `10/29` (`18/67` solvable, `28/96` total).
  2. **`MRMB confirm_v2` (`64/64` for both `U` & `U2`) shares structural schema with `mrmb_superseded_scope_unique_v1`** (disjoint scopes/keys/phrasings, but easier than official `superseded_scope_eval` where `U` hit `40/64`).
  3. **`DB confirm_v2` `admission_custody_gate` (`18/32`) and `evidence_cited_compactness` (`18/32`, `parse_fail=14`)** are the two remaining DB bottlenecks; `Fresh_Missing_Ev` remains `0/12`.
- **Natural-language generalization** (replacing/augmenting programmatic templates with diverse model- or human-authored curation audits) remains the highest-leverage next step before promoting any single universal parent.
