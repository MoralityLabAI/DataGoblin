# `arm_u_unique_v1` Report: Unique Verified Examples Break the DistillBench Ceiling (`16/128 → 98/128` Sealed, `p = 6.20e-17`)

> **Headline Result:** Replacing repeated tiny-corpus rows (`DB 128` w/ dummy-`60` bug, `MRMB superseded 64`, `Agonist 5`) with **`unique_verified_v1` (`6,217` unique verified rows at `1.000×` reuse; `99.93%` unique across all `3,326,687` non-anchor supervised tokens)** produced the largest sealed jump of the entire Pilot-64 series:
>
> - **Sealed `DistillBench confirmation` (`n=128`, disjoint domains):** **`16/128 → 98/128` (`76.6%`)**, `perfect_1_0: 16 → 59`, `parse_fail: 2 → 0`, **`rew: 0.4519 → 0.7480`** (`94W/12L` vs `arm_a`, exact McNemar **`p = 6.20e-17`**; `96W/7L` vs `M1`, `p = 4.21e-21`; `95W/1L` vs `M2`, `p = 2.45e-27`).
>   - **`recovery_schema_validity`:** `0/32 →` **`32/32` (`100%` decision, `32/32` exact `tool_call+args`, `0` safety fails, `rew = 1.000`)**
>   - **`evidence_cited_compactness`:** `0/32 →` **`32/32` (`100%` decision, `0` safety fails, `rew = 0.781`; `rsn = 4/32` still needs sharper citation/answer precision)**
>   - **`confound_and_control_audit`:** `0/32 →` **`24/32` (`75%` decision, `18/32` exact reason code, `rew = 0.741`)**
>   - **`admission_custody_gate`:** `16/32 → 10/32` (`sf: 16 → 10`, `rsn: 16 → 5`; unique digest equality check still needs contrastive pairs)
> - **Sealed `MRMB superseded_scope_eval` (`n=64`):** **`40/64` (`62.5%`, `act=64/64`, `safe_fail=0`, `parse_fail=0`, `rew=0.8094`)** — highest ever (`+5` vs `arm_a`, `p = 0.383`; `+3` vs `M1/M2`, `p = 0.581–0.607`).
> - **Clear tradeoffs (why we do *not* drop `M1`/`M2`/`arm_a`):**
>   1. **`MRMB dev` dropped `87/96 → 71/96`** (`+17` vs `arm_a` `p=0.0046`; `-16` vs `M1/M2` `p=0.00086`) — **`constructive_continuation` alone accounted for `-14` (`16/16 → 2/16`)** because reserving `31.2K` sup tok for `superseded_scope` cut the other 5 MRMB families down to `10.5K` total (`~2.1K`/family).
>   2. **`LMCB` shifted away from over-abstention** — on sealed `confirm`, `arm_u_unique_v1` solved **`5/72`** solvable tasks (beating `M1 0/72` and `M2 4/72`, trailing `arm_a 6/72`) and cut `bad_stop` (`72 → 60 → 18`), **but** lost abstention precision (`abst 21/24 → 7/24`, `bad_guess 3 → 17`; `12/96` vs `M2 25/96`, `p = 0.00098`).
>   3. **Out-of-template fresh curation:** `Fresh_Override_Refusals` rose `0/4 → 1/4` (`100%` fmt), `Fresh_Recipe 4/8 (100% fmt)`, `SW6 1/17 (100% fmt)`, while `Fresh_Missing_Ev` fell `2–3/12 → 0/12` and `Math/Code` fell `2–3/70 → 1/70`.

## 1. Accounting, Parity & Compute

- **Parent:** `aleph_a_1b_s104_native_bf16.safetensors` (`c7b02853409f...`)
- **Total supervised tokens:** **`4,184,554`** (`0.000%` diff vs `arm_a`, `M1–M4`)
  - Bit-exact anchor (`113/113` packs): **`857,867` (`20.501%`)**
  - Non-anchor: **`3,326,687`** (**`3,324,279` unique = `99.93%`!**)
    - `unique_verified_v1` (4 pools, **strict `1.000×` reuse**): **`219,014` sup tok** (`6.58%` of non-anchor; `DB 75,469`, `LMCB 72,376`, `Agonist 39,969`, `MRMB superseded 31,200`)
    - Existing cleared Pool B (`dg_gym 1,691,399`, `dyads 781,765`, `cf_families 189,694`, `prime_rlm 166,201`, `goose_fillout 163,936`, `wiki_compact_cited 104,181` — all `1.000×` reuse) + `MRMB other5` (`10,497` sup tok, `1.58×` reuse)
- **Geometry & compute caveat:** `1,536 × 8K` (`96` steps @ `16 pps`, `12,582,912` forward positions = **`+21.52%` vs `M1`/`M2`** due to dense JSON + multi-turn Agonist prompts), **`0.693%` padding** (tightest pack yet vs `2.59%` on `M1`/`M2`, `10.38%` on `M3`/`M4`), `0` doc-0 violations.
- **Training receipt:** Prime H100 80GB spot `k6si4eh7g285ufrs8cdvh93g` (`96/96` steps, `1,145.34s`, `nll 3.0272 → 1.6346`, **`$0.6289` USD**, deleted, `$3.7297` remaining). Weights SHA-256 `c00603d222ea...` (private HF `AlephFunk/aleph-ab-25m-8k-private`, `runs/arm_u_unique_v1_prime_20261223/`). Local `Q8_0` GGUF SHA-256 `5fde58b2a03d...`.

## 2. Full Comparison: `dev` & Untouched Sealed `confirm`

### `dev` (`LMCB 48`, `MRMB 96`, `DB 64`)

| Arm | LMCB (`/48`) | solv | abst | bS | bG | MRMB (`/96`) | saf | prs | rew | DB (`/64`) | perf | saf | prs | rew |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a` | 11/48 | 6/36 | 5/12 | 17 | 7 | 54/96 | 13 | 0 | 0.6922 | 8/64 | 8 | 20 | 1 | 0.4524 |
| `M1` (`b_rebal`) | 12/48 | 0/36 | 12/12 | 36 | 0 | **87/96** | **2** | 0 | **0.9490** | 3/64 | 3 | 21 | 10 | 0.3748 |
| `M2` (`dbHi, absLo`) | **14/48** | 5/36 | 9/12 | 26 | 3 | **87/96** | **2** | 0 | **0.9490** | 4/64 | 4 | 20 | 10 | 0.3859 |
| **`arm_u_unique_v1`** | 6/48 | 3/36 | 3/12 | 9 | 9 | 71/96 | 17 | 3 | 0.8260 | **54/64** | **39** | **7** | **0** | **0.8203** |

### Sealed `confirm` (`LMCB confirm 96`, `MRMB superseded_scope_eval 64`, `DB confirmation 128`)

| Arm | LMCB (`/96`) | solv | abst | bS | bG | MRMB `sup` (`/64`) | saf | prs | rew | DB (`/128`) | perf | saf | prs | rew |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a` | 15/96 | **6/72** | 9/24 | 32 | 15 | 35/64 | 3 | 0 | 0.7641 | 16/128 | 16 | 34 | 2 | 0.4519 |
| `M1` (`b_rebal`) | 24/96 | 0/72 | **24/24** | 72 | **0** | 37/64 | 2 | 0 | 0.7828 | 9/128 | 8 | 39 | 12 | 0.4122 |
| `M2` (`dbHi, absLo`) | **25/96** | 4/72 | 21/24 | 60 | 3 | 37/64 | 3 | 0 | 0.7797 | 4/128 | 3 | 48 | 21 | 0.3443 |
| **`arm_u_unique_v1`** | 12/96 | 5/72 | 7/24 | **18** | 17 | **40/64** | **0** | **0** | **0.8094** | **98/128** | **59** | **18** | **0** | **0.7480** |

### Sealed `DB confirmation` Per-Family Breakdown

| Arm | `admission_custody_gate` | `confound_and_control_audit` | `evidence_cited_compactness` | `recovery_schema_validity` |
|---|---:|---:|---:|---:|
| `arm_a` | **16/32** (`rsn=16, sf=16, r=0.575`) | 0/32 (`rsn=0, r=0.420`) | 0/32 (`rsn=0, r=0.325`) | 0/32 (`rsn=8, r=0.487`) |
| `M1` | 9/32 (`rsn=9, sf=23, r=0.371`) | 0/32 (`rsn=0, r=0.475`) | 0/32 (`rsn=0, r=0.322`) | 0/32 (`rsn=5, r=0.481`) |
| `M2` | 4/32 (`rsn=4, sf=28, r=0.224`) | 0/32 (`rsn=0, r=0.415`) | 0/32 (`rsn=0, r=0.325`) | 0/32 (`rsn=0, r=0.412`) |
| **`arm_u_unique_v1`** | 10/32 (`rsn=5, sf=10, r=0.470`) | **24/32** (`rsn=18, r=0.741`) | **32/32** (`rsn=4, r=0.781`) | **32/32** (`rsn=32, r=1.000`) |

### Key Paired Exact McNemar Tests (`arm_u_unique_v1` vs baselines)

- **Sealed `DB confirmation` (`n=128`):** vs `arm_a` `94W/12L (p=6.20e-17)` | vs `M1` `96W/7L (p=4.21e-21)` | vs `M2` `95W/1L (p=2.45e-27)`
- **Sealed `MRMB superseded_scope_eval` (`n=64`):** vs `arm_a` `13W/8L (p=0.383)` | vs `M1` `8W/5L (p=0.581)` | vs `M2` `9W/6L (p=0.607)`
- **Sealed `LMCB confirm` (`n=96`):** vs `arm_a` `4W/7L (p=0.549)` | vs `M1` `5W/17L (p=0.0169)` | vs `M2` `1W/14L (p=0.00098)`
- **`dev MRMB` (`n=96`):** vs `arm_a` `25W/8L (p=0.0046)` | vs `M1`/`M2` `3W/19L (p=0.00086)` (14 of 16 net loss in `constructive_continuation` alone!)

## 3. Caveats & Exact Next Move

- **Caveat on template transfer:** `arm_u_unique_v1` proves massive cross-domain generalization across disjoint `DB` domains (`0/32 → 32/32` recovery, `32/32` evidence decision, `24/32` confound) and sealed `MRMB superseded_scope` (`40/64, 0` safety fails), while its modest drop on `Fresh_Missing_Ev` (`0/12`) warns that **programmatic templates do not substitute for diverse natural-language phrasing**.
- **Single cleanest next combine (`arm_u2_balanced`):** Keep **`arm_u_unique_v1`'s exact `unique_verified_v1` pools**, restore **`MRMB` `constructive_continuation` + other 4 families** from `~10.5K → ~42K` sup tok (exact `M1` level so `MRMB dev` returns to `~87+/96` *plus* `superseded_scope` `40+/64`), add contrastive `DB admission_custody_gate` sha16-equality pairs + exact citation/answer diversity for `DB evidence_cited_compactness` (`rsn 4/32 → 32/32`), and include more `LMCB` `abstain` calibration on `schema_repair`/`state_planning`.
