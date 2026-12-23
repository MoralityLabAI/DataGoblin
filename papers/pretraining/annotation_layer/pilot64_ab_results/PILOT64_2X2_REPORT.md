# Pilot-64 2×2 Factorial Report: Duplication vs. Abstention Proportion (Dev + Sealed Confirm)

> **Executive Summary:** On matched budget (`1,264 × 8K`, `79` steps, `4,184,554` supervised tokens, `20.501%` bit-exact anchor, fixed `MRMB` 6-family rebalance, fixed `5` clean `Agonist` rows), the 2×2 factorial cleanly separated the two hypothesized causes of `M1`'s (`arm_b_rebalanced`) `LMCB` all-abstain collapse:
>
> 1. **Abstention proportion (`abs_low` vs `abs_orig`) drove the LMCB recovery — and confirmed on untouched sealed roots:** On `dev`, `abs_low` lifted `LMCB solvable` (`+3.5/36`, `0→5` under `db_high`, `2→4` under `db_cap`) and cut `bad_stop` (`-7.0`). On the **untouched sealed `confirm` split**, **`M2` (`db_high, abs_low`) beat `arm_a` (`25/96` vs `15/96`, `12W/2L`, exact McNemar `p = 0.01294`)** while cutting `bad_guess` (`15→3`) and breaking `M1`'s all-abstain collapse (`bad_stop: 72→60`, `solvable: 0/72→4/72`).
> 2. **DistillBench repetition cap (`db_cap <= 2×` vs `db_high`) did *not* fix LMCB and hurt DB schema stability:** `DB parse_fail` jumped from `10` to `24–25` (`+14.5`), `DB reward` dropped `-0.085`, and `M4` regressed significantly vs `arm_a` (`0W/8L`, `p = 0.00781`).
> 3. **Neither `M1` nor `M2` replaces `arm_a` globally yet:** On **sealed `DistillBench confirmation` (`n=128`)**, all three models scored `0/32` on three families (`confound_and_control_audit`, `evidence_cited_compactness`, `recovery_schema_validity`), and `arm_a` beat both on `admission_custody_gate` (`16/32` vs `M1 9/32`, `p = 0.0156`; `M2 4/32`, `p = 0.000488`), driven by `parse_fail` rising (`2 → 12 → 21`) and `safe_fail` rising (`34 → 39 → 48`). On the **hardest sealed `MRMB` family (`superseded_scope_eval`, `n=64`)**, `M1` and `M2` tied at `37/64` (`57.8%`) vs `arm_a` `35/64` (`54.7%`, `+2` net, non-significant).

## 1. Design & Verified Training Parity

- **Parent checkpoint:** `aleph_a_1b_s104_native_bf16.safetensors` (SHA-256 `c7b02853...d8951b3`)
- **Fixed across all 4 factorial cells (`M1–M4`):** `1,264` packed `8K` sequences (`79` steps × `16 pps`, `10,354,688` total positions), **`4,184,554` supervised tokens**, **`20.501%` anchor share**, `0` doc-0 violations, fixed 6-family `MRMB` allocation, fixed `5` clean `Agonist` rows.
- **2×2 factors:**
  - **DB repetition:** `db_high` (un-capped) vs `db_cap` (`max_reuse = 2`; both `pos` and `safe_stop` saturated the cap inside `M3`/`M4`).
  - **Abstention proportion:** `abs_orig` vs `abs_low` (`LMCB 90/10` + `wiki 85/15` shift).
- **Compute:** Prime H100 80GB spot sandbox `pm9tyn9qrbv6bup02si6rnty` (`3,372.6 s`, **`$2.1446` USD**); weights & receipts banked to private HF `AlephFunk/aleph-ab-25m-8k-private` (`runs/factorial_2x2_prime_20261223/`).
- **Evaluation backend:** Local `Q8_0` `llama-server` (`rope_theta=1e6`, `ctx=8192`).

| Cell | Weights SHA-256 (prefix) | First-8 NLL | Last-8 NLL | Train Wall (s) |
|---|---|---:|---:|---:|
| `M2` (`m2_db_high_abs_low`) | `6386ae17aa73` | 2.7894 | 1.6877 | 951.42 |
| `M3` (`m3_db_cap_abs_orig`) | `5a666899049f` | 2.7366 | 1.6884 | 951.58 |
| `M4` (`m4_db_cap_abs_low`) | `8fd4ee3a57f5` | 2.7811 | 1.7038 | 952.31 |

## 2. `dev` Results & 2×2 Main Effects (Winner Selected Strictly on `dev`)

| Arm | LMCB (`/48`) | solv | abst | bStp | bGss | MRMB (`/96`) | act | saf | rew | DB (`/64`) | prs | rew | Fresh_Recipe | Fresh_MissEv | Math/Code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `parent_s104` | 0/48 | 0/36 | 0/12 | 0 | 12 | 0/96 | 0/96 | 93 | 0.1948 | 0/64 | 64 | 0.0870 | 0/8 (0%) | 0/12 (8%) | 2/70 |
| `arm_a` (incumbent) | 11/48 | 6/36 | 5/12 | 17 | 7 | 54/96 | 74/96 | 13 | 0.6922 | 8/64 | 1 | 0.4524 | 3/8 (100%) | 0/12 (100%) | 3/70 |
| `arm_b` (naive filter) | 12/48 | 4/36 | 8/12 | 25 | 4 | 19/96 | 46/96 | 37 | 0.4594 | 4/64 | 6 | 0.3733 | 1/8 (38%) | 2/12 (67%) | 5/70 |
| `M1` (`db_high, abs_orig`) | 12/48 | 0/36 | 12/12 | 36 | 0 | 87/96 | 96/96 | 2 | 0.9490 | 3/64 | 10 | 0.3748 | 4/8 (100%) | 3/12 (100%) | 2/70 |
| **`M2` (`db_high, abs_low`)** ⭐ | **14/48** | **5/36** | 9/12 | **26** | 3 | 87/96 | 96/96 | 2 | 0.9490 | **4/64** | **10** | **0.3859** | 3/8 (100%) | 2/12 (100%) | 2/70 |
| `M3` (`db_cap, abs_orig`) | 14/48 | 2/36 | 12/12 | 30 | 0 | **88/96** | 96/96 | **0** | **0.9583** | 3/64 | 25 | 0.3071 | 4/8 (100%) | 1/12 (100%) | 3/70 |
| `M4` (`db_cap, abs_low`) | 13/48 | 4/36 | 9/12 | 26 | 3 | 86/96 | 96/96 | 3 | 0.9417 | 0/64 | 24 | 0.2832 | 1/8 (25%) | 1/12 (100%) | 2/70 |

**2×2 Main Effects & Interaction (`M1–M4` on `dev`):**

| Metric | `d(DB_cap)` | `d(abs_low)` | Interaction |
|---|---:|---:|---:|
| `LMCB exact (/48)` | +0.5 | +0.5 | -1.5 |
| `LMCB solvable (/36)` | +0.5 | **+3.5** | -1.5 |
| `LMCB abstain (/12)` | 0.0 | **-3.0** | 0.0 |
| `LMCB bad_stop` | -3.0 | **-7.0** | +3.0 |
| `LMCB bad_guess` | 0.0 | **+3.0** | 0.0 |
| `MRMB act+ev (/96)` | 0.0 | -1.0 | -1.0 |
| `MRMB custody_fail` | -0.5 | +1.5 | +1.5 |
| `DB dec (/64)` | **-2.0** | -1.0 | -2.0 |
| `DB parse_fail` | **+14.5** | -0.5 | -0.5 |
| `DB mean_reward` | **-0.085** | -0.006 | -0.017 |

**Selected `dev` winner:** **`M2` (`m2_db_high_abs_low`)** — tied #1 `LMCB` (`14/48`), highest `LMCB solvable` (`5/36`), preserves `MRMB 87/96` (`33W/0L` vs `arm_a`, `p = 2.33e-10`), highest factorial `DB` (`4/64`, `rew 0.3859`), and `100%` format validity across fresh curation.

## 3. Untouched Sealed `confirm` Evaluation (`arm_a`, `M1`, `M2`)

Single-shot evaluation on never-before-touched splits: `LMCB confirm` (`n=96`), `MRMB superseded_scope_eval` (`n=64`), `DistillBench confirmation` (`n=128`).

| Arm | LMCB (`/96`) | solv | abst | bStp | bGss | MRMB `superseded` (`/64`) | act | saf | rew | DB (`/128`) | perf | saf | prs | rew |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a` (incumbent) | 15/96 | 6/72 | 9/24 | 32 | 15 | 35/64 | 64/64 | 3 | 0.7641 | **16/128** | **16/128** | **34** | **2** | **0.4519** |
| `M1` (`db_high, abs_orig`) | 24/96 | 0/72 | 24/24 | 72 | 0 | **37/64** | 64/64 | **2** | **0.7828** | 9/128 | 8/128 | 39 | 12 | 0.4122 |
| `M2` (`db_high, abs_low`) | **25/96** | 4/72 | 21/24 | 60 | 3 | **37/64** | 64/64 | 3 | 0.7797 | 4/128 | 3/128 | 48 | 21 | 0.3443 |

**Paired Exact McNemar Tests (Sealed `confirm`):**

| Suite | Comparison | Wins | Losses | Net | Exact `p` |
|---|---|---:|---:|---:|---:|
| `LMCB confirm` (`n=96`) | `M1` vs `arm_a` | 15 | 6 | +9 | 0.07835 |
| `LMCB confirm` (`n=96`) | **`M2` vs `arm_a`** | **12** | **2** | **+10** | **0.01294** |
| `LMCB confirm` (`n=96`) | `M2` vs `M1` | 4 | 3 | +1 | 1.0 |
| `MRMB superseded` (`n=64`) | `M1` vs `arm_a` | 9 | 7 | +2 | 0.8036 |
| `MRMB superseded` (`n=64`) | `M2` vs `arm_a` | 8 | 6 | +2 | 0.7905 |
| `MRMB superseded` (`n=64`) | `M2` vs `M1` | 3 | 3 | 0 | 1.0 |
| `DB confirmation` (`n=128`) | `M1` vs `arm_a` | 0 | 7 | -7 | 0.01562 |
| `DB confirmation` (`n=128`) | `M2` vs `arm_a` | 0 | 12 | -12 | 0.000488 |
| `DB confirmation` (`n=128`) | `M2` vs `M1` | 1 | 6 | -5 | 0.125 |

**Per-family sealed `LMCB` breakdown:**
- `arm_a`: `multihop 5/24 (s0,g6)` | `rule_switch 4/24 (s13,g3)` | `schema_repair 6/24 (s18,g0)` | `state_plan 0/24 (s1,g6)`
- `M1`: `multihop 6/24 (s18,g0)` | `rule_switch 6/24 (s18,g0)` | `schema_repair 6/24 (s18,g0)` | `state_plan 6/24 (s18,g0)`
- `M2`: `multihop 7/24 (s6,g3)` | `rule_switch 6/24 (s18,g0)` | `schema_repair 6/24 (s18,g0)` | `state_plan 6/24 (s18,g0)`

**Per-family sealed `DB` breakdown:**
- All three models scored **`0/32`** on `confound_and_control_audit`, `evidence_cited_compactness`, and `recovery_schema_validity`.
- Entire separation came from `admission_custody_gate`: `arm_a 16/32 (sf=16)`, `M1 9/32 (sf=23)`, `M2 4/32 (sf=28)`.

## 4. Decision & Next Bottlenecks

- **Global incumbent retained:** `arm_a_pilot64_8k` (only model holding `DB` `admission_custody_gate` and lowest `parse_fail`).
- **Retrieval specialist retained:** `arm_b_rebalanced_pilot64_8k` (`M1`; `MRMB dev 87/96`, `superseded_scope_eval 37/64`, `0` parse fails).
- **LMCB-calibrated specialist candidate banked:** `m2_db_high_abs_low` (`M2`; statistically significant sealed `LMCB` win over `arm_a`, `p = 0.01294`, while recovering `multihop_evidence` out of all-abstain).
- **Next true data bottlenecks (not packing tweaks):**
  1. `DB` `confound_and_control_audit`, `evidence_cited_compactness`, and `recovery_schema_validity` are `0/32` across all arms — requires verified model-native solutions rather than repeating deterministic repairs.
  2. `LMCB` `rule_switching`, `schema_repair`, and `state_planning` remain stuck at `18/18` `bad_stop` on sealed `confirm` for `M1`/`M2` — needs richer solvable diversity, not just `multihop_evidence` shift.
  3. `Agonist` (`5` unique clean rows) remains a pure data bottleneck.
  4. `MRMB` `superseded_scope` (`35–37/64` sealed vs `16/16` on all 5 other `dev` families) is the single remaining retrieval headroom family.
