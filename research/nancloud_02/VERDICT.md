# NANCLOUD-02 Verdict — Pass-Conditioned Specialists (256 Roots/Role) & 3 Consecutive Wake/Sleep Cycles

- **Frozen Base:** `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`bfloat16`, `0` base updates, `base_weights_bit_identical = True`).
- **Pass-Conditioned Architecture:** Untied `Pass-0` (`r=4`) + `Pass-1` (`r=4`) = `2,555,904` total params (`4.875 MiB` FP16, exact NANCLOUD-01 parity; `1,277,952` active adapter params per pass) trained with `interface_align_prob=0.25`.
- **Scale & Hygiene:** `256` C1 train roots/role (`1536` C1) + `256` C2 + `256` C3 (`2300` unique roots, `0` overlaps, `0` sealed reads, `legacy_gb5_cli_inherited = False`).
- **Exact Rollback Across All 3 Cycles:** `c3->c2 = 0.0`, `c3->c1 = 0.0`, `c2->c1 = 0.0`, `c3->base = 0.0` | Gate: **`QUALIFIED_AWAITING_HUMAN_PROMOTION`** (`human_approved = False`).

## 1. Three Consecutive Wake/Sleep Cycles — Compounding Scorecard (Single 2.56M Shared Adapter)

| Model / Sleep Checkpoint | `eval_c1` (N=72) | `eval_c2` (N=36) | `eval_c3` (N=36) | **Macro 3-Cycle** | **Pooled All-3 (N=144)** | Canary (N=40) | Mean KL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 37.5% | 25.0% | 61.1% | **41.2%** | **40.3%** | 95.0% | `0.00000` |
| `rei_sleep_c1` | 69.4% | 19.4% | 50.0% | **46.3%** | **52.1%** | 92.5% | `1.54228` |
| `rei_sleep_c2` | 72.2% | 52.8% | 44.4% | **56.5%** | **60.4%** | 95.0% | `0.34630` |
| `rei_sleep_c3` | 72.2% | 69.4% | 94.4% | **78.7%** | **77.1%** | 95.0% | `0.21784` |
| *Control: `rei_c2_from_base` (no C1 sleep)* | 40.3% | 61.1% | — | — | — | — | — |
| *Control: `c1_sleep + rei_c2_stacked_delta`* | 70.8% | 55.6% | — | — | — | — | — |
| *Control: `rei_c3_from_base` (no C1/C2 sleep)* | 36.1% | 30.6% | 86.1% | — | — | — | — |

- **Specialist-Bank vs Consolidated Sleep Across Cycles:** Cycle 1 routed bank `68.1%` (`pc_top2_blend`) -> `rei_sleep_c1 = 69.4%` (`268` verified C1 episodes); Cycle 2 routed bank `58.3%` (21/36) -> `rei_sleep_c2 = 52.8%` (`197` C1 replay + `197` C2 verified); Cycle 3 routed bank `88.9%` (32/36) -> `rei_sleep_c3 = 94.4%` (`253` C1 + `197` C2 + `253` C3 verified).

## 2. Cycle-1 Pass-Conditioned Routing (`eval_c1` N=72 + Zero-Shot Cross-Pass on `eval_c2`/`eval_c3`)

| Policy | `eval_c1` Pass | Parse OK | Jobs/kTok (Gen) | Active Params/Pass | Mean Lat (ms) |
|---|---:|---:|---:|---:|---:|
| `fixed_base` | **37.5%** (27/72) | 79.2% | 10.94 | 0 | 4509.2 |
| `fixed_best_single_dev` | **50.0%** (36/72) | 86.1% | 18.35 | 1,277,952 | 5190.9 |
| `fixed_uniform_mix` | **44.4%** (32/72) | 93.1% | 21.05 | 7,667,712 | 5016.3 |
| `visit_aware_discrete` | **62.5%** (45/72) | 100.0% | 31.36 | 1,206,955 | 2874.0 |
| `visit_aware_pc_top2_cross_pass` | **63.9%** (46/72) | 100.0% | 32.97 | 1,242,453 | 2757.0 |
| `visit_aware_pc_top2_blend` | **68.1%** (49/72) | 100.0% | 34.90 | 2,200,917 | 3125.5 |
| `shuffled_visit_ctrl` | **37.5%** (27/72) | 86.1% | 13.32 | 1,153,707 | 4280.0 |

- **Pass-Conditioned Top-2 Cross-Pass Zero-Shot Transfer:** `eval_c2 = 36.1%` (vs base `25.0%`), `eval_c3 = 50.0%` (vs base `61.1%`).

## 3. Paired Root Bootstrap & Holm-Bonferroni Contrasts

| Contrast (`A - B`) | Paired Delta (95% CI, Wilcoxon, Holm) |
|---|---|
| `c1_discrete_vs_base_c1` | +25.0 pp [+12.5, +37.5] (p=0.0002, Holm=0.0014) |
| `c1_pc_top2_cp_vs_base_zs_c2` | +11.1 pp [-2.8, +27.8] (p=0.1573, Holm=0.3146) |
| `sleep_c1_vs_base_all3` | +11.8 pp [+3.5, +20.8] (p=0.0079, Holm=0.0365) |
| `sleep_c2_vs_from_base_on_c1` | +31.9 pp [+20.8, +43.1] (p=0.0000, Holm=0.0000) |
| `sleep_c2_vs_sleep_c1_all3` | +8.3 pp [+2.8, +14.6] (p=0.0073, Holm=0.0365) |
| `sleep_c2_vs_stacked_on_c2` | -2.8 pp [-13.9, +8.3] (p=0.6547, Holm=0.6547) |
| `sleep_c3_vs_base_all3` | +36.8 pp [+28.5, +45.1] (p=0.0000, Holm=0.0000) |
| `sleep_c3_vs_from_base_on_c1` | +36.1 pp [+25.0, +47.2] (p=0.0000, Holm=0.0000) |
| `sleep_c3_vs_from_base_on_c3` | +8.3 pp [+0.0, +19.4] (p=0.0833, Holm=0.2498) |
| `sleep_c3_vs_sleep_c2_all3` | +16.7 pp [+10.4, +23.6] (p=0.0000, Holm=0.0000) |

## 4. Honest Negatives & Boundaries

- **Cycle-2 immediate plasticity gap:** `rei_sleep_c2` trailed `rei_c2_from_base` on `eval_c2` by -8.3 pp (52.8% vs 61.1%) due to C1-replay capacity sharing and low `navigate_then_curate` specialist yield, before `rei_sleep_c3` surpassed both at 69.4%.
- **Persistent `navigation` / Stagecraft bottleneck:** `eval_c1` navigation remained flat at 33.3% (frozen base 33.3%, C1 marginal value `-2.8 pp`); `navigate_then_curate` scored `0.0%` at Sleep 2 before partially recovering to 33.3% at Sleep 3.
- **Zero-shot pass-conditioned cross-pass transfer is mixed across depths:** Positive on unseen 2-role `eval_c2` (36.1% vs base 25.0%, underpowered at N=36 with Holm `p=0.3146`), but still regressed on unseen 3-role `eval_c3` (50.0% vs base 61.1%).
- **Cycle-3 forward-transfer contrast underpowered at N=36:** `rei_sleep_c3` beat `rei_c3_from_base` on `eval_c3` (94.4% vs 86.1%, 3 wins / 0 losses), but did not reach Holm significance (`p=0.0833`, Holm `p=0.2498`).
- **Non-zero canary KL across sleep cycles (improving with replay diversity):** `0.00000` -> `1.54228` (Sleep 1) -> `0.34630` (Sleep 2) -> `0.21784` (Sleep 3) nats (canary accuracy `95.0%` -> `92.5%` -> `95.0%` -> `95.0%`).
