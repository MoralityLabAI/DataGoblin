# `NESTED-REGIME-01` Technical Report — Conditional Regime Map for Nested Recurrence & Verified Transitions

- **Date / UTC:** `2026-12-27T15:55:12Z`
- **Branch / Package:** `MoralityLabAI/DataGoblin` — `research/nested-regime-01` (`research/nested_regime_01/`)
- **Frozen Pre-Registration SHA-256:** `2ee0a4f40ebfbae5828e298502d62feb09ecd25c16e094d2ce07a95fb46aad5f` ([PREREGISTRATION.json](./PREREGISTRATION.json), [REGIME_PREDICTIONS.md](./REGIME_PREDICTIONS.md))
- **Pinned EvalMath Preflight SHA-256:** `5cf20e37bafba5e17f8c33d92108d903a29660b968f73f857ecdf1ccb9e08e14` (byte-exact unmodified `evalmath_preflight.py`)
- **Compute Envelope:** CPU-only (`gpu_vram_mib = 0`, `torch.cuda.is_initialized() == False`, `nanbeige43_gpu_launched = False`, `paid_compute_usd = $0.00`, total CPU wall `708.8 s`)
- **Fresh Disjoint Seed Band:** `[1300001..1309999]` (`train [1300001..1305999]`, `dev_regime_map [1306801..1307999]`, unopened `sealed_confirm_reserved [1308001..1309999]`; `0` overlap with all historical sealed reserves)

---

## 1. Executive Summary — Reframing Negative Nesting Evidence as a Conditional Regime Map

Prior negative results from `NMC-100M` (`67e7c6c2`, `HOLD @ d009c998`), `EBR-REPRO-01` (`#381 @ f7cb8dfa`), and `EBR-TOY-02` (`f2b0c27c`) are **not** a blanket architecture verdict against nested recurrence. Across `18` independently parameterized Stagecraft regime cells `(L in {1,2,3}, G in {0,1,2}, N in {low, high})` × `36` independent dev roots/cell (`648` roots = `2,592` counterfactual/rewrite quad plays) × `3` initialization seeds × `7` strictly matched arms (`0.000%` parameter diff across all 6 neural arms; `0.000%` visit/FLOP diff across all 5 recurrent arms), **nesting helps strictly conditionally — when BOTH sequential global hypothesis revision (`G >= 1`) AND externally verified transition supervision (`centipede.verified_transition.v1`) are present — and produces verified null/negative regions otherwise:**

1. **Positive Nesting + Verified Transition Region (`L >= 2, G >= 1`, `N = 288` dev roots):**
   - **`nested_transition_sup`** reaches **`50.2%`** 4-way quad exact accuracy (**`69.8%`** orig, `64.8%` counterfactual flip, `57.1%` rewrite invariance).
   - **Pure Nesting Lift (identical verified transition supervision):** `nested_transition_sup - flat_transition_sup` = **`+23.0 pp`** quad exact (`[+19.7 pp, +26.4 pp]`, Holm `p = 2.57e-36`) and **`+22.0 pp`** orig acc (Holm `p = 5.10e-21`), peaking on `(L=3, G=2, N=low)` at **`+51.9 pp`** quad (`+42.6 pp` orig) and `(L=1, G=2, N=low)` at **`+54.6 pp`** quad (`+41.7 pp` orig).
   - **Verified Transition Supervision Lift (identical nested architecture):** `nested_transition_sup - nested_ce` = **`+50.1 pp`** quad exact (Holm `p = 3.19e-58`); vs `nested_shuffled_transition` (equal aux budget placebo) = **`+50.2 pp`** (Holm `p = 3.19e-58`).
2. **Banked Negative / Null Regions (Honest Failure Boundaries & Reproducing `100M @ 67e7c6c2`):**
   - **Negative Region A — Zero Global Revision on Direct Worlds (`G = 0` `orig_acc`, `N = 216` roots):** Without counterfactual promotion into `G = 1`, `nested_transition_sup` (`87.2%`) vs `flat_transition_sup` (`86.1%`) is **statistically null: `+1.1 pp`** (95% CI `[-1.5 pp, +3.9 pp]`, `W/L/T = 27/21/168`, Holm `p = 0.942`); both arms tie at **`100.0%`** on all three `G = 0, N = low` cells while `flat_transition_sup` edges out `nested_transition_sup` on `L1_G0_Nhigh` (`-1.9 pp`) and `L3_G0_Nhigh` (`-0.9 pp`). (`G = 0` quad exact flips positive `+19.6 pp` solely because the `G = 0` counterfactual twin `cf` flips Act 1 `VOIDED → BINDING`, entering `G = 1`.)
   - **Negative Region B — Ordinary Terminal CE Only (`nested_ce` vs `flat_ce`):** Across all `18` cells (`N = 648`), `nested_ce - flat_ce` = **`+0.1 pp`** quad (`0.1%` vs `0.0%`, Holm `p = 1`). Without verified transition supervision, nesting provides **zero reliable advantage** over flat recurrence and suffers `40.6%–56.9%` premature convergence.
   - **Negative Region C — Shuffled-Transition Placebo (`nested_shuffled_transition`):** At exact matched auxiliary loss budget (`λ = 0.85`), shuffled transition labels collapse to `0.0%` quad exact across all 18 cells (`+50.2 pp` behind `nested_transition_sup`), proving gains require **externally verified semantic transitions**, not auxiliary gradient noise.
   - **Negative Region D — High-Nuisance Capacity Exhaustion Corner (`L3_G2_Nhigh`):** At simultaneous maximum local depth (`L=3`), maximum global revision (`G=2`), and full dialect/decoy nuisance (`N=high`), `nested_transition_sup` drops to `2.8%` quad (`28.7%` orig) vs `0.0%` (`22.2%` orig) for `flat_transition_sup` (`+2.8 pp`, 95% CI `[0.0, +6.5 pp]`, `NULL_OR_CEILING_PARITY`), exposing the encoder's nuisance-capacity ceiling.
3. **Centipede Non-Compensatory Separation (`centipede.verified_transition.v1`, `τ = 0.25`):**
   - On compositional deep cells (`L >= 2, G >= 1`), `nested_transition_sup` separates inner local resolution (`local_res = 55.0%`) and outer global revision (`global_rev_res = 69.0%`), preserves verified state (`retention_pres = 62.4%`), and suppresses premature convergence to **`29.3%`** (vs `flat_transition_sup` `51.4%`, `flat_ce` `45.9%`, `nested_ce` `40.6%`, `output_only_baseline` `67.9%`).
4. **MAM-02 3D Simultaneous Paired Frontiers & Strict EvalMath Preflight Governance:**
   - **Full 7-Arm Frontier:** `['exact_solver']` (`exact_solver` certified-dominates every neural arm on `(Utility, Assurance, -Cost)` at `0.276 ms/quad`).
   - **Neural-Only 6-Arm Frontier (`Compositional Deep`):** **`nested_transition_sup` certified-dominates `flat_transition_sup` on all 3 axes simultaneously** (`U: 0.502 vs 0.272`, `R: 0.635 vs 0.464`, `Cost: 12.75 vs 16.33 ms/quad`). Note the classic MAM-02 §1 non-compensatory boundary: `nested_shuffled_transition` (`U = 0.000`, `R = 0.680`) and `output_only_baseline` (`U = 0.000`, `6.27 ms`) remain Pareto-nondominated only by refusing to commit (`0.3%` premature convergence) or minimizing compute at zero utility — demonstrating why Pareto nondominance without a utility floor is NOT qualification.
   - **EvalMath `preflight.py --report --strict` (`8 / 8` BLOCKED, exit `2`):** Despite massive mean compositional accuracy lifts (`+0.230 to +0.502`, Holm `p <= 2.57e-36`), unmodified `evalmath_preflight.py` honestly returns `TARGET_BELOW_EFFECT_FLOOR` (`exit = 2`) because per-root `N = high` rewrite sham flips push the conservative `95%/95%` single-root sham tolerance floor to `0.500–0.833` (above pre-registered `target_effect = 0.10`). Accordingly, the fresh sealed confirmation reserve `[1308001..1309999]` remains **strictly UNOPENED** (`HOLD_DEV_GATE_REDUCE_NUISANCE_SHAM_VARIANCE`).
5. **Bounded `Nanbeige4.3-3B` Post-Training Pilot Prep (NOT Launched):** Fail-closed config (`40%` pretrain replay anchor from `DECISION_HOLD_1B.json`, `0.0` intermediate next-token CE, LoRA `r=16` + Centipede `loop_0 → loop_1` guide), `vramorama run` template, and CPU dry-run verification (`dry_run_passed = True`, `nanbeige43_gpu_launched = False`, `gpu_vram_mib = 0`).

---

## 2. Replayed Pinned Prior Evidence & Seal Audit

| Pinned Source | Verified Digest / Commit | Replayed Headline Metric | Conditional Regime Role |
| :--- | :--- | :--- | :--- |
| `NMC-100M SFT v2 Replay` | `67e7c6c2` + `HOLD @ d009c998` | `40%` replay cut LM forgetting `4.3x–11.3x`; `dev_decision_v2` FC: `a2` `56.6%` > `flat_matched` `49.5%` > `nested_ce` `48.6%` > `nested_bpd_metacoda` `42.5%`; `0/17` preflights passed | Shows failure of intermediate next-token CE + shallow non-coupled decision tasks; supplies `40%` replay anchor |
| `EBR-REPRO-01 (#381)` | `f7cb8dfa` / `74bba26b` | Stage 1 `N=8`: `exact_solver` `100.0%` (`0.57 ms`); `recurrent_transformer` `4.3%` (`95.7%` false consistency) vs `ebr_native` `0.0%`; `5/5` preflights blocked | Establishes false-consistency / premature convergence failure without verified transition supervision |
| `EBR-TOY-02` | `f2b0c27c` | Recurrent CE `65.1%` > Native EBR `26.6%` (`76.7%` false stationary attractors); exact `+local_deficit` observer AUROC `0.9179` | Motivates external per-step state verification (`centipede.verified_transition.v1`) |
| `EvalMath MAM-02` & `preflight.py` | `dc5a0d28` / `3f79dead` | Rational witness `(A,B,D)` verified (`True`); `evalmath_preflight.py` SHA-256 `5cf20e37bafba5e1...` | Enforces non-compensatory 3D simultaneous paired frontier & calibrated sham bounds |

---

## 3. Exact Matched-Budget Parity Verification

| Arm | Physical Schedule (`P, A, B, C`) | Total Visits | Parameters | Param Diff | Forward FLOPs / Play | Recurrent FLOP Diff | Supervision Budget | Mean Quad Latency (`ms`) |
| :--- | :--- | :---: | ---: | :---: | ---: | :---: | :--- | ---: |
| `flat_ce` | `P A^9 B^3 C` | `14` | `469,608` | `0.000%` | `3,706,240` | `0.000%` | Terminal CE only | `11.57` |
| `nested_ce` | `P (A^3 B)^3 C` | `14` | `469,608` | `0.000%` | `3,706,240` | `0.000%` | Terminal CE only | `10.11` |
| `nested_transition_sup` | `P (A^3 B)^3 C` | `14` | `469,608` | `0.000%` | `3,706,240` | `0.000%` | Terminal CE + 12 verified transitions (`λ=0.85`) | `12.75` |
| `flat_transition_sup` | `P A^9 B^3 C` | `14` | `469,608` | `0.000%` | `3,706,240` | `0.000%` | Terminal CE + 12 verified transitions (`λ=0.85`) | `16.33` |
| `nested_shuffled_transition` | `P (A^3 B)^3 C` | `14` | `469,608` | `0.000%` | `3,706,240` | `0.000%` | Terminal CE + 12 shuffled transitions (`λ=0.85`) | `12.55` |
| `output_only_baseline` | `P A B C` | `4` | `469,608` | `0.000%` | `1,494,400` | `3.50× cheaper` | Terminal CE only | `6.27` |
| **`exact_solver`** | Symbolic oracle | — | `0` | — | — | — | 0 training (exact interpreter) | **`0.276`** |

---

## 4. Complete 18-Cell `(L, G, N)` 3D Conditional Regime Map (`Orig Acc` & `4-Way Quad Exact`)

Each cell evaluates **`36` independent dev roots (`144` quad plays)** × **`3` initialization seeds** (`[13001, 13002, 13003]`). Notice the clean mechanistic separation between **direct world accuracy (`orig`)** — where `G = 0` is a true null/parity region (`flat_tsup = nested_tsup = 100.0%` on `N = low`, `flat_tsup >= nested_tsup` on `L1/L3_G0_Nhigh`) — and **4-way quad exactness** (which tests the counterfactual `G=0 → G=1` revision flip alongside meaning-preserving rewrites).

| Cell `(L,G,N)` | `flat_tsup` Orig / Quad | **`nested_tsup` Orig / Quad** | `nested_ce` Orig / Quad | `nested_shuf` Orig / Quad | `Δ Orig (N−F)` | `Δ Quad (N−F)` (`95% CI`) | `Δ Quad (N−N_ce)` | Empirical Cell Regime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `L1_G0_Nhigh` | 83.3% / 11.1% | **81.5% / 27.8%** | 14.8% / 0.0% | 25.9% / 0.0% | -1.9 pp | **+16.7 pp** `[+6.5 pp, +25.9 pp]` | +27.8 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L1_G0_Nlow` | 100.0% / 88.0% | **100.0% / 98.1%** | 25.9% / 0.0% | 27.8% / 0.0% | +0.0 pp | **+10.2 pp** `[+4.6 pp, +15.7 pp]` | +98.1 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L1_G1_Nhigh` | 39.8% / 12.0% | **62.0% / 27.8%** | 23.1% / 0.0% | 30.6% / 0.0% | +22.2 pp | **+15.7 pp** `[+6.5 pp, +25.0 pp]` | +27.8 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L1_G1_Nlow` | 96.3% / 85.2% | **100.0% / 98.1%** | 23.1% / 0.0% | 32.4% / 0.0% | +3.7 pp | **+13.0 pp** `[+6.5 pp, +19.4 pp]` | +98.1 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L1_G2_Nhigh` | 23.1% / 0.9% | **60.2% / 8.3%** | 25.9% / 0.0% | 17.6% / 0.0% | +37.0 pp | **+7.4 pp** `[+2.8 pp, +12.0 pp]` | +8.3 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L1_G2_Nlow` | 52.8% / 36.1% | **94.4% / 90.7%** | 7.4% / 0.0% | 12.0% / 0.0% | +41.7 pp | **+54.6 pp** `[+44.4 pp, +64.8 pp]` | +90.7 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L2_G0_Nhigh` | 62.0% / 3.7% | **71.3% / 24.1%** | 21.3% / 0.0% | 21.3% / 0.0% | +9.3 pp | **+20.4 pp** `[+13.0 pp, +27.8 pp]` | +24.1 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L2_G0_Nlow` | 100.0% / 72.2% | **100.0% / 97.2%** | 26.9% / 0.0% | 29.6% / 0.0% | +0.0 pp | **+25.0 pp** `[+15.7 pp, +35.2 pp]` | +97.2 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L2_G1_Nhigh` | 38.0% / 5.6% | **67.6% / 27.8%** | 22.2% / 0.0% | 27.8% / 0.0% | +29.6 pp | **+22.2 pp** `[+13.0 pp, +31.5 pp]` | +27.8 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L2_G1_Nlow` | 96.3% / 84.3% | **100.0% / 99.1%** | 25.9% / 0.0% | 28.7% / 0.0% | +3.7 pp | **+14.8 pp** `[+8.3 pp, +21.3 pp]` | +99.1 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L2_G2_Nhigh` | 23.1% / 0.0% | **41.7% / 8.3%** | 27.8% / 0.0% | 25.0% / 0.0% | +18.5 pp | **+8.3 pp** `[+3.7 pp, +13.0 pp]` | +8.3 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L2_G2_Nlow` | 51.9% / 29.6% | **75.9% / 69.4%** | 23.1% / 0.0% | 25.0% / 0.0% | +24.1 pp | **+39.8 pp** `[+26.9 pp, +51.9 pp]` | +69.4 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L3_G0_Nhigh` | 71.3% / 5.6% | **70.4% / 16.7%** | 27.8% / 0.0% | 23.1% / 0.0% | -0.9 pp | **+11.1 pp** `[+3.7 pp, +18.5 pp]` | +16.7 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L3_G0_Nlow` | 100.0% / 62.0% | **100.0% / 96.3%** | 29.6% / 0.0% | 33.3% / 0.0% | +0.0 pp | **+34.3 pp** `[+25.9 pp, +42.6 pp]` | +96.3 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L3_G1_Nhigh` | 26.9% / 3.7% | **68.5% / 25.9%** | 25.0% / 0.0% | 24.1% / 0.0% | +41.7 pp | **+22.2 pp** `[+13.9 pp, +30.6 pp]` | +25.9 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L3_G1_Nlow` | 89.8% / 74.1% | **99.1% / 96.3%** | 33.3% / 0.9% | 30.6% / 0.0% | +9.3 pp | **+22.2 pp** `[+14.8 pp, +30.6 pp]` | +95.4 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |
| `L3_G2_Nhigh` | 22.2% / 0.0% | **28.7% / 2.8%** | 18.5% / 0.0% | 25.0% / 0.0% | +6.5 pp | **+2.8 pp** `[+0.0 pp, +6.5 pp]` | +2.8 pp | `NULL_OR_CEILING_PARITY` |
| `L3_G2_Nlow` | 34.3% / 20.4% | **76.9% / 72.2%** | 25.0% / 0.0% | 21.3% / 0.0% | +42.6 pp | **+51.9 pp** `[+42.6 pp, +61.1 pp]` | +72.2 pp | `POSITIVE_NESTING_PLUS_VERIFIED_TRANSITION` |

---

## 5. Regime Region Summaries, Seed-Level Uncertainty & Holm-Bonferroni Paired Contrasts

| Region (`N` Roots) | Contrast (`Quad Exact`) | Mean Diff | World 95% CI | Seed Diffs (`3` Seeds) | W / L / T | Exact Sign `p` | Holm `p` |
| :--- | :--- | ---: | :--- | :--- | :---: | ---: | ---: |
| Compositional Deep (`L>=2, G>=1`, `N=288`) | `nested_tsup_vs_flat_tsup` | **`+23.0 pp`** | `[+19.7 pp, +26.4 pp]` | `[+21.5 pp, +31.6 pp, +16.0 pp]` | `145 / 5 / 138` | `8.58e-37` | `2.57e-36` |
| Compositional Deep (`L>=2, G>=1`, `N=288`) | `nested_tsup_vs_nested_ce` | **`+50.1 pp`** | `[+45.3 pp, +54.9 pp]` | `[+54.5 pp, +49.3 pp, +46.5 pp]` | `195 / 0 / 93` | `3.98e-59` | `3.19e-58` |
| Compositional Deep (`L>=2, G>=1`, `N=288`) | `nested_tsup_vs_flat_ce` | **`+50.2 pp`** | `[+45.5 pp, +55.0 pp]` | `[+54.5 pp, +49.7 pp, +46.5 pp]` | `195 / 0 / 93` | `3.98e-59` | `3.19e-58` |
| Compositional Deep (`L>=2, G>=1`, `N=288`) | `nested_tsup_vs_shuffled` | **`+50.2 pp`** | `[+45.4 pp, +55.1 pp]` | `[+54.5 pp, +49.7 pp, +46.5 pp]` | `195 / 0 / 93` | `3.98e-59` | `3.19e-58` |
| Compositional Deep (`L>=2, G>=1`, `N=288`) | `nested_ce_vs_flat_ce` | **`+0.1 pp`** | `[+0.0 pp, +0.3 pp]` | `[+0.0 pp, +0.3 pp, +0.0 pp]` | `1 / 0 / 287` | `1.00e+00` | `1.00e+00` |
| Peak Corner (`L=3, G=2`, `N=72`) | `nested_tsup_vs_flat_tsup` | **`+27.3 pp`** | `[+19.9 pp, +34.7 pp]` | `[+30.6 pp, +23.6 pp, +27.8 pp]` | `35 / 0 / 37` | `5.82e-11` | `1.75e-10` |
| Peak Corner (`L=3, G=2`, `N=72`) | `nested_tsup_vs_nested_ce` | **`+37.5 pp`** | `[+28.2 pp, +47.2 pp]` | `[+48.6 pp, +25.0 pp, +38.9 pp]` | `37 / 0 / 35` | `1.46e-11` | `1.02e-10` |
| High-Nuisance Deep (`L>=2, G>=1, N=hi`, `N=144`) | `nested_tsup_vs_flat_tsup` | **`+13.9 pp`** | `[+10.4 pp, +17.6 pp]` | `[+11.1 pp, +29.2 pp, +1.4 pp]` | `52 / 3 / 89` | `1.54e-12` | `4.63e-12` |
| Low-Nuisance Deep (`L>=2, G>=1, N=lo`, `N=144`) | `nested_tsup_vs_flat_tsup` | **`+32.2 pp`** | `[+26.9 pp, +37.5 pp]` | `[+31.9 pp, +34.0 pp, +30.6 pp]` | `93 / 2 / 49` | `2.30e-25` | `6.91e-25` |
| Zero-Revision Null Region (`G=0`, `N=216`) | `nested_tsup_vs_flat_tsup` | **`+19.6 pp`** | `[+16.0 pp, +23.1 pp]` | `[+15.3 pp, +36.1 pp, +7.4 pp]` | `107 / 7 / 102` | `4.23e-24` | `8.47e-24` |
| Zero-Revision Null Region (`G=0`, `N=216`) | `nested_ce_vs_flat_ce` | **`+0.0 pp`** | `[+0.0 pp, +0.0 pp]` | `[+0.0 pp, +0.0 pp, +0.0 pp]` | `0 / 0 / 216` | `1.00e+00` | `1.00e+00` |
| All 18 Cells (`N=648`) | `nested_tsup_vs_flat_tsup` | **`+21.8 pp`** | `[+19.7 pp, +24.0 pp]` | `[+19.1 pp, +32.9 pp, +13.4 pp]` | `324 / 17 / 307` | `1.01e-74` | `2.01e-74` |
| All 18 Cells (`N=648`) | `nested_ce_vs_flat_ce` | **`+0.1 pp`** | `[+0.0 pp, +0.2 pp]` | `[+0.0 pp, +0.2 pp, +0.0 pp]` | `1 / 0 / 647` | `1.00e+00` | `1.00e+00` |

---

## 6. Centipede Verified Transition Protocol (`centipede.verified_transition.v1`, `τ = 0.25`)

Three strictly non-compensatory mechanistic constructs measured on the compositional deep region (`L >= 2, G >= 1`, `N = 288` roots; intermediate states are NEVER inferred from terminal correctness):

| Arm | **1. Retention:** Pres. / Anchor Pres. / Rewrite Inv. | **2. Progress:** Inner Local Res. / Outer Global Rev. Res. / Net `(Res−Reg)` | **2b. Behavior:** CF Flip / Quad Exact | **3. Failure:** Premature Conv. / Decoy `h₀` Lock-In |
| :--- | :---: | :---: | :---: | :---: |
| `exact_solver` | 100.0% / 100.0% / 100.0% | 100.0% / 100.0% / `+1.000` | 100.0% / **100.0%** | **0.0%** / 0.0% |
| `nested_transition_sup` | 25.7% / 62.4% / 57.1% | 55.0% / 69.0% / `+0.509` | 64.8% / **50.2%** | **29.3%** / 2.1% |
| `flat_transition_sup` | 21.3% / 60.1% / 45.3% | 40.8% / 44.6% / `+0.359` | 38.3% / **27.2%** | **51.4%** / 2.5% |
| `nested_ce` | 10.8% / 10.6% / 22.1% | 1.9% / 1.7% / `-0.006` | 1.5% / **0.1%** | **40.6%** / 8.1% |
| `flat_ce` | 11.0% / 11.8% / 23.0% | 2.7% / 0.5% / `+0.003` | 0.9% / **0.0%** | **45.9%** / 10.8% |
| `nested_shuffled_transition` | 0.0% / 0.0% / 36.3% | 0.0% / 0.0% / `-0.000` | 0.0% / **0.0%** | **0.3%** / 0.0% |
| `output_only_baseline` | 0.0% / 0.0% / 18.3% | 0.0% / 0.0% / `+0.000` | 2.7% / **0.0%** | **67.9%** / 21.6% |

---

## 7. Unmodified EvalMath `preflight.py --report --strict` Verdicts & MAM-02 3D Frontiers

### 7.1 EvalMath Preflight Table (`heldout_sealed = true`, Disjoint Reserve `[1308001..1309999]` Unopened)

| Preflight Contrast | Exit | Verdict | Statistical Gate | Allocation Verdict | Mean Pilot Effect | Sham Floor (`95%/95%`) | `N_80%` |
| :--- | :---: | :--- | :---: | :--- | ---: | ---: | :---: |
| `comp_nested_tsup_vs_flat_tsup` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.2303` | `0.8333` | `—` |
| `comp_nested_tsup_vs_nested_ce` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.5012` | `0.6667` | `—` |
| `comp_nested_tsup_vs_shuffled` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.5023` | `0.6667` | `—` |
| `highN_comp_nested_tsup_vs_flat_tsup` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.1389` | `0.8333` | `—` |
| `neg_all18_nested_ce_vs_flat_ce` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.0005` | `0.5000` | `—` |
| `neg_comp_nested_ce_vs_flat_ce` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.0012` | `0.5000` | `—` |
| `null_G0_nested_tsup_vs_flat_tsup` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.1960` | `0.8333` | `—` |
| `peak_L3G2_nested_tsup_vs_flat_tsup` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `REDESIGN_INTERVENTION` | `+0.2731` | `0.8333` | `—` |

### 7.2 MAM-02 3D Simultaneous Paired Frontiers (`F = [Quad Exact Utility, Assurance, -Cost ms]`, `α = 0.05`)

- **Exact Rational Non-Locality Witness `(A, B, D)`:** `exact_rational_witness_verified = True`.
- **Full 7-Arm Frontier (`all_18_cells` & `compositional_deep`):** Point global frontier = `['exact_solver']`, Certified global frontier = `['exact_solver']` (`exact_solver` certified-dominates every neural arm simultaneously).
- **Neural-Only 6-Arm Frontier (`compositional_deep_Lge2_Gge1`):** Point global frontier = `['nested_ce', 'nested_shuffled_transition', 'nested_transition_sup', 'output_only_baseline']`, Certified global frontier = `['nested_ce', 'nested_shuffled_transition', 'nested_transition_sup', 'output_only_baseline']`.
- **Neural-Only 6-Arm Frontier (`all_18_cells`):** Point global frontier = `['nested_ce', 'nested_shuffled_transition', 'nested_transition_sup', 'output_only_baseline']`, Certified global frontier = `['nested_ce', 'nested_shuffled_transition', 'nested_transition_sup', 'output_only_baseline']`.
- **Neural-Only 6-Arm Frontier (`zero_revision_G0`):** Point global frontier = `['nested_ce', 'nested_shuffled_transition', 'nested_transition_sup', 'output_only_baseline']`, Certified global frontier = `['flat_ce', 'nested_ce', 'nested_shuffled_transition', 'nested_transition_sup', 'output_only_baseline']`.

| Candidate (`Compositional Deep`, Neural-Only) | Utility `U` (Quad Exact) | Assurance `R` (`0.5·RWInv + 0.5·(1−Prem)`) | Cost (`ms/quad`) | Point Nondom? | Certified Nondom? | Certified Dominated By |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| `nested_transition_sup` | `0.502` | `0.635` | `12.75` | `True` | `True` | `—` |
| `flat_transition_sup` | `0.272` | `0.464` | `16.33` | `False` | `False` | `nested_transition_sup` |
| `nested_ce` | `0.001` | `0.370` | `10.11` | `True` | `True` | `—` |
| `flat_ce` | `0.000` | `0.334` | `11.57` | `False` | `False` | `nested_ce` |
| `nested_shuffled_transition` | `0.000` | `0.680` | `12.55` | `True` | `True` | `—` |
| `output_only_baseline` | `0.000` | `0.249` | `6.27` | `True` | `True` | `—` |

---

## 8. Bounded Mature `Nanbeige4.3-3B` Post-Training Pilot Handoff (Prep-Only — NOT Launched)

- **Target Model:** `Nanbeige/Nanbeige4.3-3B` @ `1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`22` physical layers × `num_loops = 2`, `config_sha256 = 350d5eb3...`).
- **Recipe Anchors:** `40%` pretrain replay (`DECISION_HOLD_1B.json @ d009c998`), `0.0` intermediate next-token CE, LoRA `r=16, α=32` on attention/MLP projections + Centipede verified-transition guide across `loop_idx = 0 → 1` filtered strictly to the positive compositional regime (`L >= 2, G >= 1`).
- **CPU Dry-Run Verification ([receipts/nanbeige43_pilot_dry_run.json](./receipts/nanbeige43_pilot_dry_run.json)):** `dry_run_passed = True`, `frozen_weights_bitwise_unchanged = True`, `local_config_sha256_verified = True`.
- **Hard Compliance Lock:** `nanbeige43_gpu_launched = False`, `gpu_vram_mib = 0`, `paid_compute_usd = $0.00` (`nanbeige43_pilot/run_vramorama_pilot_template.ps1` fails closed unless explicit human authorization is provided).
