# `NESTED-REGIME-01` Decision Sheet & Conditional Regime Verdict

| Scope / Regime | Key Measured Contrast (`Orig` & `4-Way Quad Exact`) | EvalMath / MAM-02 Status | Verdict |
| :--- | :--- | :--- | :--- |
| **Positive Regime (`L>=2, G>=1`, `N=288`)** | `nested_tsup` `50.2%` quad (`69.8%` orig) vs `flat_tsup` `27.2%` (`+23.0 pp` quad, Holm `p=2.57e-36`); vs `nested_ce` `+50.1 pp` | `nested_transition_sup` **certified-dominates** `flat_transition_sup` on all 3 MAM-02 axes; EvalMath preflight `TARGET_BELOW_EFFECT_FLOOR` (exit `2`) due to `N=high` rewrite sham floor `0.833` | **POSITIVE DEV REGIME IDENTIFIED; HOLD SEALED CONFIRM UNTIL `N=high` REWRITE SHAM REDUCED** |
| **Peak Compositional Corner (`L=3, G=2`, `N=72`)** | `nested_tsup − flat_tsup` = `+27.3 pp` quad (Holm `p=1.75e-10`; `+51.9 pp` on `N=low`, `+2.8 pp` capacity ceiling on `N=high`) | Preflight: `TARGET_BELOW_EFFECT_FLOOR` (exit `2`) | **PEAK NESTING ADVANTAGE (`N=low`) / CAPACITY BOUNDARY (`N=high`)** |
| **Negative Region A — Zero Global Revision (`G=0`, `N=216`)** | Direct `orig_acc`: `nested_tsup` `87.2%` vs `flat_tsup` `86.1%` (`+1.1 pp`, Holm `p=0.942`; exact `100.0%` tie on all `N=low`, `flat > nested` on `L1/L3_G0_Nhigh`) | Quad flip (`+19.6 pp`) arises solely from counterfactual `G=0→1`; preflight exit `2` | **BANKED NULL REGION (NO NESTING GAIN WITHOUT GLOBAL REVISION)** |
| **Negative Region B — Ordinary CE (`all_18`, `N=648`)** | `nested_ce − flat_ce` = `+0.1 pp` quad (`0.1%` vs `0.0%`, Holm `p=1.0`; `40.6%–56.9%` premature conv.) | Preflight: `TARGET_BELOW_EFFECT_FLOOR` (exit `2`) | **BANKED NEGATIVE (REPRODUCES `100M @ 67e7c6c2` & `EBR #381`)** |
| **Negative Control — Shuffled Transitions (`L>=2, G>=1`)** | `nested_tsup − nested_shuffled_transition` = `+50.2 pp` quad (Holm `p=3.19e-58`; shuffled gets `0.0%` utility) | Preflight: `TARGET_BELOW_EFFECT_FLOOR` (exit `2`) | **PLACEBO REJECTED (VERIFIED TRANSITIONS REQUIRED)** |
| **Global Oracle Baseline (`exact_solver`)** | `100.0%` quad exact across all 18 cells in `0.276 ms/quad` | Sole certified global 7-arm MAM-02 frontier | **SYMBOLIC CEILING RETAINED** |
| **Mature `Nanbeige4.3-3B` Post-Training Pilot** | `40%` replay + Centipede `loop_0 → loop_1` LoRA spec + CPU dry-run PASS | `nanbeige43_gpu_launched = False`, `gpu_vram_mib = 0`, `$0.00` | **PREP COMPLETE — FAIL-CLOSED PENDING HUMAN SIGN-OFF** |

## Seal & Governance Compliance
- All historical sealed reserves (`nmc_confirm_sealed`, `nested_metacoda_100m/SHA256SUMS.json`, `BLC-17`, `BAE-05`, `GAUGE-05`, `NK-01/03`, `ebr_repro_01` confirm) untouched.
- Fresh `NESTED-REGIME-01` sealed confirm band `[1308001..1309999]` strictly unopened (`sealed_confirm_opened = false`).
- Zero GPU VRAM allocated (`torch.cuda.is_initialized() == False`), zero paid compute (`$0.00`), zero external contributors mentioned or tagged.
