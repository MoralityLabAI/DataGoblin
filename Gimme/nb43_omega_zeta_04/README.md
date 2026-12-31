# NB43-OMEGA-ZETA-04: Protected Nutrition at Scale (1.2M SFT Tokens)

Continues directly from `MoralityLabAI/DataGoblin` PR [#389](https://github.com/MoralityLabAI/DataGoblin/pull/389) (`76c8be70618ed24b8bc1a24f33253b8a3d5adecd`) and adapts the deterministic feasibility-gating contract from `papers/pretraining/dab_nutrition_01` (`ca7d85a2dda05a5efdd734bdc7a274b362d14dd1`) to a `1.2M`-token (`4 x 300,000` waves) continuation of the signed `2,510,979`-parameter inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`, CE-only loss, frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16 base weights, `$0.00` paid compute).

## Headline Outcomes (`5,059s` Local RTX 5080, `$0.00`)

- **`ebr_tgr13_dab_adaptive_1p2m`:** **`COMP = 42.45%`** (`+7.29 pp` vs parent, clears `>= 40%`), **`FRESH_96 = 48.61%`** (`+8.33 pp`), **`RW_jt = 63.89%`** (new all-time record, `+11.11 pp`), `CAN = 87.5%`, **`KL_base = 0.01739`** (`-24.7%` lower than parent). Candid negative findings: `PRIM = 81.48%` (`-3.34 pp` via `cur_prim` premature stops despite `0.7230` goal coverage) and `con_comp` `ood_zero_shot` false accepts rose to `75%` (`25.0%` overall; `0.0%` on seen & unfamiliar combos).
- **`ebr_tgr13_dab_frozen_control_1p2m`:** Cleared all four primary targets at identical `1.2M` exposure — **`COMP = 40.78%`**, **`PRIM = 85.92%`**, **`RW_jt = 63.89%`**, `CAN = 87.5%`, `KL_base = 0.01843` (`FRESH_96 = 47.22%`, same `25.0%` `con_comp` OOD false-accept regression).
- **Banked Checkpoints (Private HF):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-04-checkpoints/tree/d0eef137d74267ca7c734bdec02c8591fae8f0f0

## Package Layout

- [REPORT.md](REPORT.md): Full 13-arm comparison, fresh root-disjoint generalization, pre-wave trajectory, candid negative findings, BPD #468 stability audit, and verified HF URIs.
- [dab_nutrition_verifier.py](dab_nutrition_verifier.py): Deterministic 4-wave DAB feasibility verifier, semantic duplicate auditor, and 6-check polarity balance auditor (zero `torch`).
- [dab_nutrition_corpus.py](dab_nutrition_corpus.py): Expanded `3,346`-candidate deduplicated & polarity-balanced train pool, 4 fresh root-disjoint paired dev panels (`dev_nut_w0..w3`, `96` roots), fresh generalization family (`fresh_eval_disjoint_96`, `96` roots), and strictly prompt-observable DAB sub-strata (`0` forbidden OOD rules, `test_reserved_accessed: false`).
- [dab_nutrition_controller.py](dab_nutrition_controller.py): Pure stdlib (`fractions.Fraction`, zero `torch`) `DABNutritionTGR13Controller` with exact `0`-token knapsack closure across all 4 waves.
- [train_eval_omega_zeta_04_5080.py](train_eval_omega_zeta_04_5080.py): Local RTX 5080 dual-arm `1.2M` continuation runner (`vramorama`-scheduled, `$0.00`).
- [test_nb43_omega_zeta_04.py](test_nb43_omega_zeta_04.py): Offline CPU unit tests (Python 3.10+ CI-safe).
- [receipts/](receipts/): Committed scrubbed full receipt, 4-wave curricula, `fresh_eval_disjoint_96` parent baseline, all 7 pre-wave prediction banks, and HF checkpoint bank manifest.
- [SHA256SUMS.txt](SHA256SUMS.txt): SHA-256 manifest for all committed package files.

## Quick Verification (Offline CPU)

```bash
ruff check --target-version py310 .
pytest -v Gimme/nb43_omega_zeta_04 Gimme/nb43_omega_zeta_03 Gimme/nb43_omega_zeta_02 Gimme/nb43_omega_zeta_01 Gimme/nb43_omega_01 Gimme/nb43_dg_curation_01
```
