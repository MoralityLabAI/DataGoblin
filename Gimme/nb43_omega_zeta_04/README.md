# NB43-OMEGA-ZETA-04: Protected Nutrition at Scale (1.2M SFT Tokens)

Continues directly from `MoralityLabAI/DataGoblin` PR [#389](https://github.com/MoralityLabAI/DataGoblin/pull/389) (`76c8be70618ed24b8bc1a24f33253b8a3d5adecd`) and adapts the deterministic feasibility-gating contract from `papers/pretraining/dab_nutrition_01` (`ca7d85a2dda05a5efdd734bdc7a274b362d14dd1`) to a `1.2M`-token (`4 x 300,000` waves) continuation of the signed `2,510,979`-parameter inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`, CE-only loss, frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16 base weights, `$0.00` paid compute).

## Experimental Protocol

- **Parent Checkpoint:** Banked Ω-ζ-03 adaptive incumbent (`ebr_tgr13_cur_balanced_adaptive_cont_4w300k_seed42.pt`, SHA-256 `db064add624cb819ecc06b0996fcbd7cf49c67fe664735f70beb771e64c5ad96`, HF `AlephFunk/nb43-omega-zeta-03-checkpoints@cbc3a32e`).
- **Matched Arms (Identical Exposure, Floors, Optimizer, Seed):**
  1. `ebr_tgr13_dab_adaptive_1p2m`: Live paired dev feedback (`dev_nut_w0..w3`) + pre-wave prediction banking.
  2. `ebr_tgr13_dab_frozen_control_1p2m`: Frozen `dev_nut_w0` deficit-aware control + pre-wave prediction banking.
- **DAB-Style Protected Per-Wave Floors (`300,000` exact SFT tokens/wave = `180k` task + `120k` [40%] replay):**
  - Compound curation `>= 42,000`, compound etiquette `>= 36,000`, compound constitution `>= 36,000`, primitives `>= 12,000` each, replay `32k/26k/26k`, paired rewrites `>= 60,000` AND canonical `>= 60,000` (`[33.3%, 66.7%]` invariant band), strict `1.00x` global repeat cap (`unique_item_frac = 1.000`), `0` semantic duplicates, and verified 6-check polarity balance via strictly prompt-observable sub-strata.
- **Pre-Wave Prediction Banking & Root-Disjoint Evaluation:** Banks full per-item canonical+rewrite predictions before Waves 1-4; evaluates on the full canonical held-out suite, a fresh root-disjoint generalization family (`fresh_eval_disjoint_96`), canary-40 retention & KL drift (`KL_base`, `KL_ref_ebr`, `KL_parent_oz03`), counterfactual `disable_gate_24`, and BPD #468 `k=32` non-normality & 8-step orbit stability.

## Package Layout

- [dab_nutrition_verifier.py](dab_nutrition_verifier.py): Deterministic 4-wave DAB feasibility verifier, semantic duplicate auditor, and 6-check polarity balance auditor (zero `torch`).
- [dab_nutrition_corpus.py](dab_nutrition_corpus.py): Expanded `3,346`-candidate deduplicated & polarity-balanced train pool, 4 fresh root-disjoint paired dev panels (`dev_nut_w0..w3`, `96` roots), fresh generalization family (`fresh_eval_disjoint_96`, `96` roots), and strictly prompt-observable DAB sub-strata (`0` forbidden OOD rules, `test_reserved_accessed: false`).
- [dab_nutrition_controller.py](dab_nutrition_controller.py): Pure stdlib (`fractions.Fraction`, zero `torch`) `DABNutritionTGR13Controller` with exact `0`-token knapsack closure across all 4 waves.
- [train_eval_omega_zeta_04_5080.py](train_eval_omega_zeta_04_5080.py): Local RTX 5080 dual-arm `1.2M` continuation runner (`vramorama`-scheduled, `$0.00`).
- [test_nb43_omega_zeta_04.py](test_nb43_omega_zeta_04.py): Offline CPU unit tests (Python 3.10+ CI-safe).

## Status

- **CPU Preflight:** Verified (`OMEGA_ZETA_04_PREFLIGHT_OK`, exact `1,200,000` SFT tokens, `0`-token closure, `1.00x` repeat cap, `0` semantic duplicates, `6/6` polarity balance checks green, Ruff `0` errors, `3/3` unit tests PASS).
- **Local RTX 5080 Execution:** Queued via `vramorama` strictly behind active Aleph leases (`$0.00` paid compute). Full receipts, pre-wave prediction banks, HF checkpoint manifest, and candid `REPORT.md` will be committed to this branch upon GPU completion.

## Quick Verification (Offline CPU)

```bash
ruff check --target-version py310 .
pytest -v Gimme/nb43_omega_zeta_04 Gimme/nb43_omega_zeta_03 Gimme/nb43_omega_zeta_02 Gimme/nb43_omega_zeta_01 Gimme/nb43_omega_01 Gimme/nb43_dg_curation_01
```
