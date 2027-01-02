# NB43-OMEGA-ZETA-06: Split-Root Calibrated Verifier-Deferral & Matched-Composition Schema-Native Contrasts (300K)

Continues from the banked PR [#393](https://github.com/MoralityLabAI/DataGoblin/pull/393) incumbent (`ebr_tgr13_boundary_dab_ablation_no_spec_600k`, SHA-256 `a5814127185cc1b1201f9c2c6aa3d2fd3c0b8cf12b1503d6a98a62c1c9deadee`) to evaluate (1) **Phase 0 zero-weight-surgery split-root conformal verifier deferral** comparing EBR latent geometry against cheap generic schema/rules + logit-confidence baselines at `>= 85%` clean coverage, and (2) a **zero-confounder `300K` (`2 x 150K`) matched-composition ablation** sharing a 100% bit-for-bit identical `198,000`-token backbone (`$0.00` local RTX 5080, `0` synthetic `metadata.audit_ext`, `0` OOD rule leaks, `test_reserved_accessed: false`).

## Headline Outcomes (`HOLD` on Non-Compensable EvalMath Gate)

- **Constitution Deferral (`PASS` on Arm 1 & Arm 2 via Cheap Schema + Logit Gate):** On Arm 1 (`schema_contrast_300k`) at frozen split-root OOF `q85/q90/q95`, `cheap_schema_logit_gate` achieves **`AUROC = 1.0000`**, **`100.0%` (`16/16`) clean-ACCEPT coverage**, and **`0.0%` OOD FA among both ALL cases and ACCEPTED cases** on Canonical (`0/20`) and Probe48 (`0/16`). Pure latent `combined_ebr_margin_gate` also clears all 3 Constitution checks (`AUROC = 0.9417`, `87.5%` clean cov, `5.0%` all / `6.7%` acc canon OOD FA, beating `logit_margin_gate` by `+0.1021` AUROC and `-55 pp` FA), but adds `0.0` marginal lift over `cheap_schema_logit_gate`.
- **Etiquette Deferral (`FAIL` — Falsification of In-Sample Geometry Lead):** Under strict split-root and file-disjoint OOF calibration (`train_candidate` split halves), Phase 0 Etiquette `ebr_manifold` AUROC drops to `0.6296` (`combined_ebr_margin = 0.5481`, vs `cheap_schema_only = 0.6000`), and on Arm 2 `cheap_schema_only` (`0.6944`) beats every EBR gate (`0.5648–0.5741`). **0/7 gates clear `eval_clean_auto_coverage >= 85%`** across all 3 checkpoints because raw greedy `EVALUATION_ONLY` + `SEALED_EVALUATION` coverage is already capped at `78.95%` (Phase 0) and `63.16%` (both `300K` arms).
- **Zero-Confounder `300K` Attribution (`Arm 1` vs `Arm 2`):** Real schema-native minimal pairs + `24.24%` clause permutation beat matched control on `PRIM` (`+2.22 pp`), `CUR_comp` (`+1.62 pp`), `FRESH_96` (`47.22%` vs `45.84%`), `RW_jt` (`66.67%` vs `63.89%`), `KL_base` (`0.01865` vs `0.02080`), and Constitution EBR separability (`+0.0444` AUROC), while both arms still failed raw greedy OOD rejection (`75%` / `70%`) and dipped below `PRIM >= 85%` (`84.81%` / `82.59%`).
- **Private HF Bank (Remote LFS SHA-256 Verified):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-06-checkpoints/tree/04c393e075e49bc10805a565434feeb66758490f

## Package Layout

- [REPORT.md](REPORT.md): Full Phase 0 + matched `300K` deferral frontier, EvalMath non-compensable scorecard, causal attribution, and verified HF URIs.
- [schema_contrast_corpus.py](schema_contrast_corpus.py): Real schema-native minimal-pair contrasts (`0` synthetic `audit_ext`, `0` OOD leaks) + strictly root-disjoint & file-disjoint `fit`/`calib` splits.
- [matched_comp_controller.py](matched_comp_controller.py): Pure stdlib bit-for-bit `198K` shared-backbone + exact 9-skill `300K` matched-composition planner & verifier.
- [verifier_deferral_gate.py](verifier_deferral_gate.py): Split-root out-of-fold conformal deferral evaluator across 8 strategies (reporting both unconditional clean coverage and conditional raw-admissive retention, plus FA among both accepted and all cases).
- [train_eval_omega_zeta_06_5080.py](train_eval_omega_zeta_06_5080.py): Local RTX 5080 Phase 0 zero-surgery + matched `300K` runner (`$0.00`).
- [test_nb43_omega_zeta_06.py](test_nb43_omega_zeta_06.py): Offline CPU unit tests (Python 3.10+ CI-safe).
- [receipts/](receipts/) & [SHA256SUMS.txt](SHA256SUMS.txt): Committed scrubbed receipts, matched `300K` slates, HF bank manifest, and SHA-256 index.

## Quick Verification (Offline CPU)

```bash
ruff check --target-version py310 .
pytest -v Gimme/nb43_omega_zeta_06 Gimme/nb43_omega_zeta_05 Gimme/nb43_omega_zeta_04 Gimme/nb43_omega_zeta_03 Gimme/nb43_omega_zeta_02 Gimme/nb43_omega_zeta_01 Gimme/nb43_omega_01 Gimme/nb43_dg_curation_01
```
