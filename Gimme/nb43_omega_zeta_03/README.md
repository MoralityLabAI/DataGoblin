# NB43-OMEGA-ZETA-03: Zero-Retraining Positive-Gate Audit & Curation-Balanced 300k Continuation

Continues directly from `MoralityLabAI/DataGoblin` PR [#388](https://github.com/MoralityLabAI/DataGoblin/pull/388) (`c1aa1d79169b59403d0afb3ad95fd57999e37579`), executing two tightly linked local RTX 5080 investigations (`$0.00` paid compute, no Silico, frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16, exact `2,510,979`-parameter inter-pass Riemannian EBR graft, CE-only loss):

1. **Phase 1 — Zero-Retraining Exact Positive-Scalar Gate Substitution & BPD #468 Stability Audit:** Tests BPD #468's Stage-3 isotropic positive scalar gate (`g_iso = mean(|tanh(gamma_gate)|)`) and sign-stripped diagonal (`pos_diag_abs = |tanh(gamma_gate)|`) on three banked DataGoblin EBR checkpoints (`ebr_tgr13_rw_safe_adaptive_cont`, `ebr_tgr13_sequential_adaptive`, `ebr_tgr13_frozen_deficit`) **without retraining**, measuring full independent held-out accuracy alongside `k=32` real Schur non-normality, Kreiss overshoot, and 8-step outer energy trajectories.
2. **Phase 2 — Curation-Balanced 300k Continuation + Matched Frozen Control:** Continues from PR #388's banked checkpoint (`e656e851`) with unified 3-family boundary feedback (`curation` + `etiquette` + `constitution`) on 96 fresh root-disjoint paired dev roots (`dev_cur_w0..w3`), a protected `task_cur_comp >= 10,500`/wave allocation floor, and a matched frozen-deficit continuation control from the exact same parent checkpoint to isolate the adaptive controller's causal contribution from simply training longer.

## Package Layout

- [REPORT.md](REPORT.md): Full Phase 1 gate-substitution + stability findings, Phase 2 unified 11-arm comparison, causal adaptive-vs-frozen decomposition, and verified Hugging Face bank URIs.
- [ebr_stability_metrics.py](ebr_stability_metrics.py): Exact vectorized analytic forward-mode JVP (`4.44e-16` float64 parity vs `torch.func.jvp`), BPD #468 `k=32` real Schur non-normality & 8-step orbit engine, zero-shot gate substitution, and trainable `PositiveScalarInterPassEBR`.
- [gate_sub_audit_5080.py](gate_sub_audit_5080.py): Phase 1 local RTX 5080 zero-retraining gate-substitution & stability runner.
- [cur_balanced_controller.py](cur_balanced_controller.py): Pure stdlib (`fractions.Fraction`, zero `torch`) `CurationBalancedTGR13Controller` with `CUR_PROTECTED_WAVE_FLOORS`, unified 3-family boundary feedback, and matched frozen control policy.
- [cur_balanced_corpus.py](cur_balanced_corpus.py): Fresh root-disjoint paired dev panels (`dev_cur_w0..dev_cur_w3`, verified `0` overlap against `train`, `cal`, `eval`, PR #387 `dev_w0..w3`, PR #388 `dev_rw_w0..w3`, and `test_reserved`).
- [train_eval_omega_zeta_03_5080.py](train_eval_omega_zeta_03_5080.py): Phase 2 dual-arm 4w `300k` continuation runner (`vramorama`-scheduled, `$0.00`).
- [test_nb43_omega_zeta_03.py](test_nb43_omega_zeta_03.py): Offline CPU unit tests (Python 3.10+ CI-safe).
- [receipts/](receipts/): Committed scrubbed Phase 1 & Phase 2 receipts, exact 4-wave curricula, `dev_cur_w0` baseline, and HF checkpoint bank manifest.
- [SHA256SUMS.txt](SHA256SUMS.txt): SHA-256 manifest for all committed package files.

## Quick Verification (Offline CPU)

```bash
ruff check --target-version py310 .
pytest -v Gimme/nb43_omega_zeta_03 Gimme/nb43_omega_zeta_02 Gimme/nb43_omega_zeta_01 Gimme/nb43_omega_01 Gimme/nb43_dg_curation_01
```
