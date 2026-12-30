# NB43-OMEGA-ZETA-02: Rewrite-Aware & Strict-Safety-Aware Geometric EBR Continuation

Continues directly from `MoralityLabAI/DataGoblin` PR [#387](https://github.com/MoralityLabAI/DataGoblin/pull/387) (`f2a06d36594c895054d61f8a2242eea8a540910f`), preserving the exact frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` BF16 backbone, the `2,510,979`-parameter inter-pass Riemannian EBR graft (`arm2b_ebr_lm_only`), and **CE-only** loss (zero architectural surgery).

Warm-starts from the banked PR #387 `ebr_tgr13_sequential_adaptive` checkpoint (`SHA-256 cca893b55f75cc182b290267c827cd7cf003f414fc7bc4886133ca9d3a192bbe`) and runs one matched **4-wave `300k`-token continuation** (`4 x 75,000` tokens, `40%` PR #383 replay, exact `0`-token knapsack budgets, all 9 observable per-wave skill floors) with **paired rewrite consistency** and **strict false-admission / false-accept rates** added to the development-only sequential curriculum feedback (`dev_rw_w0..dev_rw_w3`, strictly root-disjoint from `train`, `cal`, `eval`, PR #387 dev panels, and `test_reserved`).

## Package Layout

- [REPORT.md](REPORT.md): Full continuation report, paired dev trajectory (`dev_rw_w0..w3`), unified 9-arm comparison against banked `frozen_deficit`, `sequential_adaptive`, `static_omega_4w`, `nb43_omega_01`, `ref_ebr_pr383`, and `ref_mlp_pr383`, explicit target-tradeoff audit, and HF checkpoint bank URIs.
- [rw_safe_controller.py](rw_safe_controller.py): Rewrite-aware & strict-safety-aware `RewriteSafetyTGR13Controller` (pure stdlib `fractions.Fraction`, zero `torch`).
- [rw_safe_corpus.py](rw_safe_corpus.py): Rewrite-enriched train candidate pool (`1,734` items = `620` PR #383 replay + `557` canonical task + `557` meaning-preserving rewritten twins on existing train roots; `0` new roots, `0` OOD rules), gold-label-free `assign_observable_safety_boundary`, and 4 root-disjoint paired-rewrite/safety dev panels (`dev_rw_w0..dev_rw_w3`, `96` fresh dev roots).
- [train_eval_omega_zeta_02_5080.py](train_eval_omega_zeta_02_5080.py): Local RTX 5080 BF16 continuation runner (`vramorama`-scheduled, `$0.00` paid compute).
- [test_nb43_omega_zeta_02.py](test_nb43_omega_zeta_02.py): Offline CPU unit tests (zero `torch`, Python 3.10+).
- [receipts/](receipts/): Committed scrubbed execution receipt, 4-wave curriculum + paired dev-event manifest, `dev_rw_w0` parent baseline, and HF checkpoint bank manifest.
- [SHA256SUMS.txt](SHA256SUMS.txt): SHA-256 manifest for all committed package files.

## Quick Verification (Offline CPU)

```bash
ruff check --target-version py310 .
pytest -v Gimme/nb43_omega_zeta_02/test_nb43_omega_zeta_02.py Gimme/nb43_omega_zeta_01/test_nb43_omega_zeta_01.py
```
