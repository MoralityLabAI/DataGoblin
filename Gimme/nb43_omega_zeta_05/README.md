# NB43-OMEGA-ZETA-05: Semantic-Boundary & Authorization-Calibrated DAB Continuation (600K)

Continues from the banked PR [#391](https://github.com/MoralityLabAI/DataGoblin/pull/391) frozen incumbent (`ebr_tgr13_dab_frozen_control_1p2m`, SHA-256 `fafd6567e3ba9cf8e2d79fb5816529995e6259beb832dd31ff76f5d243b8a262`) for `600,000` exact SFT tokens (`4 x 150K` waves, `$0.00` local RTX 5080, signed `2.51M` EBR graft preserved, CE-only, frozen `Nanbeige4.3-3B@1839e48b` BF16) to test EvalMath's non-compensable competence-vs-authorization boundary separation.

## Headline Outcomes

- **Competence & Retention — 15-Arm All-Time Highs (`PASS`):** `PRIM = 86.30%` (`no_spec`, `cur_prim` premature stop `0.0%`), `COMP = 41.38%` (`spec`) / `41.09%` (`no_spec`), `ETQ Comp = 73.33%` (both arms, `QUARANTINE` exact `0% -> 20%`, strict FA `16.7% -> 15.0%`), `RW_jt = 66.67%` (`spec`), `Canary-40 = 90.0%` (`36/40`, full frozen-base parity!).
- **Authorization Boundary Gate — Candid Negative Finding (`FAIL` on both arms):** Capping `con_comp_accept` (`36% -> 10.8%`) in `no_spec` cut canonical `con_ood_zero_shot_fa` by `-20 pp` (`75% -> 55%`; Probe48 `75% -> 68.8%`), whereas adding `37%` synthetic `metadata.audit_ext` spec-grounding clauses *worsened* OOD FA by `+15 pp` (`70%` canonical / `75%` Probe48), falsifying out-of-schema synthetic spec-grounding and proving CE-only polarity rebalancing alone does not clear EvalMath's non-compensable authorization boundary (`<= 20%` OOD FA, `<= 35%` QUAR FA).
- **Private HF Bank (Remote LFS SHA-256 Verified):** https://huggingface.co/datasets/AlephFunk/nb43-omega-zeta-05-checkpoints/tree/e47ecab623c5d58b037c1bb3e0c56b1ade984399

## Package Layout

- [REPORT.md](REPORT.md): Full EvalMath non-compensable split-gate analysis, 15-arm table, ablation falsification, and verified HF bank URIs.
- [boundary_dab_verifier.py](boundary_dab_verifier.py): Semantic-boundary DAB verifier (hard `con_comp` `ACCEPT <= 18%` ceiling + `quar_over_eval` floor) & `evaluate_evalmath_split_gate` (zero `torch`).
- [boundary_dab_corpus.py](boundary_dab_corpus.py): Leak-free synthetic spec-grounding pool, split `QUARANTINE` pool, and root-disjoint `evalmath_auth_probe_48` (`test_reserved_accessed: false`).
- [boundary_dab_controller.py](boundary_dab_controller.py): Pure stdlib `BoundaryDABController` with sub-stratum floors, hard caps, `1.00x` non-repeat, and exact `0`-token closure.
- [train_eval_omega_zeta_05_5080.py](train_eval_omega_zeta_05_5080.py): Local RTX 5080 dual-arm `600K` ablation runner (`$0.00`).
- [test_nb43_omega_zeta_05.py](test_nb43_omega_zeta_05.py): Offline CPU unit tests (Python 3.10+ CI-safe).
- [receipts/](receipts/) & [SHA256SUMS.txt](SHA256SUMS.txt): Committed scrubbed receipts, curricula, `evalmath_auth_probe_48` parent baseline, HF bank manifest, and SHA-256 index.

## Quick Verification (Offline CPU)

```bash
ruff check --target-version py310 .
pytest -v Gimme/nb43_omega_zeta_05 Gimme/nb43_omega_zeta_04 Gimme/nb43_omega_zeta_03 Gimme/nb43_omega_zeta_02 Gimme/nb43_omega_zeta_01 Gimme/nb43_omega_01 Gimme/nb43_dg_curation_01
```
