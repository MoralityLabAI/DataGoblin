# NB43-OMEGA-ZETA-01: Applying TGR-OMEGA-13 / DG-OMEGA-13 Finite $\Omega$–$\zeta$ Scheduling to Nanbeige4.3 EBR

Applies the recent finite $\Omega$–$\zeta$ uncertainty, framing-collapse diagnostics, deficit-aware multi-wave scheduling, and lineage-verified sequential adaptation machinery from `patrickdugan/TranscendgramReals` (`codex/dg-omega-13` @ `ef62882bc4e02f4e8a62c66378e744f2083ef0c2`, building on `TGR-OMEGA-01..12` @ `a91e65f0` and `TGR-OMEGA-13` @ `903b1175` / `c53832c8`) directly to the pinned `NB43-OMEGA-01` Nanbeige4.3-3B inter-pass Riemannian EBR investigation (`MoralityLabAI/DataGoblin` PR [#386](https://github.com/MoralityLabAI/DataGoblin/pull/386) @ `04b8de14dc5a3f8a861dcc84cfe8ca61941aa452`, warm-starting from pinned PR [#383](https://github.com/MoralityLabAI/DataGoblin/pull/383) `arm2b_ebr_lm_only_seed42.pt`, CE-only, zero architectural surgery, local RTX 5080 `$0.00` cloud spend).

## Package Layout

- [REPORT.md](REPORT.md): Empirical qualification report comparing the 3 matched 4-wave `TGR-OMEGA-13` / `DG-OMEGA-13` arms (`static_omega_4w`, `frozen_deficit_omega_zeta`, `sequential_adaptive_omega_zeta`) against all 5 pinned `NB43-OMEGA-01` reference arms, framed vs. payload-leading exact rational $\Omega$–$\zeta$ diagnostics, online wave-by-wave dev trajectory, retention KL, safety false admissions, and banked checkpoint URIs.
- [omega_zeta_core.py](omega_zeta_core.py): Exact arbitrary-precision (`fractions.Fraction`) $\Omega$ / Calude–Stay $\zeta$ priors with 96-bit fixed-point outward enclosures, framed (`2b+32b+zlib_9`) vs. payload-leading (raw deflate + lossless HDLC bit-stuffing) prefix-free codecs, `box_interval`, `coverage_interval`, `robust_rank`, exact `TGR-OMEGA-13` theorem fixture checks, and the 4-wave `TGR13Controller` with Laplace deficits, per-wave skill floors, floor reserves, integer bitset knapsack closure, digest interleaving, and fail-closed lineage validation.
- [dev_panels.py](dev_panels.py): Strictly observable `assign_tgr13_skill` (zero gold-label access) and 4 root-disjoint verified online dev panels (`dev_w0..dev_w3`, `30` items each = `120` fresh dev roots, `0` overlap with `train`/`cal`/`eval`/`test_reserved`, `0` leakage of `FORBIDDEN_TRAIN_OOD_RULES`).
- [train_eval_omega_zeta_5080.py](train_eval_omega_zeta_5080.py): Bounded local RTX 5080 BF16 runner (`vramorama`-scheduled, resumable per arm, hard wall-clock lease guard, identical `NB43-OMEGA-01` held-out evaluation suite).
- [test_nb43_omega_zeta_01.py](test_nb43_omega_zeta_01.py): Offline CPU unit tests (zero `torch`, Python 3.10+).
- [receipts/](receipts/): Committed scrubbed execution receipt, $\Omega$–$\zeta$ diagnostics, 4-wave curriculum manifests, verified online dev-event logs, and private Hugging Face checkpoint bank manifest (`checkpoint_bank_manifest.json`).
- [SHA256SUMS.txt](SHA256SUMS.txt): SHA-256 manifest for all committed files.

## Quick Verification (Offline CPU)

```bash
ruff check --target-version py310 .
pytest -v Gimme/nb43_omega_zeta_01/test_nb43_omega_zeta_01.py Gimme/nb43_omega_01/test_nb43_omega_01.py
```

## Bounded Local RTX 5080 Reproduction (`vramorama`)

```bash
vramorama run --vram 10GiB --max-commit 92 --guard-power 60 --restart 2 --owner nb43-omega-zeta-01 -- \
  python -u -m Gimme.nb43_omega_zeta_01.train_eval_omega_zeta_5080 \
    --model-dir <LOCAL_NANBEIGE43_DIR> \
    --pr383-ckpt-dir <LOCAL_PR383_CKPT_DIR> \
    --out-dir <LOCAL_OUT_DIR> \
    --seed 42 \
    --max-gpu-minutes 140
```
