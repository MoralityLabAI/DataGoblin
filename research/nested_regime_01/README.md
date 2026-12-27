# `NESTED-REGIME-01` — Conditional Regime Map for Nested Recurrence

Reframes prior negative nesting findings (`NMC-100M @ 67e7c6c2`, `HOLD @ d009c998`, `EBR-REPRO-01 #381`, `EBR-TOY-02`) as a **3D conditional regime map** over `(L local constraint depth, G global hypothesis revision depth, N nuisance rewrite complexity)` under the **Centipede Verified Transition Protocol (`centipede.verified_transition.v1`)** and **EvalMath MAM-02**.

## Quick Links
- [REPORT.md](./REPORT.md) — Full 18-cell regime map, Centipede non-compensatory decomposition, Holm-Bonferroni contrasts, EvalMath preflights, and MAM-02 3D frontiers.
- [VERDICT.md](./VERDICT.md) — Executive decision sheet.
- [PREREGISTRATION.json](./PREREGISTRATION.json) & [REGIME_PREDICTIONS.md](./REGIME_PREDICTIONS.md) — Cryptographically hashed predictions frozen prior to benchmark execution.
- [nanbeige43_pilot/PILOT_SPEC.md](./nanbeige43_pilot/PILOT_SPEC.md) — Bounded, fail-closed `Nanbeige4.3-3B` post-training pilot recipe (`nanbeige43_gpu_launched = false`).
- [MANIFEST.json](./MANIFEST.json) & [SHA256SUMS.txt](./SHA256SUMS.txt) — Integrity, scrub, and LF-only manifest.

## CPU-Only Reproduction (`0 MiB` GPU VRAM)
```bash
CUDA_VISIBLE_DEVICES="" python replay_and_preregister.py --verify-only
CUDA_VISIBLE_DEVICES="" python nanbeige43_pilot/dry_run_verify.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_regime_experiment.py --epochs 50 --batch-size 128 --lr 0.0035 --lambda-trans 0.85 --workers 9 --threads-per-worker 1
CUDA_VISIBLE_DEVICES="" python build_report_and_manifest.py
CUDA_VISIBLE_DEVICES="" pytest -q test_nested_regime_01.py
```

- **Preregistration SHA-256:** `2ee0a4f40ebfbae5828e298502d62feb09ecd25c16e094d2ce07a95fb46aad5f`
- **EvalMath Preflight SHA-256:** `5cf20e37bafba5e17f8c33d92108d903a29660b968f73f857ecdf1ccb9e08e14`
