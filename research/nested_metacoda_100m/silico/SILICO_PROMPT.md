Work directly on `MoralityLabAI/DataGoblin`, branch `research/nested-metacoda-100m-tournament`, inside `research/nested_metacoda_100m/`. Do NOT explore unrelated directories, do NOT edit or rewrite any tournament Python files, and do NOT run exploratory sweeps.

Goal: run the frozen 7-arm Nested Meta-Coda 100M architecture tournament (`NMC-100M-PREREG-01`) on the verified `10,000,000`-position shard (`Aleph-10M-replacement-v2.zip`) using 2x parallel round-robin across all 7 arms x 2 paired initialization seeds (14 cells) to collect an initial screening signal, verify exact throughput/wall-time and `M1` meta-coda calibration, and shortlist 2-3 near-winners for the follow-up 100M TPU run. Execute straight through within the compute cap and return one compact final report.

Compute & RU cap:
- Allocate ONE BF16 GPU >=24 GB VRAM; prefer the lowest-RU option available in order: `1x L40S 48GB` -> `1x A100 40GB/80GB` -> `1x H100 80GB` (or `1x L4 24GB` if cheaper). Never allocate multi-GPU nodes.
- Hard wall-clock cap: `2700s` (`0.75` GPU-hours). Expected runtime for all 14 cells (2x parallel): ~12-15 min on H100 (~0.25 H100-h), ~22-28 min on A100/L40S (~0.45 GPU-h).
- Keep all effective-batch settings invariant (`32,768` tok/step via `run_silico.sh` VRAM auto-tuning: `workers=2, batch=4, grad_accum=4` on >=32 GB VRAM, or `workers=2, batch=2, grad_accum=8` on 24 GB VRAM).
- Do NOT substitute `tiny_smoke` or finish with a CPU-only run. All 7 arms must run at preset `100m_param` (`100,829,440` unique params, 14 physical blocks, 24 logical visits).

Straight-through launch (choose Docker OR direct container execution):
1. Direct container execution (fastest startup, zero Docker rebuild):
   ```bash
   git clone --depth 1 --branch research/nested-metacoda-100m-tournament \
     https://github.com/MoralityLabAI/DataGoblin.git /work/DataGoblin
   cd /work/DataGoblin
   bash research/nested_metacoda_100m/silico/run_silico.sh --mode gpu --hard-limit-s 2700
   ```
2. Or build/run the reproducible OCI image from repo root (`research/nested_metacoda_100m/silico/Dockerfile`, base `nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924`, EvalMath pinned at `3f79deadc4aa94baecdbb49031e701ca63289d19`), mounting artifacts at `$SILICO_EXPERIMENT_ARTIFACTS_DIR`.

Data staging (fail-closed, 36.7 MB, zero model weight downloads):
- `run_silico.sh` validates `research/nested_metacoda_100m/silico/INPUTS.lock.json` (`nmc_10m_silico_data_v1.tar.gz`, `36,722,529` bytes, SHA-256 `419a802a3248f27d639c46e2b1d3aac784806f8a7419448b97fc4ebd7a9521d6`).
- Either pre-stage the tarball/unpacked directory at `/inputs/nmc_data` OR ensure `HF_TOKEN` has read access to private dataset `AlephFunk/nmc-10m-silico-data-v1`.
- If the data pack or HF auth is unavailable, stop immediately (exit code 2, zero training spend) and report the exact blocker. Never substitute synthetic data or a different tokenizer.

Scientific guardrails (mandatory):
- Preserve `SHA256SUMS.json` (zero edits to the 10 preregistered tournament files).
- NEVER open, inspect, or evaluate `nmc_confirm_sealed` (`[64001..64128]`). Evaluate ONLY on `nmc_dev_pilot` (`[62001..62096]`).
- Keep all 7 arms intact: `direct`, `a2`, `flat_matched`, `nested_ce`, `nested_generic_aux`, `nested_bpd_metacoda`, `nested_shuffled_credit` (exact equal aux budget `lambda_aux=0.10` across all 3 aux arms).
- Do NOT compute or rank by a single composite score; keep all 6 evaluation axes separate.
- Explicitly label this 10M-shard 2-seed run as an underpowered screening taste; mark inconclusive contrasts as inconclusive and do NOT claim confirmation.

Required final output (one terse response; full logs stay in `$SILICO_EXPERIMENT_ARTIFACTS_DIR`):
1. Run receipt: pinned Git commit SHA, GPU model/VRAM, total wall seconds, estimated GPU-hours, per-arm wall times, and verification that `step0_nested_parity_max_diff == 0.0` across all 4 nested arms.
2. One compact 7-arm table showing all 6 separate axes:
   - Developmental reasoning (`dev_gb` strict-triple acc, `BLiMP`, `EWoK`)
   - Counterfactual state tracking (`in_horizon` & `beyond_horizon` strict-triple acc)
   - Held-out answer likelihood (`dev_panel` 4-lane nats/B) & pretrain retention (`old_cleared_cooldown` nats/B)
   - Post-SFT gain (`post - pre` strict-triple delta) & retention delta
   - Depth-shift check (`k_out in {1,2,3,4}` & `k_in in {1,2,3}` beyond-horizon acc)
   - Observable `M1` meta-coda calibration (error AUROC, Brier, progress r) + read-only Floodgates summary
3. EvalMath preflight verdicts (`evalmath_preflight/`) for all 8 preregistered contrasts + recommended shortlist of 2-3 near-winners for the 100M TPU follow-up.
4. Exact paths and SHA-256 digests of `$SILICO_EXPERIMENT_ARTIFACTS_DIR/nmc_10m_silico_results.tar.gz`, `tournament_summary.json`, `TOURNAMENT_REPORT.md`, and `orchestrator_receipt.json`.
