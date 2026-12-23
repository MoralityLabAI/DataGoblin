Work directly on `MoralityLabAI/DataGoblin`, branch `research/nested-metacoda-100m-tournament`, inside `research/nested_metacoda_100m/`. Do NOT explore unrelated directories, do NOT edit or rewrite any tournament Python files, and do NOT run exploratory sweeps.

Goal: run **Stage 1 (10M prefix, resumable to 60M)** of the frozen 7-arm Nested Meta-Coda 100M architecture tournament (`NMC-100M-PREREG-01`) on the unified 66.3 MB packed corpus (`Aleph-10M-replacement-v2.zip` + `stage_100m` `groups 1..209`) using **7x parallel round-robin on 1x H100 80GB** across all 7 arms x 2 paired initialization seeds (14 cells). Save exact pre-SFT FP32 weights + AdamW moments + BPD credit state (`pretrain_checkpoints/`) under a continuous 60M cosine LR clock so shortlisted arms (or all 7 arms) can resume seamlessly from exact `pack 4284 -> 60M` with zero wasted compute. Execute straight through within the compute cap and return one compact final report.

Compute & RU cap:
- Allocate `1x H100 80GB` (preferred; auto-runs `workers=7` concurrently, all 7 arms of a seed in parallel using ~52-58 GB / 80 GB VRAM with `expandable_segments:True`, 2s launch stagger, and ~130 MB host RAM per worker). If an H100 80GB is unavailable, `run_silico.sh` automatically scales workers to VRAM while keeping effective batch invariant at `32,768` tok/step (`80 GB -> 7x`, `48 GB -> 4x`, `40 GB -> 3x`, `24 GB -> 2x`).
- Hard wall-clock cap for Stage 1 (`10m`): `1800s` (`0.50` H100-hours). Expected runtime on `1x H100 80GB` at `7x` parallel for all 14 cells: ~8-12 min (~0.14-0.20 H100-h).
- Do NOT substitute `tiny_smoke` or finish with a CPU-only run. All 7 arms must run at preset `100m_param` (`100,829,440` unique params, 14 physical blocks, 24 logical visits).

Straight-through launch (Stage 1: 10M with resumable pre-SFT checkpoints for 10M -> 60M continuation):
1. Direct container execution (fastest startup, zero Docker rebuild):
   ```bash
   git clone --depth 1 --branch research/nested-metacoda-100m-tournament \
     https://github.com/MoralityLabAI/DataGoblin.git /work/DataGoblin
   cd /work/DataGoblin
   bash research/nested_metacoda_100m/silico/run_silico.sh --mode gpu --stage 10m --hard-limit-s 1800
   ```
   *(Later Stage 2 continuation 10M -> 60M on all 7 arms or a shortlist: `bash research/nested_metacoda_100m/silico/run_silico.sh --mode gpu --stage continue60m --resume-pretrain-dir <stage1_artifacts>/pretrain_checkpoints --arms <all_or_shortlist> --hard-limit-s 5400`.)*
2. Or build/run `research/nested_metacoda_100m/silico/Dockerfile` from repo root (pinned base `nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924`, EvalMath pinned at `3f79deadc4aa94baecdbb49031e701ca63289d19`), mounting `$SILICO_EXPERIMENT_ARTIFACTS_DIR`.

Data staging (fail-closed, 66.32 MB pre-tokenized binary pack containing BOTH 10M prefix + 50M stage_100m continuation):
- `run_silico.sh` validates `research/nested_metacoda_100m/silico/INPUTS.lock.json` (`nmc_60m_silico_data_v1.tar.gz`, `66,318,593` bytes, SHA-256 `4d77ae32b84f12be3c174bb801a27cffbbb1128600f55c360753d80b2f7c8896`).
- Either pre-stage the tarball/unpacked directory at `/inputs/nmc_data` OR ensure `HF_TOKEN` has read access to private dataset `AlephFunk/nmc-60m-silico-data-v1`.
- If the data pack or HF auth is unavailable, stop immediately (exit code 2, zero training spend) and report the exact blocker. Never substitute synthetic data or a different tokenizer.

Scientific guardrails (mandatory):
- Preserve `SHA256SUMS.json` (zero edits to the 10 preregistered tournament files).
- NEVER open, inspect, or evaluate `nmc_confirm_sealed` (`[64001..64128]`). Evaluate ONLY on `nmc_dev_pilot` (`[62001..62096]`).
- Keep all 7 arms intact: `direct`, `a2`, `flat_matched`, `nested_ce`, `nested_generic_aux`, `nested_bpd_metacoda`, `nested_shuffled_credit` (exact equal aux budget `lambda_aux=0.10` across all 3 aux arms).
- Do NOT compute or rank by a single composite score; keep all 6 evaluation axes separate.
- Preserve `$SILICO_EXPERIMENT_ARTIFACTS_DIR/pretrain_checkpoints/seed*_pretrain_resume.pt` (all 14 pre-SFT checkpoints) for Stage 2 (`10M -> 60M`) continuation.
- Explicitly label Stage 1 (10M, 2 seeds) as an initial screening taste; mark inconclusive contrasts honestly and do NOT claim confirmation.

Required final output (one terse response; full logs stay in `$SILICO_EXPERIMENT_ARTIFACTS_DIR`):
1. Run receipt: pinned Git commit SHA, GPU model/VRAM, parallel worker count, total wall seconds, estimated H100-hours, per-arm wall times, and verification that `step0_nested_parity_max_diff == 0.0` across all 4 nested arms and all 14 `pretrain_checkpoints/seed*_pretrain_resume.pt` files exist (`packs_completed=4284`).
2. One compact 7-arm table showing all 6 separate axes:
   - Developmental reasoning (`dev_gb` strict-triple acc, `BLiMP`, `EWoK`)
   - Counterfactual state tracking (`in_horizon` & `beyond_horizon` strict-triple acc)
   - Held-out answer likelihood (`dev_panel` 4-lane nats/B) & pretrain retention (`old_cleared_cooldown` nats/B)
   - Post-SFT gain (`post - pre` strict-triple delta) & retention delta
   - Depth-shift check (`k_out in {1,2,3,4}` & `k_in in {1,2,3}` beyond-horizon acc)
   - Observable `M1` meta-coda calibration (error AUROC, Brier, progress r) + read-only Floodgates summary
3. EvalMath preflight verdicts (`evalmath_preflight/`) for all 8 preregistered contrasts + recommended shortlist for Stage 2 (`--stage continue60m`) and the 100M TPU run.
4. Exact paths and SHA-256 digests of `$SILICO_EXPERIMENT_ARTIFACTS_DIR/nmc_10m_silico_results.tar.gz`, `tournament_summary.json`, `TOURNAMENT_REPORT.md`, `orchestrator_receipt.json`, and the `pretrain_checkpoints/` directory.
