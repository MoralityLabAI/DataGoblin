Work directly on `MoralityLabAI/DataGoblin`, branch `research/nested-metacoda-100m-tournament`, inside `research/nested_metacoda_100m/`. Do NOT explore unrelated directories, do NOT edit or rewrite any tournament Python files, and do NOT run exploratory sweeps.

Goal: run the frozen 7-arm Nested Meta-Coda 100M architecture tournament (`NMC-100M-PREREG-01`) on the verified **60M-token** corpus (`Aleph-10M-replacement-v2.zip` + `stage_100m` `groups 1..209`, SHA-256 verified bit-exact against `stage_100m/REPLAY.json`) using **7x parallel round-robin on 1x H100 80GB** across all 7 arms x 2 paired initialization seeds (14 cells) to screen past the 10M-12M transient regime, verify exact throughput/wall-time and `M1` meta-coda calibration, and shortlist 2-3 near-winners for the full 100M TPU run. Execute straight through within the compute cap and return one compact final report.

Compute & RU cap:
- Allocate `1x H100 80GB` (preferred; auto-runs `workers=7` concurrently, all 7 arms of a seed in parallel using ~52-58 GB / 80 GB VRAM with `expandable_segments:True`, 2s launch stagger, and ~130 MB host RAM per worker via compact uint16 packed corpus). If an H100 80GB is unavailable, `run_silico.sh` automatically scales workers to VRAM while keeping effective batch invariant at `32,768` tok/step (`80 GB -> 7x`, `48 GB -> 4x`, `40 GB -> 3x`, `24 GB -> 2x`).
- Hard wall-clock cap: `5400s` (`1.50` H100-hours). Expected runtime on `1x H100 80GB` at `7x` parallel for all 14 cells x 60M tokens: ~45-65 min (~0.75-1.08 H100-h). Seed 1 (all 7 arms) completes in ~22-32 min and writes an intermediate aggregated `tournament_summary.json` + `TOURNAMENT_REPORT.md` immediately before Seed 2 finishes.
- Do NOT substitute `tiny_smoke` or finish with a CPU-only run. All 7 arms must run at preset `100m_param` (`100,829,440` unique params, 14 physical blocks, 24 logical visits).

Straight-through launch (choose direct execution OR Docker image):
1. Direct container execution (fastest startup, zero Docker rebuild):
   ```bash
   git clone --depth 1 --branch research/nested-metacoda-100m-tournament \
     https://github.com/MoralityLabAI/DataGoblin.git /work/DataGoblin
   cd /work/DataGoblin
   bash research/nested_metacoda_100m/silico/run_silico.sh --mode gpu --pretrain-tokens 60000000 --hard-limit-s 5400
   ```
   (Pass `--pretrain-tokens 0` to run all `63,565,824` packed positions / `58,516,682` supervised targets through exact `stage_group 209`.)
2. Or build/run `research/nested_metacoda_100m/silico/Dockerfile` from repo root (pinned base `nvidia/cuda:12.6.3-runtime-ubuntu24.04@sha256:92906d87596d638d35015c6353053121bd299d25943b875763321653884ba924`, EvalMath pinned at `3f79deadc4aa94baecdbb49031e701ca63289d19`), mounting `$SILICO_EXPERIMENT_ARTIFACTS_DIR`.

Data staging (fail-closed, 66.32 MB pre-tokenized binary pack, zero model weight downloads):
- `run_silico.sh` validates `research/nested_metacoda_100m/silico/INPUTS.lock.json` (`nmc_60m_silico_data_v1.tar.gz`, `66,318,593` bytes, SHA-256 `4d77ae32b84f12be3c174bb801a27cffbbb1128600f55c360753d80b2f7c8896`).
- Either pre-stage the tarball/unpacked directory at `/inputs/nmc_data` OR ensure `HF_TOKEN` has read access to private dataset `AlephFunk/nmc-60m-silico-data-v1`.
- If the data pack or HF auth is unavailable, stop immediately (exit code 2, zero training spend) and report the exact blocker. Never substitute synthetic data or a different tokenizer.

Scientific guardrails (mandatory):
- Preserve `SHA256SUMS.json` (zero edits to the 10 preregistered tournament files).
- NEVER open, inspect, or evaluate `nmc_confirm_sealed` (`[64001..64128]`). Evaluate ONLY on `nmc_dev_pilot` (`[62001..62096]`).
- Keep all 7 arms intact: `direct`, `a2`, `flat_matched`, `nested_ce`, `nested_generic_aux`, `nested_bpd_metacoda`, `nested_shuffled_credit` (exact equal aux budget `lambda_aux=0.10` across all 3 aux arms).
- Do NOT compute or rank by a single composite score; keep all 6 evaluation axes separate.
- Label this 60M-token 2-seed run honestly as a pre-confirmation screen; mark inconclusive contrasts as inconclusive and do NOT claim sealed confirmation.

Required final output (one terse response; full logs stay in `$SILICO_EXPERIMENT_ARTIFACTS_DIR`):
1. Run receipt: pinned Git commit SHA, GPU model/VRAM, parallel worker count, total wall seconds, estimated H100-hours, per-arm wall times, and verification that `step0_nested_parity_max_diff == 0.0` across all 4 nested arms.
2. One compact 7-arm table showing all 6 separate axes:
   - Developmental reasoning (`dev_gb` strict-triple acc, `BLiMP`, `EWoK`)
   - Counterfactual state tracking (`in_horizon` & `beyond_horizon` strict-triple acc)
   - Held-out answer likelihood (`dev_panel` 4-lane nats/B) & pretrain retention (`old_cleared_cooldown` nats/B)
   - Post-SFT gain (`post - pre` strict-triple delta) & retention delta
   - Depth-shift check (`k_out in {1,2,3,4}` & `k_in in {1,2,3}` beyond-horizon acc)
   - Observable `M1` meta-coda calibration (error AUROC, Brier, progress r) + read-only Floodgates summary
3. EvalMath preflight verdicts (`evalmath_preflight/`) for all 8 preregistered contrasts + recommended shortlist of 2-3 near-winners for the 100M TPU follow-up.
4. Exact paths and SHA-256 digests of `$SILICO_EXPERIMENT_ARTIFACTS_DIR/nmc_60m_silico_results.tar.gz`, `tournament_summary.json`, `TOURNAMENT_REPORT.md`, and `orchestrator_receipt.json`.
