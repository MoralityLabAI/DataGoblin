# Silico Overnight Runbook & Prompt — Aleph-A-1B Full-Tied BF16 Hybrid Muon (3 Stages, `~350.7M` Sup Tokens)

**Date:** 2026-12-23  
**Model:** `Aleph-A-1B` native tied `14→24` (`ALEPH_SCHEDULE_R2`, `999,352,320` trainable params, `rope_theta=1,000,000.0`). **No LoRA, no unrolling, no quantization, no CPU offload.**

---

## Copy-Paste Prompt for Silico

```text
Execute the 3-stage overnight Hybrid Muon post-training continuation for Aleph-A-1B (native tied 14->24, 999,352,320 trainable params, BF16 compute; fp32_master automatically selected if GPU VRAM >= 36 GiB, else bf16_kahan).

STRICT RULES (FIXED):
1. Do NOT substitute a non-recurrent model, do NOT apply LoRA/quantization/offload, and do NOT open any sealed confirmation split (LMCB confirm 96, MRMB confirm 192, superseded_scope_eval 64, DB confirm 128, confirm_v2, Phase-4 confirm_96, confirmation_logic_eval).
2. Read HF_TOKEN from the environment only; NEVER print, log, or commit it.
3. Verify every downloaded weight, optimizer, and shard SHA-256 against manifest.json before stepping.
4. Bank every checkpoint (`weights.safetensors`, `optimizer.pt`, `cursor_state.json`) directly to private HF repo `AlephFunk/aleph-10b-stage-100m-checkpoints` under `exports/phase10_silico_overnight_20261223/`. Delete local shard caches after each shard finishes to keep disk clean.
5. Start fresh Hybrid Muon optimizer states at Stage 2 and Stage 3 boundaries (carry exact optimizer state ONLY into Stage 1, which resumes Phase-9 cursor s27:3904).
6. Log per-layer-type `upd_rms_ratio` (`||upd||_F / sqrt(numel)`), `nll`, `gnorm`, `lr`, `pos/s`, and `sup/s` every 25 steps. Stop immediately and report exact error if NLL becomes non-finite or a SHA check fails.

STARTING CHECKPOINT (Phase-9 terminal bank, verified):
- HF repo: `AlephFunk/aleph-10b-stage-100m-checkpoints`
- rev: `37360039231de21d485ea7e94bdad8aa81ef2485`
- weights: `exports/phase9_500m_hybrid_muon_20261222/muon500m_s03/final_step05752/muon500m_s03_final_step05752_weights.safetensors`
  SHA-256: `6cc44e75ff3e95f23e02c9984e7413be94d3e9815cb76e571859f44db54b448c`
- optimizer: `exports/phase9_500m_hybrid_muon_20261222/muon500m_s03/final_step05752/muon500m_s03_final_step05752_optimizer.pt`
  SHA-256: `a15191e0af873d508b51ced1d081ae7ddeb9e88c6bc8bb2837a8984363106efd`

DATASETS (all private, verified, zero sealed leaks):
- Stage 1 (`2K`, resume `s27:3904 -> s47`, step `5752 -> ~11352`):
  `AlephFunk/aleph-posttrain-500m-v1` — 367.0M pos / 231.2M unique sup tok remaining
  LR: `2e-6 -> 1e-5 -> 2e-6` (warmup 50), `pps=32`, bank every 500 steps
- Stage 2 (`8K`, fresh `hybrid_muon` optimizer):
  `AlephFunk/dg-specialization-pack-8k-v3` — 137.7M pos (`16,807 x 8,192`) / 76.5M unique sup tok
  Contains: native_verifiers_v2 (16.6M), external_curation_r3 (18.4M), prime_envs_r4 (15.9M), CompactBench promoted (31), replay_and_goose_anchor (25.6M = 33.4%); 800 sealed eval IDs checked, 0 leaks
  LR: `2e-6 -> 1.5e-5 -> 2e-6` (warmup 60), `pps=16`, bank every 250 steps
- Stage 3 (`8K`, fresh `hybrid_muon` optimizer):
  `AlephFunk/aleph-r5-agonize-delta-8k-v1` — 62.7M pos (`7,649 x 8,192`) / 43.0M unique sup tok (`0.842%` pad)
  Contains: r5_300m (6 bespoke eval lanes, 24.7M sup), agonize_int4 (14.4M sup across 3 suites), agonize_inky (3.5M sup), unique_verified_v2 (all 4 lanes: agonist, distill_bench, lmcb, mrmb_superseded_scope, 0.36M sup); 288 sealed_confirm_v2 IDs checked, 0 leaks
  LR: `1.5e-6 -> 1.0e-5 -> 1.5e-6` (warmup 40), `pps=16`, bank every 200 steps

TOTAL ACROSS ALL 3 STAGES: 567.4M positions / 350.7M unique verified supervised tokens.

EXECUTION:
1. Ensure dependencies: `torch`, `numpy`, `safetensors`, `huggingface_hub`.
2. Export `HF_TOKEN` from secret store, set `MBS_2K` / `MBS_8K` to fit GPU VRAM (defaults: `MBS_2K=8`, `MBS_8K=2`; use `4` / `1` on < 36 GiB GPUs).
3. Run:
   `bash run_silico_overnight.sh`
4. At completion, return:
   - Exact HF revision & tree URI for each stage's final checkpoint + `weights_sha256` & `optimizer_sha256`
   - `steps`, `pos_seen`, `sup_seen`, `wall_s`, `pos/s`, `sup/s`, `nll` start/end, and `upd_rms_ratio` summary per stage
   - Any error/preemption details with exact `cursor_state.json` for zero-loss resume.
```

---

## Verified Dataset Breakdown

| Stage | HF Dataset (Private) | Seq | Positions | Unique Sup Tokens | Pad % | Sealed Leaks |
|---|---|---:|---:|---:|---:|---:|
| **1** | `AlephFunk/aleph-posttrain-500m-v1` (`s27:3904..s47`) | `2,048` | `367.0M` | `231.2M` | `~0.4–1.1%` | `0` |
| **2** | `AlephFunk/dg-specialization-pack-8k-v3` (`r1..r4` + CB + replay) | `8,192` | `137.7M` | `76.5M` | BFD | `0` (`800` checked) |
| **3** | `AlephFunk/aleph-r5-agonize-delta-8k-v1` (`r5` + `agonize` Inky/Int-4 + `uv2`) | `8,192` | `62.7M` | `43.0M` | `0.842%` | `0` (`288` checked) |
| **Total** | — | — | **`567.4M`** | **`350.7M`** | — | **`0`** |

## Note on Separate RLVR Ablation
After Silico finishes (and once dev evals pick the winning SFT checkpoint), keep **SFT on Hybrid Muon** and run **`AdamW` vs. per-head `Pion` (`kp=1` and `kp=2`)** as a separate controlled RLVR comparison from the same frozen parent (measuring actual `upd_rms_ratio`, effective rank, and retention alongside reward, entropy, and KL).
