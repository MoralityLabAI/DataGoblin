# QWEN-GIMME-02 Runbook — 2×2 Recurrence × BPD-Informed SFT & Staged Deepening

## Objective
Test the causal interaction between **nested depth recurrence (`Q2`) vs matched flat recurrence (`Q1`)** (`44` visits each, identical `24` physical blocks of `Qwen/Qwen3.5-0.8B@2fc06364`) and **AdamW-non-invariant BPD-informed SFT** on the **same held 24-hour Colab Pro+ `NVIDIA A100-SXM4-80GB` allocation** immediately after Round 1 (`QWEN-GIMME-01`) completes and banks its 10M parent checkpoints.

## Experimental Design
1. **Stage 0 (`10M` Parent Baseline Eval):**
   - Evaluates banked Round-1 `Q0`, `Q1`, `Q2` checkpoints on `eval_r2_fresh_suite.jsonl` (`576` exact-verifiable fresh items across benign reasoning, 10-step two-register state tracking, 2-hop KV attention recall with overrides, provenance evidence audit, and declarative-IR counterfactual verification) + Round-1 open panels (`dev_eval`, `heldout_lineage`, `retention_external` [GSM8K / ARC-Challenge / BLiMP], `heldout_lm_nats`).
2. **Stage 1 (`10M → 30M`, `+20M` Pure Fresh Gimme Curriculum — Zero Domain Shift):**
   - **2×2 Factorial + Matched Shuffled-Visit Control** from banked `Q1_10M` / `Q2_10M` parents with equalized fresh training budget (`20,000,768` fresh deduplicated positions; zero overlap with Round-1 `10M` pack or any eval split):
     - `Q1_ord` (Flat + Ordinary SFT)
     - `Q2_ord` (Nested + Ordinary SFT)
     - `Q1_bpd` (Flat + AdamW-Non-Invariant BPD-Informed SFT)
     - `Q2_bpd` (Nested + AdamW-Non-Invariant BPD-Informed SFT)
     - `Q1_shuf` & `Q2_shuf` (Matched Shuffled-Visit Control: exact matched LR multiplier `mean/std/L1/L2/entropy`, `|r| < 0.15`, identical `λ_bpd = 0.02` trajectory regularizer over mismatched visit pairs)
   - **AdamW-Non-Invariant BPD Intervention (zero extra inference parameters):**
     - **Stage A Fit-Only BPD Conflict Atlas** (strictly on train-only calibration slice `sft_r2_stage1_20m_gimme_pure.npz[:32]`): maps per-physical-block cross-visit gradient + delta cosine conflict into per-block AdamW LR multipliers (`mean=1.000`, clipped `[0.65, 1.35]`), bypassing AdamW's `1/sqrt(v_t)` invariance.
     - **Differentiable Visit-Resolved BPD Trajectory Regularizer (`λ_bpd = 0.02`):** penalizes negative cross-visit residual cosine & step expansion at repeated physical blocks (`A4`, `B4`, `M4`) and `M4` meta-coda cycle divergence.
   - **Primary Causal Statistics (10,000-resample paired root-level bootstrap 95% CIs):**
     - `Δ_interact = (Q2_bpd − Q2_ord) − (Q1_bpd − Q1_ord)`
     - `Δ_interact_spec = (Q2_bpd − Q2_shuf) − (Q1_bpd − Q1_shuf)`
3. **Stage 2 (`30M → 100M`, `+70M` Fresh Data: `85%` Gimme + `15%` Independently Verified Specialist Lane) & Stage 3 (`100M → 200M`, `+100M` if time permits):**
   - Specialist lane replaces strictly `15%` (`<= 15–20%`) identically in all arms using ONLY independently verified train/procedural demonstrations (zero failed rollouts!):
     - Compactification Bench v2 `PROMOTE_BOTH` trajectories (`43` deduplicated train/procedural trajectories, invalid actions stripped).
     - Agonize (`train_agonize_100m`, Inky + INTELLECT-4) independently re-executed via pure-Python `eval_agonize_ir` + AgonistBench UCE-01 cleared train export, strictly decontaminated against `catalysts_dev.jsonl` and `catalysts_confirm.jsonl`.
   - **Dynamic 24-Hour Budget Guard (`3.0 h` Strict Eval Reserve):** Measures actual sustained A100 `pos/s` after Stage 1 and adjusts Stage 2 / Stage 3 arm count and position targets so training NEVER encroaches on the final `3.0` hours reserved for evaluation, checkpoint export, and SHA-256 verification.
4. **Separate Read-Only BPD Feature Audit:**
   - Strictly read-only (`writes_enabled=False`, `in_decision_path=False`, `steers_model=False`, `causal_interpretation_forbidden=True`).
   - Measures deterministic repeat reproducibility, split-half profile correlation, and 5-fold CV out-of-fold AUROC/Brier on independent benign tasks vs a length+norm baseline — explicitly separated from causal training-intervention claims.

## One-Command Launch on the Held Colab A100
Once Round 1 completes and banks `checkpoints/{Q0,Q1,Q2}_step*` under `/content/drive/MyDrive/qwen_gimme_01_tpu_artifacts`:

```bash
cd /content/DataGoblin
git pull origin research/qwen-gimme-01-prep
bash Gimme/qwen_gimme_02/run_colab_r2.sh
```

## Non-Negotiable Guardrails
- Keep `confirm_sealed [64001..64128]` strictly sealed (never materialized or evaluated).
- Never declare `Q1` or `Q2` superior on marginal NLL alone.
- Bank every completed stage checkpoint (`30M`, `100M`, `200M`) and all JSON/MD receipts to Google Drive with SHA-256 verification.
- No extra allocation or paid fallback.
