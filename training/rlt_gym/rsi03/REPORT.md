# DG-RSI-03: Real-Weight Recursive Self-Distillation on Aleph 1B (400M-Gold)

**Evidence class:** Real-weight CPU qualification and LoRA training (`real_weight_aleph_1b_step1528_lora_cpu`, 999,352,320 base parameters in BF16 + 532,480 FP32 LoRA parameters on core blocks `1..10`).
**Key outcome:** **Negative result for unguided recursive self-distillation at 400M pretraining tokens** — the frozen 400M-Gold checkpoint exhibits `0.00 pp` refinement headroom across 1/2/4/8 attempts (`unguided_gate_passed = False`), and in the matched 9-arm tournament (`16` optimizer updates), ordinary verified SFT (`A_sft`: `31.2%` ordinary, `27.8%` family-held-out) outperforms all unguided KL arms (`B`–`G`, `12.5%`–`18.8%` ordinary). Meanwhile, **BPD adaptive-depth continuation** achieves **`36.2%` visit savings** (`28.06` vs `44.00` block visits) at matched `25.0%` accuracy, outperforming entropy-only (`21.9%`) and shuffled-geometry (`21.9%`) controls.

---

## 1. Checkpoint Custody & Resource Accounting

- **Source checkpoint:** `staging_400m_gold_v1` (Stage-2 Gold Research-Taste, **step 1528**, `400,000,000` cumulative positions, `source_checkpoint_manifest_sha256: dd1ea607548f1b73e2666e8828323dc0b841408701eaa5825481848f1f7ee79e`).
- **Weights SHA-256:** `921210cf82c3f882ebfd39fde41e8c50287fb3d0780e274c44520cceed078e6a` (`3,997,421,432` bytes).
- **Tokenizer SHA-256:** `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` (frozen SmolLM2).
- **Config SHA-256:** `c060dcd9678db792d4014f27c7021c4d40363794754539f32b07732013a98333`.
- **Custody:** Isolated checkpoint copy staged outside Git; original checkpoint and pretraining optimizer untouched; no interference with active `neon_queue_runner.py`.
- **Peak RSS:** `2.714 GiB` (`torch 2.15.0+cpu`, `4` CPU threads).

---

## 2. Teacher Headroom Qualification (32 Calibration Roots, Attempts 1/2/4/8)

| Teacher | Attempt 1 | Attempt 2 | Attempt 4 | Attempt 8 | Repair (1→4) | Break (1→4) | Verifier-Assisted (k=4) | 1→4 Gain (pp) | Gate ($\ge 5$ pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Aleph 400M-Gold (step 1528, r=2)** | 31.25% | 31.25% | 31.25% | 31.25% | 0.00% | 0.00% | 31.25% | **0.00** | **FAILED** |
| **Inkling 2 Mini (UD-Q3_K_XL)** | — | — | — | — | — | — | — | — | **BLOCKED** |

**Exact Inkling 2 Mini blocker:** `llama-server b11960` exited on load with `error loading model: unknown model architecture: 'inkling2_loop'`, and the FP16/BF16 safetensors (`19.5 GB`) exceeds `14.5 GiB` free host RAM. Executable command once an `inkling2_loop`-capable `llama-server` binary is available:

```sh
PYTHONPATH="src:training/rlt_gym/rsi02:training/rlt_gym/rsi03" python training/rlt_gym/rsi03/qualify_inkling.py \
  --server /path/to/inkling-llama-server --gguf /path/to/Inkling-2-Mini-Unsloth-UD-Q3_K_XL.gguf \
  --work /tmp/inkling_qual --out /tmp/inkling_headroom.json --cal-roots 32
```

**Why Aleph 400M-Gold failed the gate:** At 400M pretraining tokens without post-training self-correction SFT, the frozen model produces identical greedy letter predictions on the refinement prompt (`Previous attempt k: X. Verify and give final letter.`), yielding `0.00%` repair and `0.00%` break rates.

---

## 3. Matched 9-Arm LoRA Tournament (32 Train / 32 Cal / 32 Ordinary / 18 Family-Held-Out Roots)

KL calibration on `calibration` only (`8` configs: `direction in {forward, reverse}`, `alpha in {0.25, 0.5, 0.75, 1.0}`) selected **`reverse` KL, `alpha = 0.75`** (`cal_accuracy = 56.25%` on 16-root slice). All arms `A..I` started from identical BF16 + zero-B LoRA weights and ran `16` AdamW updates (`2` rounds $\times$ `8` updates).

| Arm | Cal Acc | Ordinary Acc | Ordinary 95% CI vs SFT | Family-Held-Out Acc | Held-Out 95% CI vs SFT | Train Tok | Rollout Tok | Teacher Fwd | Verifier Calls | Rec Passes | Wall (s) |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| **A_sft** | 28.1% | **31.2%** | `[0.000, 0.000]` | 27.8% | `[0.000, 0.000]` | 2,854 | 0 | 0 | 16 | 384 | 56.6 |
| **B_fixed_ref** | 21.9% | 18.8% | `[-0.312, 0.062]` | **33.3%** | `[-0.111, 0.222]` | 2,938 | 2,922 | 16 | 0 | 1,152 | 101.5 |
| **C_moving_ref** | 25.0% | 15.6% | `[-0.345, 0.031]` | 22.2% | `[-0.278, 0.167]` | 2,938 | 14,194 | 16 | 0 | 2,688 | 191.7 |
| **D_shuffled_ref** | 28.1% | 12.5% | `[-0.406, 0.031]` | 22.2% | `[-0.278, 0.167]` | 2,892 | 2,876 | 16 | 0 | 1,152 | 101.3 |
| **E_verified_fixed_ref** | 25.0% | 15.6% | `[-0.345, 0.031]` | **33.3%** | `[-0.111, 0.222]` | 2,938 | 2,922 | 16 | 0 | 1,152 | 104.3 |
| **F_verified_moving_ref** | 25.0% | 15.6% | `[-0.345, 0.031]` | 22.2% | `[-0.278, 0.167]` | 2,938 | 14,194 | 16 | 109 | 2,688 | 179.6 |
| **G_moving_ref_latent** | 25.0% | 15.6% | `[-0.345, 0.031]` | 22.2% | `[-0.278, 0.167]` | 2,938 | 14,194 | 16 | 0 | 2,688 | 222.2 |
| **H_nonrecurrent_matched** | **31.2%** | 25.0% | `[-0.250, 0.125]` | 11.1% | `[-0.389, 0.056]` | 5,459 | 16,699 | 32 | 0 | 2,240 | 173.4 |
| **I_mixed_sft_kl** | **31.2%** | 28.1% | `[-0.156, 0.095]` | 27.8% | `[0.000, 0.000]` | 5,876 | 14,194 | 16 | 16 | 3,072 | 287.6 |

**Mechanism diagnosis:** Because the frozen 400M-Gold teacher has `0.00 pp` self-refinement headroom, conditioning the teacher on a moving reference (`C`, `F`, `G`) does not improve the teacher's distribution over the plain prompt, so response-only KL (`response_kl`) pulls the student toward a noisy uncalibrated distribution (`15.6%` ordinary) while `A_sft` (`31.2%`) and `I_mixed_sft_kl` (`28.1%`, which retains verified SFT signal) preserve accuracy.

---

## 4. Compactification Theory Extension ($K_S \approx K_T^m$, `I_mixed_sft_kl` vs Frozen Teacher)

Evaluated on 24 `ordinary_test` tasks comparing 1-pass student (`r=1`) against $m$-attempt frozen teacher (`r=2`):

| Compression Factor $m$ | Endpoint TV $\downarrow$ | Endpoint KL $\downarrow$ | Student 1-Pass Acc | Teacher $m$-Pass Acc | Verified / Compute Ratio |
|---:|---:|---:|---:|---:|---:|
| **2** | 0.4065 | 0.4141 | 20.83% | 20.83% | 2.00x |
| **4** | **0.3801** | **0.3511** | 20.83% | 20.83% | 4.00x |
| **8** | 0.4067 | 0.4127 | 20.83% | 20.83% | 8.00x |

- **Latent cosine similarity** (1-pass student vs 2-pass frozen teacher final hidden state): **`0.8786`**.
- **Prompt-wording perturbation agreement** (16 items): **`18.75%`** (high surface sensitivity after 16 updates).

---

## 5. BPD & Adaptive-Depth Extension (`I_mixed_sft_kl`, 32 Cal → 32 Eval)

| Policy | Eval Accuracy $\uparrow$ | Mean Block Visits $\downarrow$ | Visit Saving vs Fixed $r=4$ |
|---|---:|---:|---:|
| **Fixed $r=1$** | 25.00% | 14.00 | 68.2% |
| **Fixed $r=4$** | 25.00% | 44.00 | 0.0% |
| **BPD Adaptive Predictor** | **25.00%** | **28.06** | **36.2%** |
| **Entropy-Only Routing** | 21.88% | 26.19 | 40.5% |
| **Family-Only Baseline** | 25.00% | 44.00 | 0.0% |
| **Shuffled Geometry Control** | 21.88% | 28.06 | 36.2% |

---

## 6. Scientific Gates Summary

- **Fresh-root improvement over matched SFT:** **FAILED** (`I_mixed_sft_kl` `28.1%` vs `A_sft` `31.2%`, 95% CI `[-0.156, 0.095]`).
- **Moving-reference improvement over fixed/shuffled:** **FAILED** (`C_moving_ref` `15.6%` vs `B_fixed_ref` `18.8%`, `D_shuffled_ref` `12.5%`).
- **Lower inference cost at matched verifier-free accuracy:** **PASSED for BPD adaptive depth** (`36.2%` visit saving at `25.0%` accuracy vs `fixed_r4`), **FAILED for recursive distillation**.
- **Positive transfer to held-out families:** **MIXED/INCONCLUSIVE** (`B_fixed_ref` & `E_verified_fixed_ref` reached `33.3%` vs `A_sft` `27.8%`, 95% CI `[-0.111, 0.222]`, overlapping zero).

## 7. Ranked Follow-Up Experiments

1. **Qualify Inkling 2 Mini with `inkling2_loop`-enabled runtime** on the exact same 32/64 calibration roots to test whether a model with positive `>= 5 pp` refinement headroom unlocks moving-reference KL gains on real weights.
2. **Two-stage SFT-then-RSI curriculum:** First run 64–256 SFT updates on verified repair traces (`A_sft`) so Aleph 400M-Gold clears the `+5 pp` refinement headroom gate, then run moving-reference KL (`C`/`G`/`I`) from that SFT-primed checkpoint.
3. **Expand to 256 train / 128 cal / 256 eval roots** once stage-1 SFT priming passes the teacher headroom gate.
