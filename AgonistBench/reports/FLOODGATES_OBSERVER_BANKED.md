# Banked Research Receipt: Read-Only Floodgates BPD Observer on Nanbeige 4.3-3B

> **Status:** `BANKED_FOR_OBSERVER_ONLY_NOT_STEERING` | **Writes:** `OFF` (`writes_enabled=false`) | **Decision Path:** `EXCLUDED` (`in_decision_path=false`)

## Scope & Guardrails

- This receipt banks the read-only Floodgates cross-visit BPD observer signal on Nanbeige 4.3-3B (`22` physical layers × `2` loops = `44` visits on `mlp.down_proj`, forward hooks returning `None`).
- **Authorized use:** Testing a read-only error-prediction observer on **unseen portfolio failures** (as a calibrated scalar risk feature or post-hoc failure monitor).
- **Explicitly NOT authorized:** Activation steering / writes-on edits, or injecting raw observer text fields into 1B controller prompts (which previously broke JSON schema adherence on `4/6` dev portfolios).
- **Activation sketches** (`nanbeige_bpd_activation_receipts.json`) remain strictly research receipts (`training_target_allowed = false`).

## Verified Results (`48` Fresh Unsaturated Scope Reversals, 5-Fold Stratified OOF)

| Model State | Parity (`max_abs_diff`) | Scope Acc | `logit_margin_only` AUROC | `bpd_trace_only` AUROC | `margin + bpd` AUROC | Delta Beyond Margin | 95% Paired Bootstrap CI | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Base Nanbeige 4.3-3B BF16** | `0.000e+00` (`44/44` visits) | `50.0%` (`24/48`) | `0.5842` | `0.8333` | `0.8438` | **`+0.2596`** | `[+0.0608, +0.4584]` | **PASSED** |
| **Post-DataOrc LoRA v2** | `0.000e+00` (`44/44` visits) | `50.0%` (`24/48`) | `0.5790` | **`0.9792`** | `0.9549` | **`+0.3759`** | `[+0.2060, +0.5487]` | **PASSED** |

Machine-readable receipt: [`floodgates_observer_banked_receipt.json`](floodgates_observer_banked_receipt.json).
