# NMC-100M-PREREG-01 — Complete 7-Arm Pre-SFT & Matched-SFT 6-Axis Audit (`100m_param` × `60M` Tokens, Seed `20261224`)

- **Pretrain Source:** `AlephFunk/nmc-100m-60m-seed20261224` (`sha=628a793ee099e06bfaa75501310be08e37e32fd0`), trained on Silico `1× H100 80GB` (`29,296` packs = `60M` tokens, `1,831/1,832` cosine steps, bit-identical `shared_init_sha256=7732d985ea9d`, `corpus_sha256=976cda720083`).
- **Exact Scale & Parity:** Preset `100m_param` = **`100,288,640` unique parameters** (14 physical blocks, 24 logical visits; note earlier doc strings misstated `100,829,440`). All 7 arms share exact parameter parity and step-0 initialization.
- **Matched SFT & 6-Axis Eval:** Executed locally via unmodified frozen `run_tournament.py` / `eval_benchmarks.py` / `supervision_bpd.py` on `nmc_dev_pilot [62001..62096]` (`96` independent roots; **`nmc_confirm_sealed [64001..64128]` strictly SEALED & UNTOUCHED**). Exact matched SFT (`sft_sha256=1df6d0f49614cdf2`, `96` roots × `2` epochs = `576` batches / `203,288` tokens, `lr=1.5e-4`, `wd=0.01`, `lambda_aux=0.10`, FP32 master + BF16 AMP from compacted BF16 pretrain checkpoints). *Wall times are excluded from speed claims.*

---

## Executive Verdict (Banked Positives, Banked Negatives, & Instrument Findings)

1. **Pre-SFT (`60M` tokens) — Strongest Positive Contrast:**
   - **Nested recurrence with useful auxiliary supervision (`nested_generic_aux` & `nested_bpd_metacoda`) clearly beat `nested_ce` (`0.9603` vs `0.9931 nats/B`, `−32.8 mnats/B`), `flat_matched` (`0.9820`, `−21.7 mnats/B`), equal-budget wrong-visit `nested_shuffled_credit` (`0.9745`, `−14.2 mnats/B`), and `direct`/`a2` (`1.0093`/`1.0105`, `−49 mnats/B`).**
   - `nested_generic_aux` and `nested_bpd_metacoda` are **effectively tied on LM loss** (`0.9603` vs `0.9603` `dev_panel`; `1.1913` vs `1.1915` `retention`).
   - **BPD Meta-Coda's Pre-SFT differentiators:** **`+16.7 pp` higher `BLiMP`** (`68.8%` vs `52.1%` on `generic_aux`, GPU BF16; `69.8%` on CPU BF16) and dramatically better zero-overhead `M₁` calibration (**`Brier 0.148` vs `0.424`**, **`ECE 0.014` vs `0.429`**, **`AUROC 0.778` vs `0.477`**, `entropy r = +0.871`, `progress r = +0.727`).
   - *Confound discipline:* Do **not** attribute the `−25 mnats/B` gap of `flat_matched` over `direct`/`a2` solely to `C7`; larger coda allocation is confounded with changed core allocation (`A2,B3,M1` vs `A5,B5`).
2. **Matched Fixed SFT & Fresh Behavioral Evaluation (`96` roots) — Critical Reality Check (`8/8` EvalMath `BLOCKED`):**
   - **All 8 preregistered EvalMath contrasts returned `NO_POSITIVE_PILOT_SIGNAL` / `BLOCKED`:**
     - `dev_gb` (2-action counterfactual) saturated at **ceiling `1.000` (100% strict triple & greedy)** across ALL 7 arms.
     - `state_tracking` (`fsm_s3`, `kg_traversal`, `poly_iter`, `belief_swap`) stayed **at floor (`0.0%–1.3%` strict triple; `17.1%–18.7%` forced choice ≈ random across 6–7 classes; `ans_nll = 1.055`)** across ALL 7 arms — 2 epochs on 96 short roots (`203k` tokens) was insufficient to induce multi-step state composition in any `100M`-param arm.
   - **Severe Full-Parameter SFT Forgetting (0% Replay Anchor):**
     - Without pretraining replay, full-parameter SFT (`lr=1.5e-4`) degraded `dev_panel` by **`+0.24 to +0.64 nats/B`** and `retention` by **`+0.15 to +0.34 nats/B`**.
     - Forgetting was **heaviest on the three aux-supervised nested arms** (`+0.623` to `+0.645 nats/B` on `dev_panel`; `nested_bpd_metacoda` `BLiMP` dropped `68.8% → 49.0%`; `nested_generic_aux` `52.1% → 35.4%`), erasing their Pre-SFT LM lead. By contrast, **`a2` had the least forgetting (`+0.243` `dev_panel`, `+0.146` `ret`, `FG cos 0.914→0.912`)** (though `EWoK` dropped to `0.0%`), followed by **`flat_matched` (`+0.417` `dev_panel`, `+0.248` `ret`, `FG cos 0.932→0.938`)**.
3. **Two Post-SFT Differentiators That *Did* Survive SFT in Favor of `nested_bpd_metacoda`:**
   - **Depth-Shift Extrapolation Stability (`k_out = 2 → 4` retention degradation):** **`nested_bpd_metacoda` was #1 (`+0.0637 nats/B`, `k3−k2 = +0.0353`)**, beating `nested_ce` (`+0.0711`), `nested_generic_aux` (`+0.1110`), `a2` (`+0.1338`), `flat_matched` (`+0.1567`, `2.46×` worse), `direct` (`+0.1835`), and **`nested_shuffled_credit` (`+0.2089`, `3.28×` worse — wrong-visit credit actively destabilized loop extrapolation!)**.
   - **Surviving `M₁` Calibration:** Post-SFT, **`nested_bpd_metacoda` remained the only calibrated `M₁` arm** (`AUROC 0.683`, `Brier 0.194`, `ECE 0.222` vs `generic_aux` `AUROC 0.475`, `Brier 0.498`, `ECE 0.563`, and `shuffled` `AUROC 0.437`).

---

## Complete 7-Arm Pre → Post SFT Table (`100.3M` params × `60M` tokens, seed `20261224`)

| Arm | `dev_panel` Pre→Post (`Δ`) | `ret` Pre→Post (`Δ`) | `BLiMP` Pre→Post | `EWoK` Pre→Post | `dev_gb` Post | `state` FC / Strict / NLL | `k4−k2` Ret Drift ↓ | `M₁` Post AUROC / Brier | `FG cos` Pre→Post |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `direct` | `1.0093 → 1.5063` (`+0.497`) | `1.2349 → 1.4990` (`+0.264`) | `59.4% → 55.2%` | `41.7% → 53.1%` | `1.000` | `18.2%` / `1.0%` / `1.055` | `+0.1835` | n/a | `0.713 → 0.688` |
| `a2` | `1.0105 → `**`1.2540`** (`+0.243`) | `1.2339 → `**`1.3794`** (`+0.146`) | `49.0% → 51.0%` | `21.9% → 0.0%` | `1.000` | `17.1%` / `0.8%` / `1.056` | `+0.1338` | n/a | `0.914 → 0.912` |
| `flat_matched` | `0.9820 → 1.3992` (`+0.417`) | `1.2080 → 1.4559` (`+0.248`) | `59.4% → 40.6%` | `53.1% → 53.1%` | `1.000` | `18.0%` / `0.7%` / `1.055` | `+0.1567` | `0.498` / `0.436` | `0.932 → `**`0.938`** |
| `nested_ce` | `0.9931 → 1.5073` (`+0.514`) | `1.2151 → 1.5167` (`+0.302`) | `52.1% → 52.1%` | `53.1% → 53.1%` | `1.000` | `18.0%` / `0.1%` / `1.055` | `+0.0711` | `0.501` / `0.404` | `0.868 → 0.872` |
| `nested_generic_aux` | **`0.9603`**` → 1.6048` (`+0.645`) | **`1.1913`**` → 1.4927` (`+0.301`) | `52.1% → 35.4%` | `53.1% → 53.1%` | `1.000` | `17.4%` / `0.0%` / `1.056` | `+0.1110` | `0.475` / `0.498` | `0.834 → 0.822` |
| **`nested_bpd_metacoda`** | **`0.9603`**` → 1.5831` (`+0.623`) | **`1.1915`**` → 1.5271` (`+0.336`) | **`68.8%`**` → 49.0%` | `53.1% → 53.1%` | `1.000` | `18.1%` / `0.0%` / `1.055` | **`+0.0637`** | **`0.683` / `0.194`** | `0.857 → 0.842` |
| `nested_shuffled_credit` | `0.9745 → 1.6052` (`+0.631`) | `1.2030 → 1.5211` (`+0.318`) | `61.5% → 45.8%` | `19.8% → 53.1%` | `1.000` | `18.7%` / `0.4%` / `1.055` | `+0.2089` | `0.437` / `0.266` | `0.815 → 0.798` |

---

## Implications for the 3-Arm `1B` (`1b_aleph`, `N1B_D60M`) Replication

1. **Replicating `flat_matched`, `nested_generic_aux`, and `nested_bpd_metacoda` at `1B` (`1,018,226,688` params) on identical 60M data is well-justified** to test whether the Pre-SFT LM gain (`−21.7 mnats/B` over `flat_matched`), `BLiMP` gap (`+16.7 pp`), zero-overhead `M₁` calibration (`Brier 0.148` vs `0.424`), and `2.5×` tighter depth-shift stability (`+0.064` vs `+0.157 nats/B`) survive a `10×` parameter jump.
2. **Do NOT rely on the unmodified 2-epoch / 0%-replay SFT stage alone for behavioral confirmation at `1B`:** this audit proves the frozen SFT stage saturates `dev_gb` at `100%`, leaves `state_tracking` at `~18%` chance, and injects `+0.42 to +0.64 nats/B` forgetting because it lacks pretraining replay. Therefore, on the `1B` run:
   - **Always preserve `pretrain_checkpoints/` (`--save-pretrain-resume`)** from the 60M pretraining stage first,
   - Record all Pre-SFT 6-axis metrics (exact `dev_panel` 4-lane `nats/B`, `retention`, `BLiMP`/`EWoK`, `M₁` calibration, `k_out ∈ {1..4}` depth shift, `Floodgates`) cleanly BEFORE any SFT, and
   - Run a **replay-anchored SFT (e.g., 20% pretrain replay + lower LR or LoRA + longer state-tracking curriculum)** as a cleanly labeled post-training evaluation rather than letting 0%-replay full-param SFT destroy pretraining competence.
