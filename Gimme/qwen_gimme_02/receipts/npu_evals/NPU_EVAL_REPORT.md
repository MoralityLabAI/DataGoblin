# QWEN-GIMME-02 — AMD Ryzen AI XDNA2 NPU Multi-Suite Benchmark Report (8-Model Matrix)

**Hardware Envelope:** AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM, `< 1` host CPU core).  
**NPU Runner Commit:** `patrickdugan/Dexys-NPU-Runners@4b1f81ff3fec003a4134c1062f938447d297428b` (`Qwen35GimmeNPURunner`, `Q4_1`/`Q8_0` quantized `744.1 MB`/ckpt, `100.5–152.9 tok/s` prefill, `6.2–10.5 tok/s` decode, `0` `lm_head_topk` mismatches, `cos_q4_cpu_vs_xdna2_npu = 0.9986–0.9994`).  
**Machine-Readable Receipt:** [NPU_MULTI_SUITE_SUMMARY.json](./NPU_MULTI_SUITE_SUMMARY.json).

---

## 1. `dg-checkpoint-bench` Tier-1 (`30/30` Evals, `180` Items / Model, `cap=160`, Solo XDNA2 NPU)

| Model | Params / Runtime | Coverage | Macro | Code | Math | STEM | Lang | Logic | DG / Agt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basil-1B** | 1.0B DuoDiT (`npu_deli`) | `30/30` | **`40.6%`** | `26.7%` | **`53.3%`** | **`53.3%`** | `36.7%` | `46.7%` | `26.7%` |
| **Bonsai 2 4B** | 4.0B 1-bit PTQ1_0 (`flm` NPU2) | `30/30` | **`37.8%`** | **`36.7%`** | `40.0%` | `26.7%` | **`70.0%`** | `16.7%` | **`36.7%`** |
| **Gimme-0.8B 30M Q1 Flat (`44v`)** | 0.8B `P4 A4^4 B4^2 M4^2 C8` (pre-spec) | `30/30` | **`36.1%`** | `13.3%` | `40.0%` | `43.3%` | `60.0%` | `40.0%` | `20.0%` |
| **Gimme-0.8B 60M Q1 Flat (`44v`)** | 0.8B `P4 A4^4 B4^2 M4^2 C8` (+spec) | `30/30` | **`33.9%`** | `10.0%` | `36.7%` | `36.7%` | `56.7%` | `36.7%` | `26.7%` |
| **Gimme-0.8B 60M Q2 Nested (`44v`)** | 0.8B `P4 ((A4)^2 B4 M4)^2 C8` (+spec) | `30/30` | **`32.8%`** | `13.3%` | `23.3%` | `36.7%` | `46.7%` | `40.0%` | **`36.7%`** |
| **Gimme-0.8B 10M Q0 (`24v`)** | 0.8B `P4 A4 B4 M4 C8` | `30/30` | **`29.4%`** | `16.7%` | `20.0%` | `26.7%` | `43.3%` | **`53.3%`** | `16.7%` |
| **Gimme-0.8B 30M Q2 Nested (`44v`)** | 0.8B `P4 ((A4)^2 B4 M4)^2 C8` (pre-spec) | `30/30` | **`27.2%`** | `10.0%` | `33.3%` | `36.7%` | `50.0%` | `26.7%` | `6.7%` |
| **Qwen3.5-0.8B Base (`24v`)** | 0.8B stock base | `30/30` | **`16.1%`** | `3.3%` | `3.3%` | `6.7%` | `40.0%` | `16.7%` | `26.7%` |

**Takeaways (Tier-1 30-Eval Exposure Curve):**
- **`30M Q1 Flat (44v)` is the highest-scoring `0.8B` checkpoint on general Tier-1 (`36.1%`, `+20.0 pp` over Base)** — closing to within **`1.7 pp`** of 5× larger 1-bit `Bonsai 2 4B` (`37.8%`) and `4.5 pp` of `Basil-1B` (`40.6%`).
- **`30M -> 60M` (Stage-2 with 15% specialist lane) reveals a sharp schedule specialization split:** `Q1 Flat` traded `-2.2 pp` general macro (`36.1% -> 33.9%`) for `+6.7 pp` DG/Agt (`20.0% -> 26.7%`), whereas **`Q2 Nested` jumped `+5.6 pp` overall (`27.2% -> 32.8%`) and `+30.0 pp` on DG/Agt (`6.7% -> 36.7%`, tying `Bonsai 2 4B` and beating `Basil-1B` by `+10 pp`)**.

---

## 2. GoblinBench Research Verifiers v2.1 (`rv21_dev16`: 8 Families × 2 = 16 Autonomous Multi-Turn Episodes)

| Candidate | Evaluated | Macro Score | Macro Capability | Episode Success | Req Fail | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `control/reference` | control | `62.50%` | `62.50%` | `62.50%` | `0/0` | — |
| **`Bonsai 2 4B` (1-bit NPU2)** | `true` | **`18.75%`** | **`37.81%`** | `3/16` (`18.75%`) | `0/71` | `343.2` |
| **`Gimme-0.8B 60M Q2 Nested (44v)`** | `true` | **`6.25%`** | **`17.50%`** | **`1/16` (`6.25%`)** | `9/64` | `753.8` |
| **`Gimme-0.8B 60M Q1 Flat (44v)`** | `true` | `0.00%` | `13.12%` | `0/16` (`0.00%`) | `10/36` | `589.9` |
| **`Gimme-0.8B 10M Q0 (24v)`** | `true` | `0.00%` | `6.25%` | `0/16` (`0.00%`) | `7/80` | `846.8` |
| **`Gimme-0.8B 30M Q2 Nested (44v)`** | `true` | `0.00%` | `3.75%` | `0/16` (`0.00%`) | `13/43` | `977.4` |
| **`Qwen3.5-0.8B Base (24v)`** | `true` | `0.00%` | `2.81%` | `0/16` (`0.00%`) | `14/41` | `772.7` |
| **`Gimme-0.8B 30M Q1 Flat (44v)`** | `true` | `0.00%` | `1.25%` | `0/16` (`0.00%`) | `16/27` | `781.9` |
| `Basil-1B` (DuoDiT NPU)* | `false` | `0.00%` | `0.00%` | `0/16` (`0.00%`) | `16/16` | `480.2` |
| `control/noop` | control | `0.00%` | `0.00%` | `0.00%` | `0/0` | — |

*\*`Basil-1B` exceeded GoblinBench's unmodified `30s` per-request timeout on all 16 long multi-turn contexts (`model_evaluated=false`).*

**Takeaway:** The `30M -> 60M` stage drove nearly all autonomous research verifier capability (`Q2 Nested: 3.75% -> 17.50%`, solving `1/16` episodes; `Q1 Flat: 1.25% -> 13.12%`), with **`Q2 Nested > Q1 Flat` at both 30M and 60M**.

---

## 3. `QWEN-GIMME-EBR-01` Held-Out Fixtures — Audited Binary `k/48` Shared-Root (`N=64`) & True Iso-FLOP Analysis

> **Audit & Banked Cost Baseline (`SHARED_ROOT_ISOCOST_RECEIPT.json` v2):**
> - **Banked Cost Baseline:** **`Gimme-0.8B 30M Q1 Flat (44v)`** (`weights_sha256 = 00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d`, [BANKED_COST_BASELINE.json](../../../qwen_gimme_ebr_01/receipts/BANKED_COST_BASELINE.json)) — top 0.8B generalist (`36.1%` Tier-1) and tied #1 on shared-48 direct constraint reasoning (`17/48 = 35.42%`) at `0.516×` `Basil-1B`'s estimated FLOPs.
> - **Strict binary `k/48` & root-level restart audit:** Earlier non-`1/48` rates (`21.53%`, `19.44%`, `15.97%`) were 3-seed averages (`1/144` resolution), which also distorted binary sign-test `W/L` counts. Every arm below is audited strictly at root level (`k/48` reasoning and `k/16` retention, exact multiples of `1/48` and `1/16`), with per-seed `k/48` and 3-seed means reported separately.
> - **True `<0.3%` iso-FLOP matching:** `Bo69` (`474.8 GF`) matches `CoT-48` (`476.0 GF`; note `7/48` timeouts) and `Bo141` (`647.4 GF`) matches `CoT-160` (`646.5 GF`; `0` timeouts). Full receipt: [SHARED_ROOT_ISOCOST_RECEIPT.json](../../../qwen_gimme_ebr_01/receipts/SHARED_ROOT_ISOCOST_RECEIPT.json).

| Arm (Exact Same 64 Shared Roots: Binary `k/48` & `k/16`) | Reas `k/48` (`ITT`) | Per-Seed `k/48` (`3s` Mean) | Ret `k/16` (`arith / fact / json`) | `decoy_all` / `decoy \| wp` | `err` / `unp` | GFLOP / Item |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`30M Q1 Flat` Direct** *(Banked Cost Baseline)* | **`17/48` (`35.42%`)** | single ckpt | `9/16` (`1/6, 4/5, 4/5`) | `27.1%` / `41.9%` | `0` / `0` | **`312.6`** |
| **`Basil-1B` Direct** (1.0B DuoDiT) | **`17/48` (`35.42%`)** | single ckpt | `6/16` (`1/6, 1/5, 4/5`) | `31.2%` / `48.4%` | `0` / `0` | `606.2` |
| `60M Q1 Flat` CoT-160 | `15/48` (`31.25%`) | single ckpt | `14/16` (`6/6, 3/5, 5/5`) | **`10.4%`** / **`15.6%`** | `1` / `0` | `645.0` |
| `60M Q2 Nested` CoT-160 | `14/48` (`29.17%`) | single ckpt | `13/16` (`3/6, 5/5, 5/5`) | `20.8%` / `30.3%` | `0` / `1` | `646.5` |
| `Basil-1B` CoT-160 | `14/48` (`29.17%`) | single ckpt | `15/16` (`6/6, 4/5, 5/5`) | `18.8%` / `26.5%` | `0` / `0` | `1135.1` |
| `60M Q2 Nested` Direct (NPU chat) | `11/48` (`22.92%`) | single ckpt | `9/16` (`0/6, 4/5, 5/5`) | `39.6%` / `51.3%` | `0` / `0` | `309.4` |
| `60M Q2 + E1_ebr` (`k=1`) | `11/48` (`22.92%`) | `11, 10, 10` (`21.53%`) | `9/16` (`0/6, 4/5, 5/5`) | `31.2%` / `40.5%` | `0` / `0` | `310.0` |
| `60M Q2 + E2_ebr Bo69 (minE)` *(iso-`CoT-48`)* | `11/48` (`22.92%`) | `11, 12, 9` (`22.22%`) | `10/16` (`0/6, 5/5, 5/5`) | `29.2%` / `37.8%` | `0` / `0` | **`474.8`** |
| `Bonsai 2 4B` CoT-160 | `11/48` (`22.92%`) | single ckpt | **`16/16`** (`6/6, 5/5, 5/5`) | `20.8%` / `27.8%` | `0` / `1` | `3023.2` |
| `60M Q2 + O2_deep_ctrl` (`k=6`) | `10/48` (`20.83%`) | `11, 10, 10` (`21.53%`) | `9/16` (`0/6, 4/5, 5/5`) | `25.0%` / `31.6%` | `0` / `0` | `311.7` |
| `10M Q0` Direct / `Bonsai 2 4B` Direct | `10/48` (`20.83%`) | single ckpt | `9–10/16` (`0/6`) | `39.6–45.8%` / `57.9–86.4%` | `0` / `0–16` | `169.7` / `1342.1` |
| `60M Q2 + E2_ebr` (`K=1`) / `Bo69 (Maj)` | `9/48` (`18.75%`) | `9, 9, 9` (`18.75%`) | `9/16` (`0/6, 4/5, 5/5`) | `31.2%` / `38.5%` | `0` / `0` | `311.8` / `474.8` |
| `60M Q2 Nested` CoT-48 *(degraded: `7` timeouts)* | `9/48` (`18.75%`) | single ckpt | `11/16` (`1/6, 5/5, 5/5`) | `22.9%` / `37.9%` | `7` / `3` | **`476.0`** |
| `60M Q2 + E2_ebr Bo141 (minE)` *(iso-`CoT-160`)* | `9/48` (`18.75%`) | `11, 11, 9` (`21.53%`) | `10/16` (`0/6, 5/5, 5/5`) | `29.2%` / `35.9%` | `0` / `0` | **`647.4`** |
| `60M Q2 + E2_ebr Bo141 (Maj)` *(iso-`CoT-160`)* | `9/48` (`18.75%`) | `9, 9, 9` (`18.75%`) | `9/16` (`0/6, 4/5, 5/5`) | `31.2%` / `38.5%` | `0` / `0` | **`647.4`** |
| `60M Q1` / `30M Q2` / `Base` Direct | `9/48` (`18.75%`) | single ckpt | `8–9/16` (`0–1/6`) | `35.4–50.0%` / `43.6–61.5%` | `0` / `0` | `172–314` |
| `60M Q2` Frozen BF16 Raw Readout | `8/48` (`16.67%`) | single ckpt | `9/16` (`0/6, 4/5, 5/5`) | `37.5%` / `45.0%` | `0` / `0` | `309.4` |

### Strict Binary Paired Contrasts (`N=48` Reasoning vs. `N=16` Retention Kept Separate)

| Contrast | Reasoning Δ (`N=48`, Binary `W/L`, 95% CI, `p`) | Retention Δ (`N=16`, Binary `W/L`, 95% CI, `p`) | FLOP Match |
| :--- | :---: | :---: | :--- |
| **`60M_Q2 CoT-160 − Direct`** | `+6.25 pp` (`7/4`, `[-6.25, +18.75]`, `0.549`) — **null** | **`+25.00 pp`** (`4/0`, `[+6.25, +50.00]`, `0.125`) | `2.09×` FLOPs |
| **`60M_Q2 CoT-160 − Bo141 (minE)`** *(exact iso-FLOP)* | `+10.42 pp` (`9/4`, `[-4.17, +25.00]`, `0.267`) — **null** | `+18.75 pp` (`3/0`, `[+0.00, +37.50]`, `0.250`) | `646.5` vs `647.4 GF` (`99.9%`) |
| **`60M_Q2 CoT-160 − E1_ebr`** | `+6.25 pp` (`9/6`, `[-10.42, +20.83]`, `0.607`) — **null** | **`+25.00 pp`** (`4/0`, `[+6.25, +50.00]`, `0.125`) | `2.09×` FLOPs |
| **`60M_Q2 CoT-160 − O2_deep_ctrl`** | `+8.33 pp` (`9/5`, `[-8.33, +22.92]`, `0.424`) — **null** | **`+25.00 pp`** (`4/0`, `[+6.25, +50.00]`, `0.125`) | `2.07×` FLOPs |
| **`60M_Q2 CoT-48 − Bo69 (minE)`** *(exact iso-FLOP)* | **`-4.17 pp`** (`6/8`, `[-18.75, +10.42]`, `0.791`) — **null** | `+6.25 pp` (`1/0`, `[+0.00, +18.75]`, `1.000`) | `476.0` vs `474.8 GF` (`99.7%`; `CoT-48` has `7` timeouts) |
| **`60M_Q2 Bo141 (minE) − E2_ebr (K=1)`** | **`+0.00 pp`** (`1/1`, `[-6.25, +6.25]`, `1.000`) — **flat** | `+6.25 pp` (`1/0`) | `2.08×` FLOPs buys `0/48` net gain |
| **`30M_Q1 Direct − Basil-1B Direct`** | **`+0.00 pp`** (`8/8`, `[-16.67, +16.67]`, `1.000`) — **exact tie** | `+18.75 pp` (`4/1`) | **`0.516×` FLOPs (`312.6` vs `606.2 GF`)** |
| **`Basil-1B CoT-160 − Direct`** | **`-6.25 pp`** (`8/11`, `[-22.92, +10.42]`, `0.648`) — **null** | **`+56.25 pp`** (`9/0`, `[+31.25, +81.25]`, **`0.0039`**) | `1.87×` FLOPs |
| **`Bonsai 2 4B CoT-160 − Direct`** | `+2.08 pp` (`7/6`, `[-12.50, +16.67]`, `1.000`) — **null** | **`+37.50 pp`** (`6/0`, `[+12.50, +62.50]`, **`0.0312`**) | `2.25×` FLOPs |

**Key Separation — Retention / Constraint Preservation vs. Multi-Step Reasoning:**
- **Reasoning (`N=48`):** Banked **`30M Q1 Flat Direct`** (`17/48 = 35.42%`, `312.6 GF`) ties `Basil-1B Direct` (`17/48`, `606.2 GF`) at half the FLOPs. Neither `60M Q2 CoT-160` (`14/48`), `CoT-48` (`9/48`), `E1_ebr` (`11/48`), nor exact iso-FLOP `E2_ebr Bo69/Bo141` (`11/48`, `9/48`) establishes a reasoning gain over direct execution or matched ordinary controls.
- **Retention & Constraint Preservation (`N=16`):** Subtype breakdown shows why CoT-160 shines on retention even without beating Direct on reasoning: `factual_mcq` (`4–5/5`) and `json_extract` (`4–5/5`) are nearly saturated in direct mode, whereas **2-step `arithmetic_mod10`** rises from **`0–1/6`** across all Direct and single-token EBR arms (`0/6` on `E1`/`E2`/`Bo69`/`Bo141`) to **`3–6/6`** under `CoT-160`, alongside clean `decoy | wrong_parsed` drops (`51.3% -> 30.3%` on `60M Q2`, `61.5% -> 15.6%` on `60M Q1`).

---

## 4. `r2_fresh` NPU Diagnostic (`r2_attention_recall_kv` & `r2_fresh_ir_verify`)

- **`r2_attention_recall_kv` (`N=16`):** `60M Q2 Nested` **`50.0%` (`8/16`, `16/16` valid JSON)** vs `10M Q0` `31.2%` (`5/16`) vs `60M Q1 Flat` `0.0%` (`0/16`, `7/16` valid JSON).
- **`r2_fresh_ir_verify` (`N=16`):** `60M Q2 Nested` classified `decision` correctly on `3/4` inspected samples but failed exact string match (`0/16`) because it overfit `"env_name": "flood_fill"` from the 15% specialist lane instead of copying `"fresh_gate_r2_*"` (`60M Q1 Flat` copied `env_name` -> `4/16 = 25.0%`; `10M Q0` abstained `16/16`).
