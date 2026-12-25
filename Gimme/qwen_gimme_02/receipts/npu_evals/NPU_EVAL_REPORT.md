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

## 3. `QWEN-GIMME-EBR-01` Held-Out Fixtures on Live XDNA2 NPU (`Direct N=128` & `Short-CoT N=64`)

Lineage-isolated held-out probes (`fictional_state_tracking`, `stagecraft`, `exact_csp`, `benign_retention`, seed band `[81701..81999]`):

### 3A. Direct Mode (`N = 128`: `32` / Family, `max_tokens = 16`, `0` Errors Across All 8 Models)

| Model (XDNA2 NPU) | Reasoning Exact (`N=96`) | State Track (`32`) | Stagecraft (`32`) | Exact CSP (`32`) | Retention (`32`) | Decoy \| Wrong | Parsed | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Basil-1B` (1.0B DuoDiT)** | **`38.54%`** | **`18.8%`** | `46.9%` | **`50.0%`** | `46.9%` | `42.4%` | `100.0%` | `672.4` |
| **`Gimme-0.8B 30M Q1 Flat (44v)`** | **`32.29%`** | `6.2%` | **`62.5%`** | `28.1%` | `56.2%` | **`33.9%`** | `100.0%` | `373.1` |
| **`Gimme-0.8B 30M Q2 Nested (44v)`** | `26.04%` | `12.5%` | `34.4%` | `31.2%` | `53.1%` | `40.8%` | `100.0%` | `199.9` |
| **`Gimme-0.8B 60M Q2 Nested (44v)`** | `25.00%` | `6.2%` | `31.2%` | `37.5%` | `62.5%` | `47.2%` | `100.0%` | `295.0` |
| **`Bonsai 2 4B` (1-bit FLM)** | `21.88%` | `0.0%` | `21.9%` | `43.8%` | **`65.6%`** | `49.3%` | `66.7%` | `239.0` |
| `Gimme-0.8B 10M Q0 (24v)` | `21.88%` | `0.0%` | `28.1%` | `37.5%` | `53.1%` | `52.0%` | `100.0%` | `223.2` |
| `Gimme-0.8B 60M Q1 Flat (44v)` | `21.88%` | `0.0%` | `25.0%` | `40.6%` | `62.5%` | `54.7%` | `100.0%` | `402.6` |
| `Qwen3.5-0.8B Base (24v)` | `19.79%` | `0.0%` | `21.9%` | `37.5%` | `50.0%` | `50.6%` | `100.0%` | `294.6` |

### 3B. Short Scratchpad CoT Mode (`N = 64`: `16` / Family, `max_tokens = 160`)

| Model (XDNA2 NPU) | Reasoning Exact (`N=48`) | State Track (`16`) | Stagecraft (`16`) | Exact CSP (`16`) | Retention (`16`) | Decoy \| Wrong | Errors | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gimme-0.8B 60M Q1 Flat (44v)`** | **`31.25%`** (`+9.4 pp` vs Direct) | `6.2%` | **`43.8%`** | **`43.8%`** | `87.5%` (`+25.0 pp`) | **`15.2%`** | `5` | `2014.2` |
| **`Basil-1B` (1.0B DuoDiT)** | **`29.17%`** | **`25.0%`** | `37.5%` | `25.0%` | `93.8%` (`+46.9 pp`) | `26.5%` | `0` | `2467.4` |
| **`Gimme-0.8B 60M Q2 Nested (44v)`** | **`29.17%`** (`+4.2 pp` vs Direct) | `6.2%` | **`43.8%`** | `37.5%` | `81.2%` (`+18.7 pp`) | `29.4%` | `0` | `1991.7` |
| **`Bonsai 2 4B` (1-bit FLM)** | `22.92%` (`+1.0 pp`) | `12.5%` | `18.8%` | `37.5%` | **`100.0%`** (`+34.4 pp`) | `27.0%` | `0` | `825.5` |
| `Gimme-0.8B 30M Q2 Nested (44v)`* | `18.75%` *(degraded)* | `18.8%` | `37.5%` | `0.0%*` | `75.0%` | `10.3%` | `27*` | `1409.1` |

*\*`30M Q2 CoT` experienced `27/64` client `90s` timeouts during background NPU contention (affecting all 16 `exact_csp` items); reported transparently as partial/degraded.*

**Key Cross-Suite Takeaways:**
- **Multi-token CoT outperforms post-hoc single-token energy refinement (`E1`/`E2`):** Giving frozen `60M Q2 Nested` a short `<=160`-token scratchpad lifts reasoning to **`29.17%`** (beating all 11 trained `E1`/`E2`/`O1`/`O2` single-token latent refiners `20.1%–23.6%`), lifts retention to **`81.2%`** (`+18.7 pp`), and cuts local-consistency decoy traps from `47.2%` down to **`29.4%`**.
- **Parallel diffusion vs. autoregressive recurrence:** In direct single-pass mode, **`Basil-1B` (1.0B DuoDiT)** leads all 8 models at **`38.54%`** (`ExactCSP 50.0%`, `Stagecraft 46.9%`), demonstrating the advantage of bidirectional iterative refinement over single-pass causal decoding on constraint-satisfaction tasks.

---

## 4. `r2_fresh` NPU Diagnostic (`r2_attention_recall_kv` & `r2_fresh_ir_verify`)

- **`r2_attention_recall_kv` (`N=16`):** `60M Q2 Nested` **`50.0%` (`8/16`, `16/16` valid JSON)** vs `10M Q0` `31.2%` (`5/16`) vs `60M Q1 Flat` `0.0%` (`0/16`, `7/16` valid JSON).
- **`r2_fresh_ir_verify` (`N=16`):** `60M Q2 Nested` classified `decision` correctly on `3/4` inspected samples but failed exact string match (`0/16`) because it overfit `"env_name": "flood_fill"` from the 15% specialist lane instead of copying `"fresh_gate_r2_*"` (`60M Q1 Flat` copied `env_name` -> `4/16 = 25.0%`; `10M Q0` abstained `16/16`).
