# QWEN-GIMME-02 — AMD Ryzen AI XDNA2 NPU Multi-Suite Benchmark Report

**Hardware Envelope:** AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM, `< 1` host CPU core).  
**NPU Runner Commit:** `patrickdugan/Dexys-NPU-Runners@4b1f81ff3fec003a4134c1062f938447d297428b` (`Qwen35GimmeNPURunner`, `Q4_1`/`Q8_0` quantized `744.1 MB`/ckpt, `100.5–152.9 tok/s` prefill, `6.2–10.5 tok/s` decode, `0` `lm_head_topk` mismatches, `cos_q4_cpu_vs_xdna2_npu = 0.9986–0.9994`).  
**Machine-Readable Receipt:** [NPU_MULTI_SUITE_SUMMARY.json](./NPU_MULTI_SUITE_SUMMARY.json).

---

## 1. `dg-checkpoint-bench` Tier-1 (`30/30` Evals, `180` Items / Model, `cap=160`, Solo XDNA2 NPU)

| Model | Params / Runtime | Coverage | Macro | Code | Math | STEM | Lang | Logic | DG / Agt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basil-1B** | 1.0B DuoDiT (`npu_deli`) | `30/30` | **`40.6%`** | `26.7%` | **`53.3%`** | **`53.3%`** | `36.7%` | `46.7%` | `26.7%` |
| **Bonsai 2 4B** | 4.0B 1-bit PTQ1_0 (`flm` NPU2) | `30/30` | **`37.8%`** | **`36.7%`** | `40.0%` | `26.7%` | **`70.0%`** | `16.7%` | **`36.7%`** |
| **Gimme-0.8B 60M Q1 Flat (`44v`)** | 0.8B `P4 A4^4 B4^2 M4^2 C8` | `30/30` | **`33.9%`** | `10.0%` | `36.7%` | `36.7%` | `56.7%` | `36.7%` | `26.7%` |
| **Gimme-0.8B 60M Q2 Nested (`44v`)** | 0.8B `P4 ((A4)^2 B4 M4)^2 C8` | `30/30` | **`32.8%`** | `13.3%` | `23.3%` | `36.7%` | `46.7%` | `40.0%` | **`36.7%`** |
| **Gimme-0.8B 10M Q0 (`24v`)** | 0.8B `P4 A4 B4 M4 C8` | `30/30` | **`29.4%`** | `16.7%` | `20.0%` | `26.7%` | `43.3%` | **`53.3%`** | `16.7%` |
| **Qwen3.5-0.8B Base (`24v`)** | 0.8B stock base | `30/30` | **`16.1%`** | `3.3%` | `3.3%` | `6.7%` | `40.0%` | `16.7%` | `26.7%` |

**Takeaways (Tier-1 30-Eval):**
- Post-training + recurrence lifted `Qwen3.5-0.8B` by **`+17.8 pp`** (`60M Q1 Flat`: `16.1% -> 33.9%`) and **`+16.7 pp`** (`60M Q2 Nested`: `16.1% -> 32.8%`), closing to within `3.9–5.0 pp` of 5× larger 1-bit `Bonsai 2 4B` (`37.8%`).
- **`60M Q2 Nested`** ties `Bonsai 2 4B` on **DG/Agt (`36.7%`)** and leads `Basil-1B` (`26.7%`) and `60M Q1 Flat` (`26.7%`) by **`+10.0 pp`** on agentic/DataGoblin benchmarks.

---

## 2. GoblinBench Research Verifiers v2.1 (`rv21_dev16`: 8 Families × 2 = 16 Autonomous Multi-Turn Episodes)

| Candidate | Evaluated | Macro Score | Macro Capability | Episode Success | Req Fail | Wall (s) | Key Family Capability Highlights |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `control/reference` | control | `62.50%` | `62.50%` | `62.50%` | `0/0` | — | Reference upper anchor |
| **`Bonsai 2 4B` (1-bit NPU2)** | `true` | **`18.75%`** | **`37.81%`** | `3/16` (`18.75%`) | `0/71` | `343.2` | `cursor_recovery 100%`, `boolean_repair 72.5%`, `belief_update 45%`, `evidence_custody 45%` |
| **`Gimme-0.8B 60M Q2 Nested (44v)`** | `true` | **`6.25%`** | **`17.50%`** | **`1/16` (`6.25%`)** | `9/64` | `753.8` | `boolean_repair 50.0%`, `evidence_custody 37.5%`, `experiment_design 37.5%` |
| **`Gimme-0.8B 60M Q1 Flat (44v)`** | `true` | `0.00%` | `13.12%` | `0/16` (`0.00%`) | `10/36` | `589.9` | `boolean_repair 22.5%`, `experiment_design 22.5%`, `belief_update 15%` |
| **`Gimme-0.8B 10M Q0 (24v)`** | `true` | `0.00%` | `6.25%` | `0/16` (`0.00%`) | `7/80` | `846.8` | `cursor_recovery 22.5%`, `evidence_custody 22.5%` |
| **`Qwen3.5-0.8B Base (24v)`** | `true` | `0.00%` | `2.81%` | `0/16` (`0.00%`) | `14/41` | `772.7` | `ldt_filter 10%`, `cursor_recovery 7.5%` |
| `Basil-1B` (DuoDiT NPU)* | `false` | `0.00%` | `0.00%` | `0/16` (`0.00%`) | `16/16` | `480.2` | *All 16 turns exceeded the 30s per-request client timeout on long 1500+ tok multi-turn contexts (`model_evaluated=false`).* |
| `control/noop` | control | `0.00%` | `0.00%` | `0.00%` | `0/0` | — | Zero lower anchor |

**Takeaways (GoblinBench Research Verifiers v2.1):**
- Clear monotonic capability progression across the `0.8B` family: `Base 0.8B (2.81%)` < `10M Q0 (6.25%)` < `60M Q1 Flat (13.12%)` < **`60M Q2 Nested (17.50%, 6.25% macro score)`** — `60M Q2 Nested` is the **only 0.8B checkpoint to solve an autonomous multi-turn research episode** and even edges `Bonsai 2 4B` on `experiment_design` (`37.5%` vs `30.0%`).

---

## 3. `r2_fresh` NPU Diagnostic (`r2_attention_recall_kv` & `r2_fresh_ir_verify`)

- **`r2_attention_recall_kv` (`N=16`):** `60M Q2 Nested` **`50.0%` (`8/16`, `16/16` valid JSON)** vs `10M Q0` `31.2%` (`5/16`) vs `60M Q1 Flat` `0.0%` (`0/16`, `7/16` valid JSON).
- **`r2_fresh_ir_verify` (`N=16`, diagnosing the Colab R2 drop):** `60M Q2 Nested` classified the `decision` field right on `3/4` inspected samples (`ACCEPT`/`ABSTAIN`/`ACCEPT`) but failed exact string match (`0/16`) specifically because it overfit `"env_name": "flood_fill"` from the 15% Stage-2 specialist lane instead of copying the prompt's `"fresh_gate_r2_*"` identifier (`60M Q1 Flat` copied `env_name` -> `4/16 = 25.0%`; `10M Q0` abstained `16/16`).
