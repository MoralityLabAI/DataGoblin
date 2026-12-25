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

## 3. `QWEN-GIMME-EBR-01` Held-Out Fixtures — Matched Shared-Root (`N=64`) & Iso-Cost Analysis

> **Methodological correction (shared-root & clean-denominator re-scoring):** Earlier full-split summaries (`N=128` Direct vs `N=64` CoT) mixed cohort sizes and allowed timeouts/unparsed replies (`pred=None`) to deflate `decoy | wrong`. The table below restricts **every** arm — live XDNA2 NPU `Direct`, `CoT-48`, `CoT-160`, and offline `60M Q2` energy/ordinary refiners including iso-FLOP multi-restart `E2_ebr` (`Bo32` / `Bo128`) — to the **exact same 64 shared roots (`48` reasoning + `16` retention)**, separating strict intent-to-treat (`ITT`), parsed-only (`parsed`), unconditional decoy rate (`decoy_all`), clean parsed-wrong decoy rate (`decoy | wrong_parsed`), timeouts (`err`), unparsed replies (`unp`), realized per-item FLOPs (`GFLOP/item`), and wall-clock (`s/item`). Full receipt: [SHARED_ROOT_ISOCOST_RECEIPT.json](../../../qwen_gimme_ebr_01/receipts/SHARED_ROOT_ISOCOST_RECEIPT.json).

| Arm (Exact Same 64 Shared Roots: 48 Reas + 16 Ret) | Reas `ITT` | Reas `Parsed` | Ret `ITT` (`16`) | `decoy_all` | `decoy \| wrong_parsed` | `err` (R+T) / `unp` | Est. GFLOP / Item | Wall (s/it) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`30M Q1 Flat` Direct** | **`35.42%`** | `35.42%` | `56.2%` | `27.1%` | `41.9%` | `0+0` / `0` | `312.6` | `3.5` |
| **`Basil-1B` Direct** (1.0B DuoDiT) | **`35.42%`** | `35.42%` | `37.5%` | `31.2%` | `48.4%` | `0+0` / `0` | `606.2` | `5.4` |
| **`60M Q1 Flat` CoT-160** | `31.25%` | `31.91%` | `87.5%` | **`10.4%`** | **`15.6%`** | `1+0` / `0` | `645.0` | `52.5` |
| **`60M Q2 Nested` CoT-160** | `29.17%` | `29.79%` | `81.2%` | `20.8%` | `30.3%` | `0+0` / `1` | `646.5` | `36.5` |
| **`Basil-1B` CoT-160** | `29.17%` | `29.17%` | `93.8%` | `18.8%` | `26.5%` | `0+0` / `0` | `1135.1` | `44.8` |
| **`60M Q2 Nested` Direct** (NPU chat) | `22.92%` | `22.92%` | `56.2%` | `39.6%` | `51.3%` | `0+0` / `0` | `309.4` | `2.5` |
| **`Bonsai 2 4B` CoT-160** | `22.92%` | `23.40%` | **`100.0%`** | `20.8%` | `27.8%` | `0+0` / `1` | `3023.2` | `14.9` |
| `60M Q2 + O2_deep_ctrl` (offline `k=6`) | `21.53%` | `21.53%` | `56.2%` | `27.1%` | `34.6%` | `0+0` / `0` | `311.7` | `2.6` |
| `60M Q2 + E1_ebr` (offline `k=1`) | `20.83%` | `20.83%` | `56.2%` | `34.0%` | `43.0%` | `0+0` / `0` | `310.0` | `2.6` |
| `Bonsai 2 4B` Direct | `20.83%` | `31.25%` | `62.5%` | `39.6%` | `86.4%` | `0+0` / `16` | `1342.1` | `1.9` |
| `10M Q0` Direct | `20.83%` | `20.83%` | `56.2%` | `45.8%` | `57.9%` | `0+0` / `0` | `169.7` | `2.1` |
| `60M Q2 + E2_ebr Bo32 (minE)` *(iso-FLOP Tier 2)* | `19.44%` | `19.44%` | `62.5%` | `31.2%` | `38.8%` | `0+0` / `0` | `386.1` | `8.6` |
| `60M Q2 + E2_ebr Bo128 (minE)` *(iso-FLOP Tier 3)* | `19.44%` | `19.44%` | `62.5%` | `29.9%` | `37.1%` | `0+0` / `0` | `616.2` | `26.8` |
| `60M Q2 Nested` CoT-48 *(truncated budget)* | `18.75%` | `23.68%` | `68.8%` | `22.9%` | `37.9%` | `7+0` / `3` | `476.0` | `79.4` |
| `60M Q2 + E2_ce` / `E2_ebr` (`k=4`) | `18.75%` | `18.75%` | `56.2%` | `32.6–33.3%` | `40.2–41.0%` | `0+0` / `0` | `311.8` | `2.7` |
| `60M Q1 Flat` Direct / `30M Q2` Direct / `Base` Direct | `18.75%` | `18.75%` | `50.0–56.2%` | `35.4–50.0%` | `43.6–61.5%` | `0+0` / `0` | `172–314` | `1.6–3.3` |
| `30M Q2 Nested` CoT-160 *(partial/timeouts)* | `18.75%` | `31.03%` | `75.0%` | `14.6%` | `35.0%` | `19+4` / `0` | `617.3` | `52.8` |
| `60M Q2` Frozen BF16 Raw Readout | `16.67%` | `16.67%` | `56.2%` | `37.5%` | `45.0%` | `0+0` / `0` | `309.4` | `2.5` |

### Paired Root-Level Contrasts on the Exact Same 48 Reasoning & 16 Retention Roots

| Contrast | Reasoning Δ (`N=48`, 95% CI, sign `p`) | Retention Δ (`N=16`, 95% CI, sign `p`) | Cost Comparison |
| :--- | :---: | :---: | :--- |
| **`60M_Q2 CoT-160 − Direct`** | `+6.25 pp` (`[-6.25, +18.75]`, `p=0.549`) — **null** | **`+25.00 pp`** (`[+6.25, +50.00]`, `p=0.125`) | `2.09×` FLOPs (`646.5` vs `309.4 GF`), `14.6×` wall |
| **`60M_Q2 CoT-160 − E2_ebr Bo128 (minE)`** *(iso-FLOP)* | `+9.72 pp` (`[-4.17, +24.31]`, `p=0.424`) — **null** | `+18.75 pp` (`[+0.00, +43.75]`) | Matched FLOPs (`646.5` vs `616.2 GF`) |
| **`60M_Q2 CoT-160 − E1_ebr`** | `+8.33 pp` (`[-6.94, +22.92]`, `p=1.000`) — **null** | **`+25.00 pp`** (`[+6.25, +50.00]`, `p=0.125`) | `2.09×` FLOPs (`646.5` vs `310.0 GF`) |
| **`60M_Q2 CoT-160 − O2_deep_ctrl`** | `+7.64 pp` (`[-6.25, +21.55]`, `p=1.000`) — **null** | **`+25.00 pp`** (`[+6.25, +50.00]`) | `2.07×` FLOPs (`646.5` vs `311.7 GF`) |
| **`60M_Q2 CoT-48 − E2_ebr Bo32 (minE)`** *(iso-FLOP)* | **`-0.69 pp`** (`[-13.89, +13.19]`, `p=0.791`) — **tie** | `+6.25 pp` (`[-12.50, +25.00]`) | `1.23×` FLOPs (`476.0` vs `386.1 GF`) |
| **`60M_Q2 CoT-48 − Direct`** | **`-4.17 pp`** (`[-18.75, +10.42]`, `p=0.774`) — **null** | `+12.50 pp` (`[-6.25, +37.50]`) | Truncated CoT hurts ITT accuracy |
| **`60M_Q2 E2_ebr Bo128 (minE) − Bo128 (Maj)`** | `+0.69 pp` (`[-2.78, +5.56]`, `p=1.000`) — **null** | `+6.25 pp` | Equal FLOPs (`616.2 GF`); minE adds ~0 |
| **`60M_Q1 CoT-160 − Direct`** | `+12.50 pp` (`[-2.08, +27.08]`, `p=0.180`) — **null** | `+31.25 pp` (`[+0.00, +56.25]`, `p=0.125`) | `2.05×` FLOPs (`645.0` vs `314.0 GF`) |
| **`Basil-1B CoT-160 − Direct`** | **`-6.25 pp`** (`[-22.92, +10.42]`, `p=0.648`) — **null** | **`+56.25 pp`** (`[+31.25, +81.25]`, `p=0.004`) | `1.87×` FLOPs (`1135.1` vs `606.2 GF`) |
| **`Bonsai 2 4B CoT-160 − Direct`** | `+2.08 pp` (`[-12.50, +16.67]`, `p=1.000`) — **null** | **`+37.50 pp`** (`[+12.50, +62.50]`, `p=0.031`) | `2.25×` FLOPs (`3023.2` vs `1342.1 GF`) |
| **`30M_Q1 Direct − 60M_Q2 CoT-160`** | `+6.25 pp` (`[-8.33, +20.83]`, `p=0.581`) | `-25.00 pp` | **`0.48×` FLOPs (`312.6` vs `646.5 GF`), `10.4×` faster** |

**Corrected Cross-Suite Takeaways (No Overclaiming):**
- **Do NOT claim CoT decisively beats energy refinement on reasoning:** On the exact 48 shared reasoning roots, **zero** paired reasoning contrasts between `CoT-160`, `CoT-48`, `Direct`, `E1_ebr`, `E2_ebr`, iso-FLOP `E2_ebr Bo32/Bo128 (minE)`, or `O2_deep_ctrl` exclude zero. `CoT-160` has a modest positive point edge (`+6.25` to `+10.42 pp` over `Direct`/`E1`/`E2`, `p = 0.27–1.00`) at **`~2.1×` FLOPs** and **`14.6×` wall-clock**, whereas truncated `CoT-48` (`18.75%`) slightly *trails* both `Direct` (`22.92%`) and `E1_ebr` (`20.83%`).
- **Where `CoT-160` *does* show genuine separation:** (1) **Retention (`N=16`)** improves significantly with `95% CIs` excluding zero (`60M Q2`: `+25.0 pp`, `Basil-1B`: `+56.2 pp`, `Bonsai 2 4B`: `+37.5 pp`), and (2) **clean `decoy | wrong_parsed`** genuinely drops even after removing timeouts and unparsed outputs (`60M Q2`: `51.3% -> 30.3%`, `60M Q1`: `61.5% -> 15.6%`, `Basil-1B`: `48.4% -> 26.5%`, `Bonsai 2 4B`: `86.4% -> 27.8%`).
- **Best cost-normalized direct constraint reasoners:** **`30M Q1 Flat Direct`** (`35.42%`, `312.6 GF`, `3.5s`) and **`Basil-1B Direct`** (`35.42%`, `606.2 GF`, `5.4s`) tie for the highest shared-root reasoning accuracy at `0.48×`–`0.94×` the FLOPs and `7×`–`10×` lower latency than `60M Q2 CoT-160`.
- **Iso-FLOP multi-restart `E2_ebr` (`Bo32` / `Bo128`) confirms `BLC-16`:** Scaling `E2_ebr` from `K=1` (`311.8 GF`) to `K=128` (`616.2 GF`, matching `CoT-160`'s FLOP budget) changes reasoning accuracy by only `+0.69 pp` (`18.75% -> 19.44%`, `p = 1.000`), and lowest-energy selection (`minE`) does not beat majority voting (`+0.69 pp`, `p = 1.000`).

---

## 4. `r2_fresh` NPU Diagnostic (`r2_attention_recall_kv` & `r2_fresh_ir_verify`)

- **`r2_attention_recall_kv` (`N=16`):** `60M Q2 Nested` **`50.0%` (`8/16`, `16/16` valid JSON)** vs `10M Q0` `31.2%` (`5/16`) vs `60M Q1 Flat` `0.0%` (`0/16`, `7/16` valid JSON).
- **`r2_fresh_ir_verify` (`N=16`):** `60M Q2 Nested` classified `decision` correctly on `3/4` inspected samples but failed exact string match (`0/16`) because it overfit `"env_name": "flood_fill"` from the 15% specialist lane instead of copying `"fresh_gate_r2_*"` (`60M Q1 Flat` copied `env_name` -> `4/16 = 25.0%`; `10M Q0` abstained `16/16`).
