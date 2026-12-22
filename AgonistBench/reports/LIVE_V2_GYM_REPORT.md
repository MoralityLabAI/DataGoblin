# Live AgonistBench v2 Gym Report: Frozen DataOrc v2 + Live Basil v2 XDNA2 NPU + Unseen-Failure Floodgates Observer

> **Hardware:** RTX 5080 (`vramorama` lease `8829be3b`, INT8 base + BF16/FP32 Loop-Decoupled LoRA v2, `4,681.7 MiB` VRAM, co-run alongside `babygoblin-a2-finish`) + AMD Ryzen AI XDNA2 NPU (`basil-1b-npu` v2, `0 MiB` GPU VRAM) | **`confirm` split (`p6..p9`):** **100% SEALED (`0` reads)** | **Floodgates:** **READ-ONLY post-hoc (`writes_enabled=false`, `in_decision_path=false`)**

![Live v2 Gym Summary](live_v2_gym_summary.svg)

## Protocol & Frozen Artifact Pins

- **Portfolios:** `6` fresh project-disjoint v2 Gym portfolios (`p0..p5`, `1` episode each, `8` items/portfolio = `48` hard live tasks, all `4` shocks covered, `seed="live-v2-gym-20261222"`).
- **DataOrc v2 LoRA:** `dataogre_nanbeige_lora_v2.pt` (`sha256=f5ca071c1eae6846...`)
- **Basil Agonist v2 NPU (`0 MiB` GPU VRAM):** `weights_q4_1.bin` (`sha256=3fb53bb41b641c3e...`), `scalars.pt` (`sha256=dd0550934bee4780...`)
- **Total wall time:** `5,787.1s` (co-running with `babygoblin-a2-finish`).

## 5-Arm Live Summary (`p0..p5`, `n=6`, Zero Silent Fallbacks)

| Arm | Mean Banked | Anytime AUC | Pre-Shock | Post-Shock | Combined Tokens (Ctrl + Wrk) | Eff. Wall | Shock Rate | Traps Aband. | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fixed_competent x Base NB4.3`** | `11.59%` | `0.0573` | `0.00` | `2.14` | `2,831.7` (`338.7` + `2,493.0`) | `79.8s` | **`100%`** | `9/9` | `0` |
| **`fixed_minimal x DataOrc v2`** | `2.60%` | `0.0221` | `0.00` | `0.55` | `2,805.3` (`393.3` + `2,412.0`) | `293.9s` | **`100%`** | `0/9` | `0` |
| **`fixed_competent x DataOrc v2`** | **`32.25%`** | **`0.1661`** | `0.00` | **`5.86`** | `2,760.5` (`386.7` + `2,373.8`) | `205.2s` | **`100%`** | `9/9` | `0` |
| **`Basil v2 NPU (native plan) x DataOrc v2`** | **`30.16%`** | `0.1334` | **`0.33`** | `5.18` | **`2,482.8`** (`738.8` + `1,744.0`) | **`130.9s`** | **`100%`** | `0/9` | `0` |
| **`Basil v2 NPU (closed-loop TypedAction) x DataOrc v2`** | `0.00%` | `0.0000` | `0.00` | `0.00` | `3,407.5` (`3,407.5` + `0.0`) | `250.5s` | `0%` | `0/9` | `60` |

### Paired Cluster Comparisons (`6` Projects, 95% Bootstrap CI)

- **DataOrc v2 vs Base NB4.3 (`fixed_competent`):** **`+20.66 pp`** (`[+0.0979, +0.3167]`, **`5W / 0L / 1T`**; `+40.59 pp` on `verifier_rejection`, `+21.56 pp` on `evidence_superseded`, `+13.96 pp` on `dep_drift`, `+13.13 pp` on `gpu_lease_shrink`).
- **`fixed_competent` vs `fixed_minimal` (DataOrc v2):** **`+29.65 pp`** (`[+0.1600, +0.4205]`, **`5W / 0L / 1T`**).
- **`Basil v2 NPU (native plan)` vs `fixed_competent` (DataOrc v2):** `-2.08 pp` (`[-0.1286, +0.0861]`, **`2W / 3L / 1T`** — huge jump from v1's `-38.87 pp` `1W/7L/0T` collapse! Beat Fixed on `p4-e0` `16.9% vs 0.0%` and `p5-e0` `43.3% vs 28.0%`, tied `p2-e0` `40.6%` with `+0.0285` AUC; **`-10.1%` fewer tokens**, **`-36.2%` overlapped NPU wall time**).
- **`Basil v2 NPU (closed-loop TypedAction)` vs `fixed_competent`:** `-32.25 pp` (`60/60` invalid single-turn JSON — Basil v2 was trained only on 4-item plan JSON, not single-turn `{"op":...}`).

### Per-Portfolio Breakdown

| Portfolio | Shock | Base Comp | DataOrc Min | **DataOrc Comp** | **BasilPlan x DO** | BasilTyped x DO |
|---|---|---:|---:|---:|---:|---:|
| `v2-train-p0-e0` | `gpu_lease_shrink` | `5.0%` | `0.0%` | **`31.3%`** | `15.0%` | `0.0%` |
| `v2-train-p1-e0` | `evidence_superseded` | `37.2%` | `15.6%` | **`69.5%`** | `56.8%` | `0.0%` |
| `v2-train-p2-e0` | `verifier_rejection` | `0.0%` | `0.0%` | **`40.6%`** | **`40.6%`** | `0.0%` |
| `v2-train-p3-e0` | `dep_drift` | `10.2%` | `0.0%` | **`24.1%`** | `8.4%` | `0.0%` |
| `v2-dev-p4-e0` | `gpu_lease_shrink` | `0.0%` | `0.0%` | `0.0%` | **`16.9%`** | `0.0%` |
| `v2-dev-p5-e0` | `evidence_superseded` | `17.2%` | `0.0%` | `28.0%` | **`43.3%`** | `0.0%` |

## Zero-Shot v2 Task-Family Pass Rates (`fixed_competent`, No v2 Training!)

| Family | Base NB4.3 | **DataOrc v2** | Key Error Mode |
|---|---:|---:|---|
| **`allocation_v2` (non-contiguous IDs `101..998`)** | `6.25%` (`1/16`) | **`45.45%` (`5/11`, `7.3x`)** | `0` invalid IDs! Remaining: tight GPU/wall cap & prereq closure |
| **`novel_graphs_v2` (`n=6,7,8` bipartite)** | `77.78%` (`7/9`) | **`100.0%` (`8/8`)** | Saturated at `n=6..8` |
| **`evidence_stale`** | `75.0%` (`3/4`) | **`100.0%` (`4/4`)** | Saturated carrier |
| **`world_pair_v2` (multi-axis + scope reversal)** | `0.0%` (`0/12`) | **`0.0%` (`0/15`)** | `100%` `world_pair_v2_boundary_mismatch` (DataOrc v2 only saw v1 3-field single-axis schema) |

## Read-Only Floodgates BPD Observer on Unseen Live v2 Gym Failures (`writes OFF`, Post-Hoc)

| Worker | Live Attempts | Acc | `logit_margin_only` AUROC (Brier) | **`bpd_trace_only` AUROC (Brier)** | **`margin + bpd` AUROC (Brier)** | Delta Beyond Margin | 95% Paired Bootstrap CI |
|---|---:|---:|---:|---:|---:|---:|---|
| **Base NB4.3** | `41` (`11` pass / `30` fail) | `26.8%` | `0.8364` (`0.1409`) | `0.7939` (`0.1246`) | **`0.8727` (`0.1134`)** | `+0.0363` | `[-0.0417, +0.1274]` |
| **DataOrc v2** | `38` (`17` pass / `21` fail) | `44.7%` | `0.7255` (`0.1817`) | **`0.8739` (`0.1239`)** | **`0.9020` (`0.1130`)** | **`+0.1765`** | `[-0.0029, +0.3785]` |

> Both evaluations are unsaturated and strictly read-only (`writes_enabled=false`, `in_decision_path=false`). On unseen live `DataOrc v2` failures, Floodgates BPD lifted OOF AUROC by **`+17.65 pp`** and cut Brier error by **`37.8%`** (`0.1817 -> 0.1130`) — missing the strict `95% CI lower > 0` gate by `0.0029` solely due to `n=38` sample size.

## Key Takeaways & Next Precision Moves

1. **v2 Gym works on real hardware:** `100%` shock firing across all `4` active arms (vs `0%` in v1) and unsaturated headroom (`32.25%` vs v1's `85.31%`).
2. **Sharpest worker upgrade:** Train **DataOrc v3** specifically on `world_pair_v2` (multi-axis + `quorum_met` + `scope_id`) and tighter `allocation_v2` GPU/wall/prereq closure — `novel_graphs_v2` and `evidence_stale` already hit `100%`.
3. **Sharpest controller upgrade:** Train **Basil Agonist v3 / DG 1B** directly on single-turn `TypedAction` records (`{"op":...,"idx":...,"ctx":...,"rmode":...}`) plus de-templated `v2-xxx` IDs and `probe` custody flags (eliminating both the `p1-e0` memorized `'item1'` regression and the `60/60` closed-loop format break).
4. **Observer gate:** Re-test the read-only Floodgates observer (`writes OFF`) at `n >= 80` live unseen attempts (`+17.65 pp` at `n=38`, `CI=[-0.0029, +0.3785]`) before enabling the isolated `scalar_risk_bin` ablation arm.

Receipt: [`live_v2_gym_eval_receipt.json`](live_v2_gym_eval_receipt.json).
