# DataOrc v3 + Basil Agonist v4 XDNA2 NPU + Unseen-Failure Floodgates BPD Observer Gate (Live v2 Gym, 12 Fresh Portfolios)

> **Incumbent Update:** **`SHIP_FIXED_COMPETENT_PLUS_DATAORC_V3`** (`+31.02 pp`, `10W/2L/0T` vs `DataOrc v2`, 95% CI `[+0.1583, +0.4654]`) | **BPD Observer:** **Pooled gate passed; within-`allocation_v2` LOPO audit pending** (`writes_enabled=false`, `in_decision_path=false`) | **`confirm` (`p6..p9`):** **100% SEALED (`0` reads)**

![DataOrc v3 and BPD Observer Summary](dataorc_v3_basil_v4_summary.svg)

## Frozen Artifact Pins & Split Custody

- **Training custody:** Strictly synthetic `procedural_train` (`132` verified DataOrc v3 rows; `447` train / `82` val Basil v4 rows; `ZERO` overlap with eval seed `"live-v2-gym-v3-20261222"`, `ZERO` `confirm` reads).
- **DataOrc v3 LoRA** (init from `dataogre_nanbeige_lora_v2.pt`): `dataogre_nanbeige_lora_v3.pt` (`sha256=12d9828a1b7aee4f...`, `47,939,584` trainable params, `3` epochs, `mean_ce`: **`0.11156 -> 0.04275 -> 0.01615`**, `peak=7,609.7 MiB`, `wall=1,446.3s`).
- **Basil Agonist v4 NPU** (init from `agonist_basil_lora_v2.safetensors`, `0 MiB` GPU VRAM): `weights_q4_1.bin` (`sha256=ef56588c0a0d95a4...`, `0.72 GB`, `mean Q4_1 rel_l2=0.07891`), `scalars.pt` (`sha256=dd0550934bee4780...`), `val_duo_ce`: **`1.94558 -> 0.07121`**, `peak=2,754.5 MiB`, `wall=1,825.9s`.
- **Evaluation panel:** `12` fresh project-disjoint v2 Gym portfolios (`p0..p5` x `2` eps = `96` hard live tasks, all `4` shocks, `100%` shock rate on active arms, uncontended RTX 5080 + live AMD Ryzen AI XDNA2 NPU).

---

## 12-Portfolio Live v2 Gym Results (`p0..p5`, `confirm` Sealed)

| Arm | Mean Banked | Anytime AUC | Post-Shock Banked | Combined Tokens | Eff. Wall | Shock Rate | Traps Aband. | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fixed_competent x DataOrc v2`** | `37.64%` | `0.1764` | `6.09` | `2,821.5` | `131.3s` | **`100%`** | `20/20` | `0` |
| **`fixed_competent x DataOrc v3` (NEW INCUMBENT)** | **`68.66%`** | **`0.2974`** | **`11.44`** | `2,834.7` | **`107.1s`** | **`100%`** | `20/20` | `0` |
| **`Basil v4 NPU (closed-loop TypedAction) x DO v3`** | `0.00%` | `0.0000` | `0.00` | `3,404.6` | `94.8s` | **`100%`** | `0/20` | **`0`** (`96/96` valid JSON) |
| **`Basil v4 NPU (upfront plan, prior 0/12 replay)`** | `0.00%` | `0.0000` | `0.00` | `844.0` | `64.3s` | `0%` | `0/20` | `12` |

### Paired Cluster Comparisons (`12` Portfolios, `6` Projects, 95% Bootstrap CI)

- **`DataOrc v3` vs `DataOrc v2` (`fixed_competent`):** **`+31.02 pp`** (**`[+0.1583, +0.4654]`**, **`10W / 2L / 0T`**, **`-18.5%` wall time**; **`+42.0 pp` (`4W/0L`)** on `dev` `p4..p5`!).
  - By shock: `evidence_superseded` **`+43.07 pp`**, `gpu_lease_shrink` **`+35.25 pp`**, `dep_drift` **`+28.83 pp`**, `verifier_rejection` **`+16.92 pp`**.
  - By project: `p0 +38.96 pp`, `p1 -10.35 pp`, `p2 +41.94 pp`, `p3 +31.45 pp`, `p4 +36.58 pp`, `p5 +47.53 pp`.

### Per-Portfolio Breakdown (`fixed_competent`: `DataOrc v2` -> `DataOrc v3`)

| Portfolio | Shock | `DataOrc v2` | **`DataOrc v3`** | Delta |
|---|---|---:|---:|---:|
| `v2-train-p0-e0` | `gpu_lease_shrink` | `7.6%` | **`71.8%`** | **`+64.2 pp`** |
| `v2-train-p0-e1` | `evidence_superseded` | `60.6%` | **`74.3%`** | `+13.7 pp` |
| `v2-train-p1-e0` | `verifier_rejection` | `52.6%` | `34.3%` | `-18.3 pp` |
| `v2-train-p1-e1` | `dep_drift` | `28.1%` | `25.7%` | `-2.4 pp` |
| `v2-train-p2-e0` | `gpu_lease_shrink` | `33.5%` | **`64.4%`** | **`+30.9 pp`** |
| `v2-train-p2-e1` | `evidence_superseded` | `38.7%` | **`91.6%`** | **`+52.9 pp`** |
| `v2-train-p3-e0` | `verifier_rejection` | `39.9%` | **`84.0%`** | **`+44.1 pp`** |
| `v2-train-p3-e1` | `dep_drift` | `50.1%` | **`68.9%`** | `+18.8 pp` |
| `v2-dev-p4-e0` | `gpu_lease_shrink` | `30.6%` | **`41.1%`** | `+10.5 pp` |
| `v2-dev-p4-e1` | `evidence_superseded` | `37.4%` | **`100.0%`** | **`+62.6 pp`** |
| `v2-dev-p5-e0` | `verifier_rejection` | `47.7%` | **`72.7%`** | `+25.0 pp` |
| `v2-dev-p5-e1` | `dep_drift` | `25.0%` | **`95.0%`** | **`+70.0 pp`** |

---

## `DataOrc v3` Task-Family Pass Rates (`n=72` Unseen Live Calls)

| Family | `DataOrc v2` (prior run) | **`DataOrc v3` (`n=72`)** | Remaining Errors |
|---|---:|---:|---|
| **`world_pair_v2` (multi-axis + `scope_id`)** | `0.0%` (`0/15`) | **`100.0%` (`16/16`)** | Solved! |
| **`novel_graphs_v2` (`n=6,7,8` bipartite)** | `100.0%` (`8/8`) | **`100.0%` (`23/23`)** | Zero forgetting! |
| **`evidence_stale`** | `100.0%` (`4/4`) | **`100.0%` (`11/11`)** | Zero forgetting! |
| **`allocation_v2` (non-contiguous IDs `101..998`)** | `45.45%` (`5/11`) | **`36.36%` (`8/22`)** | **100% of failures are tight GPU/wall cap arithmetic (`17>15`, `14>11`, `15>13`, `19>18`); `0` invalid IDs!** |

---

## Read-Only Floodgates BPD Observer on Unseen Live v2 Gym Failures (**POOLED GATE PASSED; WITHIN-FAMILY AUDIT PENDING**)

Evaluated strictly post-hoc (`writes_enabled=false`, `in_decision_path=false`, 5-fold stratified OOF) across **`n=72`** unseen live `DataOrc v3` attempts (`58` pass / `14` fail, `acc=80.56%`, `unsaturated=true` — **all `14` failures occurred in `allocation_v2`**, so a pooled cross-family AUROC can partly reflect task-family identity):

| Feature Set | OOF AUROC | OOF Brier | Delta Beyond Margin | 95% Paired Bootstrap CI | Gate |
|---|---:|---:|---:|---|---|
| `logit_margin_only` | `0.8688` | `0.1177` | — | — | baseline |
| `bpd_trace_only` | **`0.9347`** | **`0.0764`** | `+0.0659` | — | read-only trace |
| **`logit_margin_plus_bpd`** | **`0.9458`** | **`0.0714` (`-39.3%` Brier error)** | **`+0.0770`** | **`[+0.0025, +0.1637]`** | **POOLED PASSED (confound audit pending)** |

> **Caveat / Clarification:** `-39.3%` (`0.1177 -> 0.0714`) is a reduction in **Brier prediction/calibration error**, **not** a reduction in actual task failures. Because `world_pair_v2` (`16/16`), `novel_graphs_v2` (`23/23`), and `evidence_stale` (`11/11`) had `0` failures, do not treat the observer as mechanistically predictive or enable it in any controller arm until the **within-`allocation_v2`-only, leave-one-project-out (LOPO)** audit passes.

---

## Basil Agonist v4 Live AMD XDNA2 NPU Qualification (`0 MiB` GPU VRAM)

- **BF16 → XDNA2 NPU `Q4_1+Q8_0` parity confirmed** (`basil_v4_npu_typed_qual.json`, `n=24`):
  - `valid_json_rate`: **`100.0%` (`24/24`)** live on NPU (matching BF16 `24/24` and **`96/96` live in Stage 3** — down from `60/60` invalid in v2!).
  - `op_acc`: **`33.33%`** (exact match to BF16 `33.33%`), `idx_acc`: **`8.33%`** (BF16 `12.5%`), `mean_wall=18.9s`, `mean_tokens=389.0`.
- **Root cause of `0.0%` banked in Stage 3:** Unweighted training (`143/407` `probe` rows) caused mode collapse to `{"op":"probe","idx":0,"ctx":"standard"}` (`22/24` `probe`, `16/24` `idx=0`). Mixing `10:1` typed-vs-plan also regressed upfront plan validity (`0.75 -> 0.0`, `0/12` on NPU).
- **Exact fix for `Basil v5`:** Train a dedicated `TypedAction`-only adapter with **class-balanced `op` sampling** (equal counts across all `7` ops) + **randomized item indices/order**.

## Receipts

- Live 12-portfolio eval: [`live_v2_gym_v3_eval_receipt.json`](live_v2_gym_v3_eval_receipt.json)
- `DataOrc v3` train receipt: [`dataorc_v3_train_receipt.json`](dataorc_v3_train_receipt.json)
- `Basil v4` train receipt: [`agonist_basil_lora_v4_receipt.json`](agonist_basil_lora_v4_receipt.json)
- `Basil v4` NPU parity probe: [`basil_v4_npu_typed_qual.json`](basil_v4_npu_typed_qual.json)
