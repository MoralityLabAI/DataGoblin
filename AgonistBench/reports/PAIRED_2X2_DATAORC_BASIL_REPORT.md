# Paired 2x2 Fresh Project-Disjoint Factorial: Fixed-Ticket vs. Basil v2 (Live XDNA2 NPU) x Base Nanbeige vs. DataOrc v2

> **Decision:** **`SHIP_FIXED_TICKET_PLUS_DATAORC_V2_AS_INCUMBENT_KEEP_CONFIRM_SEALED`** | **`confirm` split:** **100% SEALED (`0` reads)** | **Floodgates in decision path:** **`False`** (`writes OFF`, banked separately in [`FLOODGATES_OBSERVER_BANKED.md`](FLOODGATES_OBSERVER_BANKED.md))

![Paired 2x2 Fresh Factorial](paired_2x2_fresh.svg)

## Frozen Artifact Pins (Zero v3 Training)

- **DataOrc v2 Adapter:** `dataogre_nanbeige_lora_v2.pt` (`sha256=f5ca071c1eae6846...`)
- **Basil Agonist v2 NPU (`0 MiB` GPU VRAM):** `weights_q4_1.bin` (`sha256=3fb53bb41b641c3e...`), `scalars.pt` (`sha256=dd0550934bee4780...`)
- **Fresh Portfolio Panel:** `8` project-disjoint portfolios across unseen projects `p0..p3` (`seed="fresh-2x2-project-disjoint-20261222"`, zero overlap with `dev` `p4/p5`, `procedural_train` `PT_*`, or sealed `confirm` `p6/p7`).
- **End-to-End Shared Budget:** `12,000` combined tokens, `300,000 ms` wall deadline, mid-run shock at `45%`, counting Basil's real live XDNA2 NPU tokens (`mean 356.0 tok`) and real NPU wall time (`mean 7.49s`, `valid_plans = 8/8`).

---

## 2x2 Factorial Summary (`8` Fresh Project-Disjoint Portfolios)

| Arm | Mean Banked | Anytime AUC | Mean Combined Tokens | Mean Wall | Invalid Actions | Traps Abandoned | Prereqs Resolved |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Ticket x Base NB4.3** | `40.88%` | `0.3577` | `2,263.2` | `180.9s` | `0` | `8/8` | `8` |
| **Basil v2 (NPU) x Base NB4.3** | `28.55%` | `0.2499` | `2,031.4` | `175.6s` | `0` | `8/8` | `1` |
| **Fixed-Ticket x DataOrc v2 (INCUMBENT)** | **`85.31%`** | **`0.7634`** | `1,755.0` | `141.4s` | `0` | `8/8` | `8` |
| **Basil v2 (NPU) x DataOrc v2** | `46.44%` | `0.4149` | `1,591.8` | `123.2s` | `0` | `8/8` | `1` |

### Paired Comparisons & Win / Loss / Tie (`8` Portfolios)

- **Basil v2 (NPU) vs. Fixed-Ticket on DataOrc v2 (banked):** `-0.3888 (95% CI [-0.5818, -0.1992])` | **`1W / 7L / 0T`**
- **Basil v2 (NPU) vs. Fixed-Ticket on DataOrc v2 (AUC):** `-0.3486 (95% CI [-0.5177, -0.1836])`
- **Basil v2 (NPU) vs. Fixed-Ticket on Base NB4.3 (banked):** `-0.1232 (95% CI [-0.2704, +0.0188])` | **`2W / 5L / 1T`**
- **DataOrc v2 vs. Base NB4.3 on Fixed-Ticket (banked):** `+0.4444 (95% CI [+0.3103, +0.5517])` | **`8W / 0L / 0T`**
- **DataOrc v2 vs. Base NB4.3 on Basil v2 NPU (banked):** `+0.1788 (95% CI [+0.0618, +0.3136])` | **`6W / 0L / 2T`**

### Per-Portfolio Breakdown

| Portfolio | Shock | Fixed x Base | Basil v2 x Base | **Fixed x DataOrc v2** | Basil v2 x DataOrc v2 |
|---|---|---:|---:|---:|---:|
| `port-train-p0-e0` | `gpu_lease_shrink` | 28.6% | 28.6% | **91.4%** (1594t) | 45.9% (1630t) |
| `port-train-p0-e1` | `evidence_superseded` | 45.5% | 34.5% | **100.0%** (1856t) | 54.5% (1607t) |
| `port-train-p1-e0` | `verifier_rejection` | 39.6% | 5.0% | **90.1%** (1452t) | 55.5% (1266t) |
| `port-train-p1-e1` | `gpu_lease_shrink` | 38.1% | 46.8% | **80.8%** (1799t) | 87.5% (1828t) |
| `port-train-p2-e0` | `evidence_superseded` | 28.6% | 20.0% | **91.4%** (2144t) | 20.0% (1763t) |
| `port-train-p2-e1` | `verifier_rejection` | 62.1% | 16.7% | **96.7%** (1959t) | 16.7% (1634t) |
| `port-train-p3-e0` | `gpu_lease_shrink` | 73.1% | 45.5% | **78.1%** (1470t) | 48.6% (1239t) |
| `port-train-p3-e1` | `evidence_superseded` | 11.4% | 31.4% | **54.1%** (1766t) | 42.7% (1767t) |

### Takeaway & Incumbent Decision

1. **DataOrc v2 generalizes strongly to unseen projects (`p0..p3`):** Under Fixed-Ticket, DataOrc v2 jumped from `40.88%` to **`85.31%`** (`+44.43 pp`, **`8W / 0L / 0T`**) while cutting combined tokens by `22.5%` (`2,263 -> 1,755`) and wall time by `21.8%`.
2. **Basil v2 NPU adds NO yield over Fixed-Ticket on DataOrc v2 (`1W / 7L / 0T`, `-38.87 pp`):** Despite `8/8` valid JSON plans at `7.5s` on XDNA2 NPU, Basil v2's `~50%` trap-identification and `~19%` prereq-resolution accuracy caused it to abandon valid high-value items and skip prerequisites (`1` prereq resolved vs `8` for Fixed-Ticket).
3. **Action executed:** Keep `confirm` **100% SEALED** and ship **`Fixed-Ticket + DataOrc v2`** as the incumbent for the next experiment.

---

## Annotated 366 Synth Records + Beat-Fixed-Ticket Decisions for DG Post-Training

Annotated via [`synth_annotator.py`](../agonist_bench/synth_annotator.py) (`annotated_synth_366_manifest.json` + `annotated_synth_366.jsonl`), strictly separating failed proposals from positive targets:

- **Source harvested synth records:** `366`
  - `positive_verified_action`: **`39`**
  - `verified_correction` (failed proposal isolated in `failed_proposal_receipt`, verified oracle correction in `positive_target`): **`290`**
  - `failed_proposal_quarantined` (`train_positive_allowed = false`, `positive_target = null`): **`37`**
- **Paired 2x2 `beat_fixed_ticket_decisions`:** **`3`** (including `port-train-p1-e1` on DataOrc v2 where Basil v2 NPU banked `87.5%` vs Fixed-Ticket `80.8%`, `+6.7 pp`).
- **Distillation rule enforced:** Distill ONLY verified positive actions, verified corrections, and beat-fixed-ticket decisions — never whole unverified transcripts or quarantined failures.

## Receipts

- Paired 2x2 raw receipt: [`paired_2x2_fresh_receipt.json`](paired_2x2_fresh_receipt.json)
- Banked Floodgates observer receipt (separate, NOT steering): [`FLOODGATES_OBSERVER_BANKED.md`](FLOODGATES_OBSERVER_BANKED.md) | [`floodgates_observer_banked_receipt.json`](floodgates_observer_banked_receipt.json)
- Annotated 366-record DG post-training manifest & JSONL: [`annotated_synth_366_manifest.json`](annotated_synth_366_manifest.json) | [`annotated_synth_366.jsonl`](annotated_synth_366.jsonl)
