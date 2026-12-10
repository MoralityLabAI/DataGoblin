# DG-MUON-TOURNAMENT-01 Report: 4-Arm Matched Production Qualification on RTX 5080 (2.66B -> shard_19)

- **Date:** 2026-12-08
- **Repository / Branch / PR:** `MoralityLabAI/DataGoblin` — `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Pinned Protocol:** `training/aleph_next/muon01/DG_MUON_TOURNAMENT_01.md` (`6a9bca99a6f930ebe26ad4adc86fcdb71679eab3`)
- **Colab TPU `V5E1` Status:** `HOLD_ALLOCATION_TIMEOUT` (`0.00 CU` billed, `151.96 CU` remaining, `V5E1` pool returned `503 Service Unavailable`)
- **Local RTX 5080 CUDA Status:** **`PASS` (All 4 Matched Arms Completed, 0 Colab CUs, Zero Throttling)**
- **Production Pointer Promoted:** `false` (canonical checkpoint untouched; post-training tracks kept separate)

---

## 1. Pinned Production Inputs & Zero-CU Verification

- **Parent `v1` Checkpoint:** `AlephFunk/aleph-10b-stage-100m-checkpoints@38f5d6228c84eca4c6c533ad239ac5478b71a42c` -> `runs/stage_neon3110m_tpu_v5e1/shard_18/group_10159_47197f52e40d` (`step = 10159`, `absolute_positions = 2,662,564,864`, `manifest_sha256 = 223ae9b5936016a1b62e2fdba13409598f59e18d52917601ec27d6ac0e68250d`, `128/128` shards + `state.pt` verified locally).
- **Next Admitted Corpus (`shard_19`, Registered Stage Transition):** `AlephFunk/aleph-neon-3110m-v1@143f7ed6b9bbdbb3d4040c170c3f02487a478110` (`index_sha256 = 672ccbbee5ed06abc55092cbd2e23ef3c67f1557b6876415d55dfd4611725fcc`, `replay_sha256 = aaa21705f3485880555a41ea6228f7d2a24155a19c98fd5673b78af8c650f3a1`, `stage_start = 2,662,564,864`).
- **Frozen Gold Dev Retention Panel:** `dev_panel_gold` (`dev_index_sha256 = 727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`, `65,536` positions/lane × 4 lanes = `262,144` dev positions / `261,991` labels before & after each arm).
- **Zero-CU Tests:** `ruff check .` PASS; `58/58` `muon01` tests PASS; `6/6` `tests/unit/test_aleph_continuation10b.py` PASS.

---

## 2. Local RTX 5080 CUDA 4-Arm Matched Tournament (`2,662,564,864 -> 2,663,613,440` Positions)

Executed under VRAMorama lease `f134389d` (`--vram 12.5G --min-avail-commit-gib 32 --settle 120 --strict-fifo`, `1.5 GiB` host reserve, 60-second cool-down between arms). All 4 fresh processes verified identical `group_sha256` across all 4 groups (`e79bc616...`, `60af2524...`, `571172bb...`, `61ab9a09...`), identical final cursor (`f2faf0ba...`), identical `lr = 2.5e-4`, and bit-identical `dev_before = 2.58598682` nats.

### Held-Out `dev_panel_gold` Retention & Improvement (`262,144` Dev Positions)

| Arm | `dev_before` | `dev_after` | **Overall Δ (nats)** | Δ vs AdamW | `open_swe` Δ | `openthoughts3` Δ | `research_taste` Δ | `teichai_frontier` Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A: `adamw`** | `2.585987` | `2.575836` | `-0.010151` | `0.000000` | `-0.010559` | `-0.004720` | `-0.013431` | `-0.011894` |
| **B: `muon/vanilla`** | `2.585987` | `2.569958` | **`-0.016029`** | `-0.005878` | `-0.012820` | `-0.012811` | `-0.021568` | `-0.016919` |
| **C: `muon/prime_v012`** | `2.585987` | `2.569000` | **`-0.016987`** | **`-0.006836`** | `-0.013534` | **`-0.013389`** | `-0.022985` | `-0.018042` |
| **D: `muon/prime_fp32norm_bf16`** | `2.585987` | **`2.568976`** | **`-0.017011`** | **`-0.006860`** | **`-0.013553`** | `-0.013387` | **`-0.023010`** | **`-0.018093`** |

### Matched Training Loss Trajectory, Timing, & Memory

| Arm | Group 1 -> 2 -> 3 -> 4 Loss | Throughput (`pos/s`) | Optimizer (`s`) | NS Roundtrip (`s`) | Peak RSS | Peak VRAM Res. | Wall (`s`) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| **A: `adamw`** | `2.3743 -> 2.2179 -> 2.2312 -> 2.2143` | `2,323 – 2,386` | `5.46 – 6.96` | `0.00` | `15.03 GiB` | `8.77 GiB` | `555.7` |
| **B: `muon/vanilla`** | `2.3743 -> 2.2135 -> 2.2227 -> 2.2092` | `2,241 – 2,344` | `6.11 – 6.57` | `1.53 – 1.56` | **`11.68 GiB`** | `8.77 GiB` | `561.4` |
| **C: `muon/prime_v012`** | **`2.3743 -> 2.2132 -> 2.2219 -> 2.2079`** | `2,221 – 2,320` | `6.08 – 6.57` | `1.62 – 1.68` | **`11.68 GiB`** | `8.77 GiB` | `562.7` |
| **D: `muon/prime_fp32norm_bf16`** | `2.3743 -> 2.2133 -> 2.2219 -> 2.2079` | `2,247 – 2,317` | `6.24 – 6.99` | `1.92 – 2.04` | **`11.68 GiB`** | `8.77 GiB` | `564.7` |

- **Hardware Telemetry (`475` 5-second samples):** GPU temp `52.0 – 87.0 °C`, power `14.61 – 120.48 W`, clock `180 – 1,500 MHz`, peak VRAM `9,228 MiB` (`9.01 GiB` vs `12.5 GiB` cap), min available physical RAM `10.86 GiB`, min available Windows commit `28.80 GiB` (zero throttling, zero OOMs).

---

## 3. Colab TPU `V5E1` Status (Preserved Negative Allocation Receipt)

- Prior to local RTX 5080 execution, `colab new --tpu V5E1 -s dg-muon-tournament-01` (`2026-12-08T13:27:49Z -> 13:30:52Z`) timed out after `180.0 s` (`HTTP 503 Service Unavailable`, `Active assignments: 0`, balance unchanged `151.96 CU -> 151.96 CU`, `0.00 CU` billed).

---

## 4. Decision & Next Gate

1. **Clear Provisional Tournament Winner (`arm_c_prime_v012`):** On the actual `2.66B` production checkpoint (`group_10159` -> `shard_19`), where inherited AdamW itself improved cleanly (`-0.010151` nats across all 4 lanes), all three Muon variants outperformed AdamW by **+58% to +68% more held-out NLL reduction** while saving **`3.35 GiB` host RSS** at virtually identical wall time (`562.7 s` vs `555.7 s`).
2. **Prime-RL v0.12.0 (`arm_c_prime_v012`) vs Vanilla Muon (`arm_b_muon_vanilla`):** `prime_v012` beat `vanilla` on overall dev NLL (`-0.016987` vs `-0.016029`, `-0.000958` nats), on **all 4 dev lanes**, and on **all 3 post-update training groups** (`2.2132 / 2.2219 / 2.2079` vs `2.2135 / 2.2227 / 2.2092`) with only `+0.2%` wall overhead (`562.7 s` vs `561.4 s`).
3. **FP32-Normalized Prime (`arm_d_prime_fp32norm_bf16`):** Effectively tied with `prime_v012` (`-0.017011` vs `-0.016987`, `-0.000024` nats) at slightly higher NS roundtrip cost (`1.92–2.04 s` vs `1.62–1.68 s`), confirming **`prime_v012`** as the primary challenger.
4. **Next Gate:** Complete native Colab TPU `v5e-1` 2-CU smoke + `compare_tpu_v2.py` when `V5E1` capacity returns, and advance `prime_v012` (vs `adamw` / `vanilla`) to a bounded 10M-position confirmation before any production switch.
