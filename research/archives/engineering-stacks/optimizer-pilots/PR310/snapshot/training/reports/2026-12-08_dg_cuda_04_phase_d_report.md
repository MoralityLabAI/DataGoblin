# DG-CUDA-04 Phase D Report: Matched 1M-Position Real-Data Continuation Pilot on RTX 5080

- **Date:** 2026-12-08
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (`sm_120`, 16 GiB VRAM), 48 GiB physical RAM, 40 GiB Windows pagefile (`89.2 GiB` commit limit)
- **Branch / PR:** `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Prerequisite:** DG-CUDA-04 Phases A–C `PASS` (`5eb72c32509581be01861b6a423db2abf039343a`)
- **Driver:** `training/aleph_next/muon01/real_data_continuation.py` (`--phase pilot_1m --groups 4 --dev-positions-per-lane 262144`)
- **Resource Wrapper:** `vramorama` (`--vram 12.5G --min-avail-commit-gib 32 --settle 120 --strict-fifo`) + independent Windows Job Object watchdog
- **Runtime Caps:** `12.5 GiB` CUDA allocator cap, `1.5 GiB` host physical/commit reserve
- **Colab CUs Consumed:** `0`
- **Production Pointer Promoted:** `false` (canonical checkpoint and `LATEST.json` untouched)
- **Floodgates Extraction During Training:** `disabled`
- **Overall Verdict:** **`PASS`** (all 3 matched 1M-position arms completed with identical corpus digests and identical `dev_before` baseline; `muon_zero` outperformed both matched controls on frozen dev NLL and post-migration training loss)

---

## 1. Experimental Setup & Matched Controls

All three arms started from the exact same isolated, SHA-256-verified `400M` native TPU AdamW `v1` parent checkpoint (`step = 1528`, `absolute_positions = 400,000,000`, `manifest_sha256 = dd1ea607548f1b73e2666e8828323dc0b841408701eaa5825481848f1f7ee79e`) and executed the exact same 4 admitted groups (`1,048,576` nonpadding positions, `lr = 2.5e-4`, registered stage transition into `400M -> 450.07M` `shard_01`, `index_sha256 = 1e4d69aafb4c66f5a3231942d81fd20c5bcd7bd018a57cad8d6fdc3609c43cd8`, `replay_sha256 = ef6576fdbeab2d889eb1cbb0f36549f56c1d7232592a88b35419a9f00f85967e`):

1. **`muon_zero` (Primary Candidate):** `--arm muon --migration-policy zero` (zero-initialized Muon momentum on `98` hidden matrices / `898.6M` params; inherited AdamW `m`/`v` and `adamw_step = 1528` on `30` embedding/norm tensors / `100.7M` params; saved scratch `v2` checkpoint `aece13b37b130cf7e79f92efdf23455b839c4edc7697f84fe0c078660f0561a6`).
2. **`adamw_control` (Matched AdamW Control):** `--arm adamw --migration-policy zero` (all `128` tensors / `999.4M` params continued with inherited AdamW `m`/`v` and `adamw_step = 1528`).
3. **`muon_mapped_m` (Matched Mapped-Momentum Muon Control):** `--arm muon --migration-policy adamw_first_moment` (Muon momentum initialized from inherited AdamW first moment `m` without bias-correction rescaling).

### Frozen Development Panel & Cross-Hardware Baseline Verification
- **Panel:** `dev_panel_gold` (`dev_index_sha256 = 727c93abc865f5e53194654253763479c4bb6179eb8e2c9e29017384c9f10da7`), 4 lanes × `128` packs (`262,144` positions/lane) = `1,048,576` total dev positions (`1,047,927` valid labels).
- **Exact Cross-Arm Baseline Match:** All three fresh processes independently produced bit-identical `dev_before` overall NLL = **`2.5869170984970644`** nats (and identical Group 1 pre-update loss = `3.1942085152846578`).
- **Cross-Hardware TPU v5e-1 vs RTX 5080 Agreement:** The canonical TPU v5e-1 evaluation of this exact 400M checkpoint on `dev_panel_gold` recorded `2.586933` nats (`open_swe 1.740460`, `openthoughts3 2.249520`, `research_taste 3.314562`, `teichai_frontier 3.043439`). The RTX 5080 BF16 evaluation (`2.586917` nats) agrees to **`1.6e-5` nats (`6.1e-6` relative)** across `1,047,927` labels.

---

## 2. Frozen Development Panel Results (Before vs After 1,048,576 Positions)

| Arm | `dev_before` (nats) | `dev_after` (nats) | **Overall Δ (nats)** | `open_swe` Δ | `openthoughts3` Δ | `research_taste` Δ | `teichai_frontier` Δ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`muon_zero`** | `2.586917` | **`2.573065`** | **`-0.013852`** | **`-0.006874`** | **`-0.023592`** | **`-0.010120`** | **`-0.014823`** |
| **`muon_mapped_m`** | `2.586917` | `2.583836` | `-0.003082` | `+0.005580` | `-0.016027` | `+0.002908` | `-0.004787` |
| **`adamw_control`** | `2.586917` | `2.632772` | `+0.045855` | `+0.044642` | `+0.027557` | `+0.058095` | `+0.053129` |

### Per-Lane `dev_after` NLL Detail

| Lane (`262,144` pos) | Baseline (`400M`) | `muon_zero` | `muon_mapped_m` | `adamw_control` |
| --- | --- | --- | --- | --- |
| `open_swe_resolved` | `1.740459` | **`1.733584`** | `1.746039` | `1.785101` |
| `openthoughts3_gold` | `2.249500` | **`2.225908`** | `2.233473` | `2.277057` |
| `research_taste_gold` | `3.314556` | **`3.304436`** | `3.317464` | `3.372650` |
| `teichai_frontier_gold` | `3.043405` | **`3.028581`** | `3.038618` | `3.096534` |
| **Overall (`1,047,927` labels)** | **`2.586917`** | **`2.573065`** | **`2.583836`** | **`2.632772`** |

---

## 3. Matched Training Trajectory (`400,000,000 -> 401,048,576` Positions)

All three arms verified identical `group_sha256` across all 4 groups (`21e4f586...`, `b3a8f22f...`, `534a7189...`, `7f029066...`) and identical final cursor digest (`6dc73b2c301d911ba0c85abf451e2bcad017fa8feb1c745e1fbe8b1a9d3609fa`).

| Group (`262,144` pos) | `muon_zero` Loss / GradNorm | `muon_mapped_m` Loss / GradNorm | `adamw_control` Loss / GradNorm |
| --- | --- | --- | --- |
| Group 1 (`step 1529`) | `3.194209` / `0.7745` | `3.194209` / `0.7745` | `3.194209` / `0.7745` |
| Group 2 (`step 1530`) | **`3.210986`** / `0.5129` | `3.237034` / `0.5486` | `3.225554` / `1.2176` |
| Group 3 (`step 1531`) | **`3.146014`** / `0.4317` | `3.182067` / `0.4472` | `3.163951` / `0.9820` |
| Group 4 (`step 1532`) | **`2.959302`** / `0.4509` | `2.991337` / `0.4685` | `2.968565` / `1.0432` |

### Resource & Systems Comparison

| Metric | `muon_zero` | `muon_mapped_m` | `adamw_control` |
| --- | --- | --- | --- |
| Host Optimizer Payload | `8.40 GB` (`4.40 GB` opt) | `8.40 GB` (`4.40 GB` opt) | `11.99 GB` (`7.99 GB` opt) |
| Peak Host RSS | `11.47 GiB` (`12,027,192 KiB`) | `11.47 GiB` (`12,028,284 KiB`) | `14.82 GiB` (`15,539,280 KiB`) |
| Peak CUDA Reserved | `8.77 GiB` (`9,416,212,480 B`) | `8.77 GiB` (`9,416,212,480 B`) | `8.77 GiB` (`9,416,212,480 B`) |
| Unthrottled Throughput (`pos/s`) | `2,310 – 2,391` | `1,718 – 1,948` | `1,738 – 1,830` |
| Optimizer Step Time (`s`) | `5.94 – 6.15` | `7.04 – 17.60` | `14.49 – 31.78` |
| Scratch `v2` Checkpoint | `v2_step_1532_02e726729061` (`aece13b37b13...`) | — | — |

---

## 4. Hardware Telemetry & Negative/Operational Findings Preserved

- **Telemetry (`1,283` 5-second samples across Phase D):**
  - GPU Temperature: `51.0 – 87.0 °C`
  - GPU Power Draw: `14.56 – 107.57 W`
  - GPU Graphics Clock: `180 – 1,500 MHz`
  - Peak VRAM (`nvidia-smi`): `9,228 MiB` (`9.01 GiB`, well under `12.5 GiB` cap)
  - Min Available Physical RAM: `9.45 GiB` (`>= 1.5 GiB` reserve)
  - Min Available Windows Commit: `27.06 GiB` (`>= 1.5 GiB` reserve; admitted `> 32 GiB`)
- **Preserved Operational Observation (Laptop Thermal/Power Clock Drops):**
  - During the initial uninterrupted 3-arm attempt, `adamw_control` hit the `2,400 s` wall cap during `dev_after` after the RTX 5080 Laptop temporarily dropped to `180–232 MHz` during Group 1 (`1,289 s` for Group 1 vs `110 s` unthrottled). Re-running `adamw_control` and `muon_mapped_m` with `--wall-seconds 3600` and a 60-second cool-down between arms completed both controls cleanly, though transient clock drops still occurred (`adamw_control` Groups 1 & 4 at `481` / `377 pos/s`; `muon_mapped_m` Group 2 at `323 pos/s`). Numerical outputs were completely unaffected (identical `dev_before` and Group 1 loss across all runs).

---

## 5. Interpretation & Scope of Claims

1. **Immediate Stage-Transition Advantage for `muon_zero`:** Across the first `1,048,576` positions of the `400M -> 450.07M` (`shard_01`) stage transition, **`muon_zero`** improved all 4 frozen `dev_panel_gold` lanes (`-0.013852` nats overall) and achieved the lowest training loss on Groups 2–4, outperforming matched `adamw_control` by **`-0.059707` nats** on `dev_panel_gold` and matched `muon_mapped_m` by **`-0.010771` nats**.
2. **Migration Policy Confirmed:** Zero-initializing Muon hidden-matrix momentum (`migration_policy = zero`) outperformed mapping AdamW's un-orthogonalized first moment (`adamw_first_moment`) on both dev NLL (`-0.013852` vs `-0.003082`) and post-migration training loss (`2.9593` vs `2.9913` at Group 4).
3. **Bounded Scope:** This pilot covers `4` groups (`1,048,576` positions) immediately after a registered stage transition where AdamW's inherited second-moment state incurs a short-horizon distribution-shift penalty (`+0.045855` nats). Longer-horizon (`>= 10M` positions) comparative claims between hybrid Muon and AdamW remain gated on multi-stage matched evidence.
4. **Next Gate:** Phase E (separate read-only Floodgates / BPD / VPD extraction on the verified `400M` parent and `v2_step_1532_02e726729061` scratch checkpoint) is ready when authorized.
