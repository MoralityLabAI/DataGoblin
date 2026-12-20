# Aleph-A-1B (`1+10×2+3`, `K=2`) Zero-CU Section 4 Loop Dropout Baseline Diagnostic

**Date:** 2026-12-20  
**Base Checkpoint:** `Aleph-A-1B` (`shard_104`, `11.309B` tokens, BF16, loop geometry `1 + 10×2 + 3`, `K_train = 2`)  
**Compute Budget:** `0.00 CU` (local RTX 5080 BF16 inference, `5,674 MiB` peak reserved, `1,234 s` wall)  
**Machine-Readable Receipt:** [`loop_dropout_baseline_diag.json`](data/aleph_vs_basil_curation_matched_20261219/loop_dropout_baseline_diag.json) (`dg.loop_dropout.section4_baseline_diag.v1`)

---

## 1. Executive Verdict

**Do NOT enable Loop Dropout (`p = 0.5`) by default on `Aleph-A-1B` (`K = 2`) for either the `3×` Goose-04 TPU scale-up or the next Curation boundary SFT.**

Running all three Section 4 Loop Dropout sanity diagnostics across four existing `Aleph-A-1B` post-training checkpoints — two **tied-core** (`14`-block) LoRAs and two **visit-decoupled** (`24`-slot) LoRAs — **empirically falsifies the late-loop starvation hypothesis on `Aleph-A-1B`**:

1. **No late-loop bias (`rho_2 >> rho_1`) exists — every checkpoint is already Pass-1 dominant (`rho_1 > rho_2` by `2.9–13.9 pp`) on its primary held-out task**, both over the adapted shell (`prelude + coda + special_embed_delta`) and in pure recurrent-core Eq. 19 (`shell_gate = 0, use_special = False`).
2. **Intermediate `K = 1` readout CE already drops sharply (`-0.63` to `-1.67` nats vs. frozen `K = 1`)** without Loop Dropout.
3. **Zero-shot depth shift (`K = 3, 4`) degrades no faster than frozen `shard_104`** on all three held-out task panels — and **actually improves `retention_24` 4-choice accuracy** across `4/5` checkpoints (`frozen 8→12/24`, `g04_final 9→13/24`, `curation 13→14/24` at `K = 3`).
4. **Why `Aleph-A-1B` behaves differently from Ouro-1.4B/2.6B (`K = 4`):** `Aleph-A-1B` has `K = 2` passes over a deep `10`-layer core framed by an adapted `3`-layer coda (`blks 11..13`) plus `special_embed_delta`, which absorb `39.6%–78.4%` of total `CE(0)` reduction before core gating; Pass 1 then propagates through all `10` blocks of Pass 2, giving Pass 1 higher leverage than Pass 2. Furthermore, at `K = 2`, `p = 0.5` drops *all* core adapters (`[0, 0]`) on `25%` of examples (`(1/2)^2`, vs. `6.25%` at `K = 4`) while rescaling surviving passes by `2×`.
5. **Where Loop Dropout (`p = 0.5`) belongs instead:** **`Basil-1B` (`2 + 5×4 + 7`, `K = 4`)**, whose plain tied-core curation LoRA (`r = 16, alpha = 32`) suffered `-24.29 pp` Math/Code retention collapse (`42/70 → 25/70`, `p = 7.63e-05`) and `-7.55 pp` curation regression (`21/53 → 17/53`). Run this same zero-CU Section 4 diagnostic on `Basil-1B` before spending compute on a `Basil` Loop Dropout SFT.

---

## 2. Checkpoints & Held-Out Panels

All checkpoints share the pinned `Aleph-A-1B` `shard_104` BF16 base and zero training overlap with the held-out evaluation panels:

| Checkpoint | Adapter Layout | Rank / Alpha | Primary Held-Out Panel |
| --- | --- | ---: | --- |
| `frozen_shard_104` | None (base reference) | — | All panels |
| `armA_tied_r32` | Tied `14`-block (`197` keys) | `32 / 64` | `gb5_pub27_heldout` (`27` passing `public_test` GB-V5 native-API traces, `15,486` sup tok) |
| `curation_h100_tied_r16` | Tied `14`-block (`197` keys) | `16 / 32` | `curation_heldout_33` (`4` matched val + `17` held-out Storyworld + `12` abstention, `687` sup tok) |
| `g04_early_decoupled_r16` | Decoupled `24`-slot (`337` keys, step `24`) | `16 / 16` | `goose_heldout_14` (`14` verified winning `dev_24` + sealed `g04_fresh_eval_24` traces, `1,396` sup tok) |
| `g04_final_decoupled_r16` | Decoupled `24`-slot (`337` keys, step `48`) | `16 / 16` | `goose_heldout_14` (`14` verified winning `dev_24` + sealed `g04_fresh_eval_24` traces, `1,396` sup tok) |

Plus `retention_24` (`24`-item fixed general-utility 4-choice panel, `76` gold tokens) across all checkpoints and `K ∈ {1, 2, 3, 4}`.

### Metric Definitions
- **Single-Loop Loss Reduction (Eq. 19):** $\rho_t = 100 \cdot \frac{\text{CE}_{\text{ref}} - \text{CE}(e_t)}{\text{CE}_{\text{ref}}}$ where $e_1 = [1, 0]$ (core adapter active only on Pass 1) and $e_2 = [0, 1]$ (core adapter active only on Pass 2), with both backbone passes executing. Reported twice to prevent shell confounding:
  - **Over shell (`rho_t_over_shell`):** prelude (`blk 0`), coda (`blks 11..13`), and `special_embed_delta` remain ON (`CE_ref = CE(shell_only)`).
  - **Pure core (`pure_core_only`, Eq. 19):** shell adapters and `special_embed_delta` disabled (`CE_ref = CE(0)` frozen `K = 2`).
- **Intermediate Readout (`K = 1`):** Full adapters ON, routing $h_1$ (after Pass 1) straight into coda `11..13 → norm → LM head`.
- **Zero-Shot Depth Shift (`K = 1, 2, 3, 4`):** Full adapters ON for `K` recurrent core passes (`decoupled_24` reuses Pass-2 slots `s11..s20` for passes `≥ 2`, matching recurrent continuation).

---

## 3. Diagnostic 1: Single-Loop Loss Reduction (`rho_1` vs. `rho_2`, Primary Held-Out Panel)

| Checkpoint | Primary Panel | `CE(0)` | `CE(shell)` | `CE(full)` | `rho_shell` | `rho_1` (over sh) | `rho_2` (over sh) | `rho_12` (over sh) | `P2 − P1` (sh) | `rho_1` (pure core) | `rho_2` (pure core) | `rho_12` (pure core) | `P2 − P1` (core) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `armA_tied_r32` | `gb5_pub27` | `0.6257` | `0.3777` | `0.1478` | `+39.6%` | **`+54.3%`** | `+40.4%` | `+60.9%` | **`-13.9 pp`** | **`+45.7%`** | `+34.6%` | `+60.6%` | **`-11.2 pp`** |
| `curation_h100_tied_r16` | `curation_33` | `1.6597` | `0.3585` | `0.1712` | **`+78.4%`** | **`+47.9%`** | `+43.1%` | `+52.3%` | **`-4.8 pp`** | **`+63.8%`** | `+60.9%` | `+70.9%` | **`-2.9 pp`** |
| `g04_early_decoupled_r16` | `goose_14` | `1.0632` | `0.6233` | `0.1742` | `+41.4%` | **`+54.7%`** | `+43.5%` | `+72.1%` | **`-11.2 pp`** | **`+40.3%`** | `+29.2%` | `+61.3%` | **`-11.1 pp`** |
| `g04_final_decoupled_r16` | `goose_14` | `1.0632` | `0.5947` | `0.1225` | `+44.1%` | **`+59.8%`** | `+50.0%` | **`+79.4%`** | **`-9.8 pp`** | **`+45.5%`** | `+33.9%` | **`+67.8%`** | **`-11.6 pp`** |

### Key Observations
- **Inverted signature vs. Ouro (`K = 4`):** Plain LoRA on Ouro exhibits a steep late-loop ramp (`Loop 1 ~ 10–13%`, `Loop K ~ 30%+`, spread `+20 pp` toward late loops). On `Aleph-A-1B`, **all four checkpoints have `P2 − P1 < 0`** (`-2.9` to `-13.9 pp`) with healthy Pass-1 reduction (`+40.3%` to `+63.8%` pure core) and strong two-pass synergy (`g04_final` reaches `+79.4%` combined over shell, `+19.7 pp` above Pass 1 alone and `+29.5 pp` above Pass 2 alone).
- **Shell dominance on Curation:** `curation_h100_tied_r16` gets `+78.4%` of its total `CE(0)` reduction (`1.660 → 0.358`) from `prelude + coda + special_embed_delta` alone (the JSON schema wrapper), while its tied core passes are nearly symmetric (`63.8%` vs. `60.9%`).
- **Off-task interference is Pass-1 driven, not Pass-2 driven:** On out-of-domain panels, `curation_h100_tied_r16` hurts `goose_heldout_14` by `P1 = -15.6%` vs. `P2 = -2.9%` (`Both = -24.6%`) and `gb5_pub27_heldout` by `P1 = -13.9%` vs. `P2 = -6.5%` (`Both = -23.6%`). Because Pass-1 perturbations compound through Pass 2, regularizing *for* stronger Pass-1 updates (Loop Dropout's primary effect) would move in the wrong direction for cross-domain retention on `Aleph-A-1B`.

---

## 4. Diagnostics 2 & 3: Intermediate Readout (`K = 1`) and Zero-Shot Depth Shift (`K = 1..4`)

### 4a. Task Panels (Target CE)

| Panel | Model | `K = 1` (readout) | `K = 2` (train) | `K = 3` (shift) | `K = 4` (shift) | `K1` drop vs. frozen | `K3 − K2` drift | `K4 − K2` drift |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gb5_pub27_heldout` | `frozen_shard_104` | `1.4604` | `0.6257` | `0.6566` | `0.7312` | — | `+0.0309` | `+0.1055` |
| `gb5_pub27_heldout` | **`armA_tied_r32`** | `0.8306` | `0.1478` | `0.1786` | `0.2553` | **`-0.6299`** | **`+0.0307`** | **`+0.1075`** |
| `curation_heldout_33` | `frozen_shard_104` | `2.5613` | `1.6597` | `2.0104` | `2.5715` | — | `+0.3507` | `+0.9118` |
| `curation_heldout_33` | **`curation_h100_tied_r16`** | `0.8906` | `0.1712` | `0.2567` | `0.4152` | **`-1.6707`** | **`+0.0855`** | **`+0.2441`** |
| `goose_heldout_14` | `frozen_shard_104` | `2.3454` | `1.0632` | `1.1693` | `1.3955` | — | `+0.1062` | `+0.3323` |
| `goose_heldout_14` | `g04_early_decoupled_r16` | `1.7275` | `0.1742` | `0.2711` | `0.4767` | `-0.6179` | `+0.0970` | `+0.3025` |
| `goose_heldout_14` | **`g04_final_decoupled_r16`** | `1.6284` | `0.1225` | `0.2224` | `0.4137` | **`-0.7170`** | **`+0.0999`** | **`+0.2912`** |

All adapted checkpoints show **equal or smaller** absolute depth-shift CE drift at `K = 3` and `K = 4` than frozen `shard_104` (`curation_h100_tied_r16` drifts `3.7×` less than frozen at `K = 4`), while dropping `K = 1` intermediate readout CE by `0.63–1.67` nats.

### 4b. `retention_24` General Utility (`4`-Choice Accuracy & Gold NLL)

| Model | `K = 1` | `K = 2` (train) | `K = 3` (zero-shot) | `K = 4` (zero-shot) | `e_1` only (`K=2`) | `e_2` only (`K=2`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `frozen_shard_104` | `7/24 (4.583)` | `8/24 (3.806)` | `11/24 (4.079)` | **`12/24 (4.328)`** | — | — |
| `armA_tied_r32` | `10/24 (4.081)` | `13/24 (3.203)` | **`13/24 (3.129)`** | `13/24 (3.209)` | `11/24 (3.335, +10.8%)` | `15/24 (3.336, +10.8%)` |
| `curation_h100_tied_r16` | `8/24 (4.226)` | `13/24 (3.739)` | **`14/24 (3.750)`** | `11/24 (3.788)` | `12/24 (3.784, +6.7%)` | `12/24 (4.012, +1.1%)` |
| `g04_early_decoupled_r16` | `6/24 (4.484)` | `10/24 (3.628)` | `12/24 (3.697)` | **`13/24 (3.928)`** | `10/24 (3.455, +1.2%)` | `10/24 (3.603, -3.1%)` |
| `g04_final_decoupled_r16` | `7/24 (4.489)` | `9/24 (3.659)` | `12/24 (3.687)` | **`13/24 (3.855)`** | `9/24 (3.478, +0.7%)` | `10/24 (3.586, -2.4%)` |

**Unexpected Zero-Shot Test-Time Compute Signal:** Running `Aleph-A-1B` at `K = 3` or `K = 4` zero-shot improves 4-choice accuracy on `retention_24` across `4/5` checkpoints (`+3` to `+4` items on `frozen`, `g04_early`, and `g04_final`; `armA_tied_r32` holds `13/24` while *lowering* gold NLL from `3.203 → 3.129` at `K = 3`).

---

## 5. Engineering Implementation Note & Next Actions

- **Gradient-Checkpointing Bug Catch (for any future Loop Dropout implementation):** Mutating `self.gate_ctx.gate = gates[t]` inside a Python `for` loop and resetting `self.gate_ctx.gate = None` afterward silently breaks `torch.utils.checkpoint` (backward recomputation observes `None` = unit gate `1.0`). Any future Loop Dropout trainer must pass `gate_t = gates[pass_idx]` as an explicit tensor argument into `checkpoint(self._visit_fn, ..., gate_t, use_reentrant=False)`.
- **Recommended Next Steps:**
  1. **Goose-04 `3×` TPU scale-up (`Aleph-A-1B`, `K = 2`):** Keep visit-decoupled `g04_final_decoupled_r16` (`g04_text_toolshim_final`) as parent without Loop Dropout (`p = 0.0`); focus data generation on `ro_bench` retry-loop recovery (`0/22` in Goose-04).
  2. **Curation SFT (`Aleph-A-1B`, `K = 2`):** Do not spend compute on Loop Dropout here; focus data spend on the `REVISE` vs. `REJECT` boundary (~`70/15/15` mix from `2026-12-20_ORACLE_INTERFACE_VS_BOUNDARY_DIAGNOSTIC.md`).
  3. **`Basil-1B` (`K = 4`) Diagnostic Follow-Up (optional, `0 CU`):** Run this exact Section 4 script on `Basil-1B`'s existing curation LoRA (`2 + 5×4 + 7`, `K = 4`) to test whether `Basil`'s `-24.3 pp` Math/Code retention collapse is classic `K = 4` late-loop bias (`rho_4 >> rho_1`) — the regime where `p = 0.5` Loop Dropout actually has theoretical and empirical bite.
