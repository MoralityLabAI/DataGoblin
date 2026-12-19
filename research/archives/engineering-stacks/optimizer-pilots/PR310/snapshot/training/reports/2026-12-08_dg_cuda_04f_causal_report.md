# DG-CUDA-04F Report: Causal BPD/VPD Placement Gym (Phases F0–F2) on RTX 5080

- **Date:** 2026-12-08
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (`sm_120`, 16 GiB VRAM), 48 GiB physical RAM
- **Branch / PR:** `research/aleph-2b-muon-tpu-plan-20261207` (PR #310)
- **Protocol:** `training/aleph_next/muon01/DG_CUDA_04F_CAUSAL_PROTOCOL.md` (`3d48ca6ed27c5e721cf2c5bb91ecd226de788cca`)
- **Implementation:** `causal_steering_gym.py`, `reasoning_gym.py`, `test_causal_steering_gym.py`
- **Resource Wrapper:** `vramorama` (`--vram 12.5G --owner dg-cuda-04-f --min-avail-commit-gib 32 --settle 120 --strict-fifo`)
- **Colab CUs Consumed:** `0`
- **Confirmation Split Status:** **SEALED & UNTOUCHED** (`72` confirmation tasks / `36` families never accessed)
- **Overall Verdict:**
  - **Phase F0 (CPU Delivery Engineering):** **`PASS`**
  - **Phase F1 (8-Pack Causal NLL Pilot):** **`SUBTHRESHOLD_NLL_SIGNAL`** (small signed signal on `b0_v1_pos` and `b2_v1_pos`; no arm reached `-0.005` nats practical threshold)
  - **Phase F2 (Verified Reasoning Gym Dev Sweep):** **`NO_CAUSAL_GAIN`** (`+2.78 pp`, 95% CI `[0.00, +8.33 pp]`, below `+10 pp` causal gate; confirmation split remains sealed)

---

## 1. Phase F0 — CPU Delivery Engineering (`PASS`)

Implemented native functional post-block-output rank-one steering (`causal_steering_gym.py`) reusing `tpu_backend._tpu_block_op`, `_tpu_head_loss_op`, `packing.sdpa_mask`, and `restart.schedule(2, 1)` directly (no `Block.forward` hooks, no parameter mutation, no KV/mask changes):
- **External Basis Verification:** Independently pinned full 64-hex SHA-256 (`0d22510972df40eca3b2a70433793cdab5573335afd929a084fe6167b8b7f9ec`), required keys (`bpd_core_b2_delta`, `bpd_core_b10_delta`, `vpd_input_shell_b0`, `vpd_output_shell_b13`), `d = 2048`, FP32 finiteness, and unit norm.
- **Matched Cumulative Physical Displacement:** Shared two-visit arms split `epsilon * baseline_scale` equally across visits 1 and 2 so `sum_v ||delta_v||_2` matches single-visit arms exactly.
- **Verified CPU Unit Tests (`test_causal_steering_gym.py`, 4/4 PASS):** exact `0.0` zero-write parity on tiny native `Aleph`, exact 24 visits, signed delivery, exact `0.0` write on masked-out tokens, zero future-label dependence, matched 1-visit vs 2-visit cumulative displacement, immutable weights, invalid/missing basis SHA-256 & adversarial mask/visit rejection, and Phase F2 family-disjointness + independent CPU verifier checks.

---

## 2. Phase F1 — Bounded Causal NLL Pilot (`8` Reserved Dev Packs, `eps = 0.01`)

- **Checkpoint:** `401.05M` zero-momentum hybrid Muon `v2` (`aece13b37b130cf7e79f92efdf23455b839c4edc7697f84fe0c078660f0561a6`).
- **Diagnostic Panel:** The `8` previously reserved `dev_panel_gold` packs (`2`/lane, `dev_index_sha256 = 727c93abc865...`, `replay_sha256 = b6580fcecb34...`) — reused development diagnostic only, never confirmation.
- **Verification & Resources:** `zero_vs_uninstrumented_exact = True`, `zero_nll = 2.912776`, `peak_cuda_reserved = 3.562 GiB`, `host_peak_rss = 6.18 GiB`, wall time `105.83 s` across `35` matched arms.

| Arm (`eps = 0.01`) | Overall NLL | Δ vs Zero (nats) | Max Lane Regress. | Realized Cum. L2 | Random Sham Mean (4 seeds) | Practical `-0.005` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `b0_v1_pos` | `2.912509` | **`-0.000267`** | `+0.00050` | `0.6707` | `-0.000033` | No |
| `b2_v1_pos` | `2.912693` | **`-0.000083`** | `+0.00018` | `1.0909` | `+0.000059` | No |
| `b10_shared_v1v2_pos` | `2.912695` | `-0.000081` | `+0.00012` | `1.8022` | — | No |
| `b2_v2_pos` | `2.912718` | `-0.000058` | `+0.00002` | `1.0909` | — | No |
| `b2_shared_v1v2_pos` | `2.912742` | `-0.000034` | `+0.00010` | `1.0909` | `+0.000038` | No |
| `zero_control` | `2.912776` | `+0.000000` | `+0.00000` | `0.0000` | — | — |
| `b13_v1_pos` | `2.912885` | `+0.000108` | `+0.00058` | `4.7233` | `+0.000033` | No |
| `b2_v1_neg` | `2.912889` | `+0.000113` | `+0.00034` | `1.0909` | `+0.000059` | No |
| `b2_shared_v1v2_neg` | `2.912892` | `+0.000116` | `+0.00042` | `1.0909` | `+0.000038` | No |
| `b13_v1_neg` | `2.912933` | `+0.000157` | `+0.00085` | `4.7233` | `+0.000033` | No |
| `b10_v1_pos` | `2.912946` | `+0.000170` | `+0.00033` | `1.8022` | `+0.000118` | No |
| `b0_v1_neg` | `2.913272` | `+0.000495` | `+0.00118` | `0.6707` | `-0.000033` | No |

- **Observation:** `b0_v1` and `b2_v1` show consistent sign asymmetry (`pos` improves slightly over zero and all 4 norm-matched random shams; `neg` degrades), while `b13_v1` degrades in both signs. Effect magnitudes (`~1e-4` nats) are ~18–60× below the `-0.005` nats practical threshold. All arms passed the `+0.02` nats retention veto.

---

## 3. Phase F2 — Family-Disjoint Verified Reasoning Gym (`36` Dev Tasks / `18` Families)

- **Gym (`reasoning_gym.py`):** Three exact-verifiable computational strata (`pointer_chase`, `reversible_state`, `boolean_repair`) with balanced counterfactual pairs and strict family-disjoint splits (`discovery`: 24 tasks / 12 families; `development`: 36 tasks / 18 families; `confirmation`: 72 tasks / 36 families — **strictly sealed**).
- **Eligibility Mask:** Prompt-only causal mask (zero future answer tokens steered); deterministic candidate log-probability decoding verified by independent CPU verifier `verify_task_answer`.
- **Wall Time:** `261.36 s` across `18` matched arms (`eps = 0.01`).

| Arm (`eps = 0.01`) | Dev Accuracy | Δ vs Zero | Paired Family 95% CI | Win/Loss/Tie (18 fam) | `boolean` / `pointer` / `reversible` |
| --- | ---: | ---: | --- | --- | --- |
| `b2_shared_v1v2_neg` | `0.2778` (`10/36`) | `+0.0278` | `[+0.0000, +0.0833]` | `1 / 0 / 17` | `0.500 / 0.333 / 0.000` |
| `b10_v1_neg` | `0.2778` (`10/36`) | `+0.0278` | `[+0.0000, +0.0833]` | `1 / 0 / 17` | `0.500 / 0.333 / 0.000` |
| `b0_v1_pos` | `0.2778` (`10/36`) | `+0.0278` | `[+0.0000, +0.0833]` | `1 / 0 / 17` | `0.500 / 0.333 / 0.000` |
| `zero_control` | `0.2500` (`9/36`) | `+0.0000` | `[+0.0000, +0.0000]` | `0 / 0 / 18` | `0.500 / 0.250 / 0.000` |
| All `8` random shams (`b2`, `b13`) | `0.2500` (`9/36`) | `+0.0000` | `[+0.0000, +0.0000]` | `0 / 0 / 18` | `0.500 / 0.250 / 0.000` |
| All other real arms | `0.2500` (`9/36`) | `+0.0000` | `[+0.0000, +0.0000]` | `0 / 0 / 18` | `0.500 / 0.250 / 0.000` |

### Conclusion & Gate Decision
- **Verdict: `NO_CAUSAL_GAIN`.** Zero-shot rank-one steering with Phase E teacher-forced NLL-quartile directions at `eps = 0.01` does **not** meet the `+10 pp` + positive CI lower-bound causal gate (`+2.78 pp`, CI lower bound `0.000`, `1/18` family flips).
- The `72`-task confirmation split remains **sealed**. No causal BPD/VPD lens training or production steering is authorized from Phase E quartile directions; future causal work should prioritize higher-capability pretraining checkpoints (e.g., `>= 2.6B` tokens from TPU pretraining) and directions derived directly from verified task-outcome contrasts rather than teacher-forced NLL quartiles.
