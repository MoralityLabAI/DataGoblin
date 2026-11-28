# Local RTX 5080 (16 GiB CUDA) FUSE-15 Research Gym Handoff

**Date:** 2026-11-29  
**Purpose:** Clean handoff of FUSE-15 compactification work from Colab `TPU v5e-1` (closed — see [`PRETRAIN_BENCH_RESULTS.md`](PRETRAIN_BENCH_RESULTS.md)) to local RTX 5080 (16 GiB) CUDA DataGoblin research gyms, frozen Aleph checkpoint experiments, TRM/LDT controller training, deeper recurrent trajectories, and BPD mechanistic interpretation.

---

## 1. Ready-to-Bench Exfiltrated 100M Aleph Checkpoint

The completed Stage-1 (`100,000,000` positions, step `383`) Aleph Direct-A model is exported, parity-verified, and hosted on private Hugging Face:

- **Model Repo:** `https://huggingface.co/AlephFunk/aleph-direct-a-100m-v1` (commit `da5e806be9f47f47aa9f8079387a365fcfde5d50`, private)
  - `native/model.safetensors`: Authoritative FP32 14-block Aleph weights (`128` tensors, `999,352,320` params, `3.997 GB`).
  - `llama24/`: Unrolled 24-layer BF16 `LlamaForCausalLM` (`218` tensors, `3.347 GB`) + `config.json` + frozen SmolLM2 tokenizer (`9ca9acddb...`). Verified `0.000000` max abs diff vs `transformers.LlamaForCausalLM`, `0.296%` rel mean vs native FP32, `100% (24/24)` argmax parity, `4/4` prompt top-1 match.
  - Disjoint `dev_panel` (`1,006,090` tokens): overall NLL `8.683 -> 4.547` (`-4.136 nats`, PPL `5,903.2 -> 94.36`); `code_tests` PPL `7.95`.
- **Full Resumable FP32 Master + AdamW Checkpoint (Read-Only):** `https://huggingface.co/AlephFunk/aleph-10b-stage-100m-checkpoints` (`runs/stage_100m_tpu_v5e1/group_0383_bd4563db4b30`, manifest SHA-256 `722ea502...`).

---

## 2. Why FUSE-15 Belongs on Local RTX 5080 CUDA (Not TPU `v5e-1`)

| Workload | Why FUSE-14/15 Helps Strongly on RTX 5080 (16 GiB Eager CUDA) |
|---|---|
| **Frozen Aleph 100M checkpoint experiments & probes** | Base weights stay frozen in FP32/BF16 (`~2–4 GB`); eager CUDA `torch.autocast(bf16)` otherwise allocates a fresh BF16 weight copy per recurrent visit (`O(R * D)` casts). BPD PR #188's `FrozenProjectionCastPool` collapses saved cast storage to `O(1)` (`1` detached BF16 payload per physical projection), unlocking deeper rollouts (`r = 4, 8, 16, 24`) inside 16 GiB VRAM. |
| **TRM / LDT controller & LoRA/adapter training on frozen backbone** | Only lightweight adapter/controller weights + small optimizer states are trainable (`< 1 GB`), while frozen core recurrent visits reuse cached BF16 projections with exact bitwise input-adjoint parity. |
| **Deeper recurrent trajectories (`core_passes = 2, 4, 8, 16`)** | For trainable recurrent weights on CUDA, PR #128's `CastAdjoint` (`runner.py`) or `DirectFP32AccumCast` (see Section 3) keeps separate per-visit FP32 cast adjoints (preventing the `0.7–1.1%` BF16 cross-visit gradient drift seen in `shared_graph`) while eliminating redundant per-visit BF16 cast storages and transient `p.grad` buffers. |
| **BPD mechanistic interpretation (residual + projection compactification)** | Combines FUSE-13 residual factor compactification with FUSE-14 frozen projection cast pooling to unblock the `(2048, 48)`, `(4096, 24/48)`, `(6144, 24)`, and `(8192, 12/24)` BF16 frontier cells under the strict 12 GiB VRAMorama lease. |

---

## 3. Verified Implementation Primitives Ready for Local RTX 5080 Use

1. **Frozen Projections (BPD PR #188, `0dfb171b`):** `FrozenProjectionCastPool` (step-local detached BF16 cast pool under `torch.autocast("cuda", dtype=torch.bfloat16)` with stream/version/mutation fail-closed guards).
2. **Trainable Projections on FP32 Masters (DataGoblin PR #128, `1c7ca84f`):** `CastAdjoint` + `CastPool` in `pre-trains/fuse14-aleph/runner.py` & `native_gate.py`.
   - Local tiny CUDA qualification command (from pinned clean checkout):
     ```bash
     CUBLAS_WORKSPACE_CONFIG=:4096:8 python pre-trains/fuse14-aleph/native_gate.py \
       --native-source /path/to/pinned/checkout \
       --device cuda --allow-existing-cuda --cuda-cap-mib 512 --wall-seconds 180
     ```
3. **Trainable Projections with Zero `p.grad` Overhead (`DirectFP32AccumCast`):** Verified on CPU (`0/520` bitwise diffs across Arms B/C/D/E, `0.0` step-0 grad diff at depth 2) and live TPU `v5e-1` (`eager grad_rel_l2 <= 7.2e-10`):
   - Keep 1 detached BF16 working copy of each 2D weight on GPU (`1.67 GiB` for full 1B Aleph) + FP32 accumulator (`3.72 GiB`, or host-offloaded for adapters).
   - Wrap each visit's weight use in a custom `autograd.Function` whose backward executes `fp32_acc_buf.add_(grad_bf16.to(torch.float32))`.
   - Pairs cleanly with **selective MLP rematerialization** (checkpoint SwiGLU `gate/up/silu/down`, keep SDPA activations) to trade cheap GEMM recompute for massive activation VRAM savings on 16 GiB GPUs.

---

## 4. Recommended Local RTX 5080 Sequence (Operator-Driven)

1. Run `native_gate.py --device cuda --allow-existing-cuda --cuda-cap-mib 512` to obtain the first real CUDA bitwise parity receipt for PR #128.
2. Pull `AlephFunk/aleph-direct-a-100m-v1` (`native/model.safetensors`) locally and benchmark frozen-backbone recurrent inference & controller/adapter rollouts across `core_passes = 2, 4, 8, 16` with `FrozenProjectionCastPool` vs eager autocast.
3. Combine selective SwiGLU MLP checkpointing + `CastAdjoint`/`DirectFP32AccumCast` in local TRM/LDT gyms and BPD mechanistic-interpretability sweeps inside the 12 GiB VRAMorama lease.
4. Keep canonical Colab `TPU v5e-1` pretraining strictly on fresh-token continuation (`300M` Gold Research-Taste tranche `100M -> 400M` via `train/aleph_continuation10b/`).
