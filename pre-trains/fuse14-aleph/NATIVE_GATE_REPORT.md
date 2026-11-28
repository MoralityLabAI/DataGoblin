# FUSE-14B: direct-A numerical gate and native handoff

2026-11-28. Parent 1f46c155d0345fc5217ce42747a59b79cf4e4f1d. CPU excerpt evidence only; **HOLD full-size training**.

## Evidence

Pinned source b078ab75274a2f95449b1daf99b80529049663e7: gym.py (Block/Aleph initialization and schedule), packing.py (sdpa_mask), colab10m.py (rotary), colab10m_xla.py (dense, norm, block_forward, logits, loss_sum, FP32AdamW), RECIPE.json (optimizer). GitHub connector read succeeded; container git checkout failed DNS resolution. The CPU run used manually transcribed numerical excerpts and a CPU sync stub, not an authenticated full checkout. Excerpts are not committed. No inference or full-size checkpoint was downloaded.

- Prior runner against extracted native forward with ordinary AdamW: 3 seeds x core passes 2; independent and remat 4650/4650 finite bitwise, shared graph 3544 mismatches.
- native_gate.py uses original FP32AdamW update, unequal labels (5/2/0), padding and segment masks, two updates, original warmup formula evaluated at synthetic absolute position clock, 3 roots x core passes 2/4/8. 9/9 cells finite bitwise for each of native remat, independent_core, independent_restart: 9396/9396 comparisons per arm. Shared graph 0/9, 7890 mismatches. Document isolation 9/9 in native forward. Independent pool restricted to 70 recurrent matrices; 140/280/560 use calls -> 70 payloads per microbatch. No measured total memory or throughput improvement.
- Restart is an in-memory serialization of weights, moments, step and Torch RNG followed by the next pre-generated group; this does not exercise production atomic save/pointer, full RNG, corpus cursor, or full-size resume.
- Test code blob 60d27a8276c98d3e49c74e581c0ffa0516599c60. Runtime PyTorch 2.10.0+cpu. Actual CUDA, complete checkout, full repository pytest and ruff not available here.

## Replay on an operator machine

Use a separate clean detached checkout of the pinned production commit (no modifications to running workspace). The script checks its HEAD and cleanliness. Start CPU:

    python pre-trains/fuse14-aleph/native_gate.py --native-source /path/to/pinned/checkout --wall-seconds 180

Tiny CUDA only inside an already-approved accelerator session and independent lease/power/wall guard. The allocator limit is not a total device memory guarantee; CUDA context, other processes and driver allocations are outside it. Set deterministic CUBLAS_WORKSPACE_CONFIG before process launch where required. Do not provision or pay for resources automatically.

    CUBLAS_WORKSPACE_CONFIG=:4096:8 python pre-trains/fuse14-aleph/native_gate.py --native-source /path/to/pinned/checkout --device cuda --allow-existing-cuda --cuda-cap-mib 512 --wall-seconds 180

Capture stdout receipts outside Git. Retain any failed cell; no silent fallback. If a backend fails deterministic exactness, investigate before promotion. The code is a tiny qualification harness, not a full-size launcher. No cache across microbatches, checkpoint recomputation or optimizer writes. Scope assumes single-threaded eager execution and immutable masters. The incumbent native remat path stays unchanged.

## Next gate: full-size A100 memory and speed

After actual pinned checkout CPU and tiny CUDA PASS, prepare isolated one-update production fixture with exact admitted data and original optimizer/restart identity. Compare incumbent per-block remat against native no-remat, core-only sharing no-remat, and a separately designed mixed remat candidate. Instrument memory and timing in separate runs. At 2048 context explicit attention scores/probs are large; no-remat can still exceed 40 GB. Selective checkpointing remains unresolved and needs an independent exactness test. Use operator-authorized resource cap, durable scratch checkpoints, matched packs and hard preflight before any full-size execution. Do not start the 1M/100M replay until numerical, checkpoint and measured cost gates pass. The canonical fresh-token run is untouched.
