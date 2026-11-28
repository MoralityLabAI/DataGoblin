# FUSE-14 Aleph pretraining runner (draft)

Status: **CPU proxy qualification passed; native and accelerator admission pending.**
Training authorization is false. Keep the incumbent pretraining path and checkpoints unchanged.

Research report: [LoopedTransformers training/FUSE14_RECURRENT_PRETRAINING_REPORT.md](https://github.com/MoralityLabAI/LoopedTransformers/blob/8a08cb1ba205c024d58a89a364501b7d61a2750f/training/FUSE14_RECURRENT_PRETRAINING_REPORT.md).
BPD antecedents: [FUSE-13](https://github.com/MoralityLabAI/BPD/pull/187), [FUSE-14](https://github.com/MoralityLabAI/BPD/pull/188).
Native reference: [explicit BF16 Aleph runner, pinned b078ab75](https://github.com/MoralityLabAI/DataGoblin/blob/b078ab75274a2f95449b1daf99b80529049663e7/training/aleph_next/candidate01/colab10m_xla.py).

## Run locally (offline, PyTorch 2.10 tested)

From repository root:

    python pre-trains/fuse14-aleph/runner.py qualify
    python pre-trains/fuse14-aleph/runner.py plan --positions 1000000
    python pre-trains/fuse14-aleph/runner.py plan --positions 100000000

The qualifier emits JSON to stdout and exits 2 if independent-adjoint exactness fails. Redirect receipts to an external run directory. No weights, data downloads, accelerator leases, network requests, or full checkpoint access occur. The planner emits proposed position caps, not a job submission. The proxy uses a tied embedding/head and two recurrent trainable linear projections; it is not the native attention model, and it does not exercise document isolation.

For a tiny native Aleph fixture, provide a separate clean local checkout of the exact pinned commit. The adapter checks the checkout identity, imports the pinned native module and substitutes only its explicit dense function for candidate arms. The native path has not been executed in the development environment; the checkout could not be obtained there.

    python pre-trains/fuse14-aleph/runner.py qualify --native-source /path/to/pinned/checkout

## CPU development receipt

PyTorch 2.10.0+cpu, roots 14011/14012/14013, depths 2/4/8, two optimizer updates each, three accumulation microbatches per update (5, 3 and 0 valid labels), same initialized state and batches per arm. All 9 independent-adjoint cells finite and byte-identical to native non-remat, 450/450 tensor comparisons (logits, summed loss, gradients, clipped gradients, weights, optimizer states and global gradient norm). Native remat also matched in 9/9 cells. Shared graph node failed 9/9 cells, 274 tensor mismatches. These comparisons are correlated within the same model/seed and are a numerical contract check, not a statistical estimate of learning quality.

Distinct saved 2D BF16 storages, including input activations, for native versus independent at proxy visits 2, 4, 8: 10 -> 8, 18 -> 12, 34 -> 20. This is a diagnostic count, not peak memory. Instrumented timings cannot establish training speedup. Raw local receipts are external to Git; they can be regenerated using the qualifier.

## Mechanism and scope

- One payload per physical FP32 trainable Parameter per non-rematerialized microbatch.
- Independent custom cast adjoint for every call; backward casts each cotangent to master dtype individually. Native explicit per-use casts are the reference. Shared graph arm is a negative control and is never eligible for production.
- No pooling across optimizer steps, microbatches, checkpoint recomputation or arbitrary concurrent graphs. This experimental harness assumes single-threaded eager execution and immutable masters until backward completes; version/pointer checks are not a substitute for enforcing that assumption. Higher-order gradients, autocast, distributed, compiled and offload paths are outside the contract.
- Candidate changes are scoped to a qualification fixture. The production runner is untouched.

## Native follow-up and replay contract

First qualify native tiny CPU, then operator-approved A100 BF16. Test the existing production direct-A schedule at full context and real packed inputs, with document/answer masks, all-masked handling, exact global labeled-token denominator, original FP32 AdamW implementation, multi-microbatch and multi-step state parity and restart. Compare incumbent per-block checkpointing, native non-remat, independent sharing without remat, and a separately designed and qualified combined remat candidate. Measure uninstrumented throughput, peak allocated/reserved HBM, process/device memory and wall time. Any finite byte mismatch, incompatible graph or resource failure holds promotion. A 16 GiB 5080 is for tiny probes; this does not make the full 1B native trainer fit a 12 GiB lease.

Only after gate approval, create an isolated replay from the pre-100M checkpoint and its optimizer/RNG state, with the same ordered corpus and masks. Verify actual data availability, tokenizer/packer/version hashes, original schedule clock, absolute processed positions, optimizer group boundaries, independent dev panel, checkpoint lineage and hard resource budgets. A 1M-position pilot precedes 100M. Never advance the canonical stream with replayed data. Do not substitute data or silently change the optimizer or objective.

Depth comparisons: fixed two, four and eight core passes, one answer pass, 24/44/84 executed blocks. The planner provides equal-data and equal-token-block-work caps, not exact FLOP matching. Align actual prefixes to admitted pack boundaries and preserve partial-group rules; report processed positions, labels and actual executed block work separately. Adaptive depth, intermediate supervision, RLT and stopping policies are subsequent arms; none is implemented here. Evaluate CE and held-out verifier-checked tasks using EvalMath's root/seed-clustered paired design.

Remaining implementation: native adapter validation, device/lease and restart gates, exact production optimizer/replay integration, no-remat versus incumbent memory/throughput qualification, then configurable native depth and adaptive schedules. No paid compute authorized by this draft.
