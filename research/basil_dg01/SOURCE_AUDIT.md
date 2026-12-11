# BASIL-DG-01 source audit

Audited 2026-12-10. The collector executes a CPU wrapper over pinned public
source and an external checkpoint. Every file named below is hash checked
before import. The wrapper sends prompt text and a fixed answer prefill to the
model. Private generator specifications and answers stay outside its input.

## Inputs

| Component | Pin | Role |
|---|---|---|
| [Basil source](https://github.com/Rhine-AI-Lab/basil/tree/e3a743a21e294576e3daacb8799cbf51a4f2185c) | `e3a743a21e294576e3daacb8799cbf51a4f2185c` | Original model, tokenizer formatting and posterior sampler |
| [Basil-1B checkpoint](https://huggingface.co/Rhine-AI/basil-1b/tree/4a6f256d268118832c62fa6e27aa2df9c3d3bd75) | `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` | Frozen BF16 teacher |
| [BC01 CPU adapter](https://github.com/MoralityLabAI/LoopedTransformers/tree/f3fad716f50d5df43008fc4c159cc02bb05f9c4c/experiments/basil_coda_bc01) | `f3fad716f50d5df43008fc4c159cc02bb05f9c4c` | Native CPU instrumentation and one-block rollout |
| [Basil-TSD checkpoint](https://huggingface.co/Rhine-AI/basil-1b-tsd/tree/d7b35d413d3fcb9c174b7e52e7dcd61f161af283) | `d7b35d413d3fcb9c174b7e52e7dcd61f161af283` | Audited metadata; excluded from this collector |

The base model contains 1,000,251,680 parameters. Its safetensors file contains
2,000,519,952 bytes, with SHA-256
`6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92`.
The TSD checkpoint has the same byte count, with SHA-256
`5a071aa91ecde4206d4ec063795932f99d16d3f2a825cee5ca0c3bd5efaf1078`.
These values came from the Hugging Face model API with `blobs=true`.

## Architecture and CPU execution

The pinned configuration defines a 2-block prelude, a 5-block recurrent core
and a 7-block coda. Four core visits execute 29 blocks. Each diffusion block
contains 32 token positions, hidden width is 2,048, and vocabulary size is
65,536. The core starts from noise and receives a prelude input write at each
visit. The preceding denoising pass also contributes a normalized latent
signal through the loophole. These mechanisms remain in the upstream forward.

The public package initializer eagerly imports CUDA/Triton engines. BC01
loads `model.py`, `dit.py` and `formatting.py` through a private namespace.
Its rollout uses four exact pure functions extracted from the hash-pinned
`samplers.py`: the categorical draw, x0 distribution, top-p filter and uniform
posterior. The gym checks native forward/replay parity before collection.

The collector uses one complete 32-token block per root/depth with four
denoising steps. Step predictions and sampled tokens are saved. A completion
ends at the first end-of-message or end-of-text token; absence of a terminator
is recorded as truncation. Full answer text must pass the environment verifier
before it can enter the corpus. Root-indexed RNG streams match initial noise
across recurrent-depth arms. Depth one changes the inference schedule and its
clean-prefix cache consistently. Default depth four retains the checkpoint
schedule. GPU parity and released GPU throughput are outside this CPU receipt.

Model confidence is the untempered maximum probability at the first answer
position on the final denoising step. Coda norms and adjacent cosine values are
descriptive features. Their presence supplies no proof of computational
utility or student learning.

## Licenses and publication boundary

The pinned upstream tree has no license file, and the audited Hugging Face
cards have no license field. The corpus gym references external source and
weights; it does not redistribute them. The model cards state approximately
89B total training tokens, a 43B-token pretraining pass and 40,400 verified
distillation solutions. Those are author-reported training facts.

## Runtime

The reused BC01 environment supplies Python 3.12, PyTorch 2.15.0+cpu,
tokenizers 0.23.3 and safetensors 0.8.0. The DataGoblin collector requires an
external finite address-space limit and CPU-time hard limit, with a bounded
row count and prompt length. Default CPU thread count is four. No full
activation tensor is persisted by the collector.
