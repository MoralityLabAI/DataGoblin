# BASIL-DG-02: qualify Basil's reasoning recipe before corpus ranking

Start from the verified BASIL-DG-01 research commit:

- Repository: `MoralityLabAI/DataGoblin`
- Commit: `ec91877a81a739efb1f85bed9e3ebf8a6d17ceaf`
- [Source and measured receipts](https://github.com/MoralityLabAI/DataGoblin/tree/ec91877a81a739efb1f85bed9e3ebf8a6d17ceaf/research/basil_dg01)
- [Draft PR #326](https://github.com/MoralityLabAI/DataGoblin/pull/326)
- Bundle SHA-256: `a154bcb9f7719a277caaac9cd316d61d62f1b39bffe852ee8d8d5cf645a323b0`

Local verification at this commit: 932 repository tests passed with 22 skips;
131 focused Basil tests passed with CPU PyTorch; Ruff passed. Native CPU
forward parity and sampler checks passed. Saved-output analysis reproduced
27 files byte for byte. The fetched remote tree and 66-file archive were
verified. Hosted CI and the GDK workflow were in progress when this prompt
was written; check their current status before continuing.

## Objective and bounds

Qualify a useful Basil teacher configuration for DataGoblin token curation.
The target later model has 2B parameters; its training-token budget remains
unset. Continue on CPU while the user's GPUs remain occupied. Preserve the
8-GiB memory cap, explicit wall/CPU budgets and local checkpoint hashes.
Keep production corpus promotion tied to measured DG learning.

Read the repository instructions, this family's report, source audit and
EvalMath evidence contract. Reuse the existing GDK research recipes and
append new immutable run directories on a dedicated research branch.

## Starting evidence

The four-step, no-think, 32-token ancestral recipe accepted 14/144 training
roots and 5/48 development roots at native recurrence depth. The 32-step
follow-up scored the same 5/48, with one improvement and one regression.
The candidate pool contained 707 DG positions, including 21 answer targets.
Every selector took the same 14 roots. The tiny byte-GRU students emitted
constant answers and underperformed the training-majority control.

These are exposed development results from one checkpoint. Retain every
failed attempt. The original 48 development roots can support further recipe
calibration while staying outside training. The generated size-extrapolation
roots retain their documented role. Existing protected BPD/EvalMath cohorts
remain outside this work.

## Next work

1. Audit the pinned official generation path. Its overall default is
   `gated_of`, with thinking enabled and up to 1,024 generated tokens; the
   ancestral option defaults to 32 steps. Identify the smallest faithful CPU
   implementation that permits reasoning across blocks. Preserve the native
   clean-prefix cache, time conditioning, stop tokens and latent feedback.
   Keep gold answers outside the generator. Verify a parity case before a
   bounded calibration batch.

2. Register a decoding comparison on exposed development roots before its
   outputs are collected. Freeze prompts, output format, maximum blocks,
   denoising budget, seeds and acceptance criteria. Independently verify the
   complete final answer. Free-form reasoning keeps a separate verification
   status. Record accepted roots per CPU-second and both tokenizer budgets.

3. Once the teacher provides a usable yield, generate fresh training roots
   until the verified pool can support distinct selections under a common
   budget. Retain per-domain shortfalls. Include exact-solver answers or
   structured checked working traces as explicitly labeled oracle controls.
   Ensure the curation comparison has a real choice among examples before
   allocating student fits.

4. Reuse the frozen SmolLM2 tokenizer and independent verifier. Compare the
   strongest simple selection rule with random choice, an autoregressive
   teacher control when available, and the incumbent DG corpus policy. Add
   measured BPD features only with simple geometry and shuffled controls.
   Treat the byte-GRU result as a harness check. A production DG result needs
   an operator-supplied pinned student checkpoint and a matched training
   contract, including retention and label-prior controls.

5. Preserve source hashes, raw paired outcomes, source-family custody and
   measured compute for every attempted configuration. Finish with the
   updated report and replayable bundle committed to the research branch,
   verify the remote commit and bundle, and give a commit-pinned handoff with
   local and hosted test status. Full 2B training is a later stage.
