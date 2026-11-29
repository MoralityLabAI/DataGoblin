# DG-CERTSTOP-02 — paired native depth sweep

Status: **CPU fixture passed; real trained checkpoint run pending on host.**
Exact tested source Git blob d7b154edb79bb43dfed8c5879ca0a23820052cf5.

This is an autoregressive solver benchmark, not just classification of supplied candidate solutions. Only the task enters the model prompt. Procedural gold answers are used offline for objective accuracy; certificate-controlled policies use the independent gym verifier, not optimum labels. Confidence routing uses the model's reported scalar and a calibration-only threshold; it is a proxy, not a trained hidden-state halting head.

The full 14-block Aleph geometry has 10 repeated core blocks, a prelude and a three-block tail at answer=1. For reasoning=1,2,4,8,10, count 14,24,44,84,104 logical block visits per fed token. Every depth is a fresh native session, and policy replay charges all attempted prefills/decodes. No claim of in-place intermediate-depth reuse, causal continuation across differing KV schedules, or actual runtime acceleration. Fixed-depth baselines include the best static depth selected on calibration only. Offline checker audit certifies solutions even in fixed and confidence policies; those policies do not receive its results. Clarification preflight only detects an explicitly missing sink policy.

## Reproduce

From the certstop branch root:
```sh
python post_training/certstop/gym.py
python post_training/certstop/depth_bench.py --fixture --roots 100 --out fixture.json
```

Use a separate worktree at CPU runner commit 538b2bce07d71b34f475eda1ea4f86e4348b162d (PR #129), compile its native kernels, and install the runner's Python dependencies including torch, numpy and tokenizers. Keep both worktrees clean and retain the native library build provenance. Example:
```sh
git worktree add --detach ../dg-native-certstop 538b2bce07d71b34f475eda1ea4f86e4348b162d
(cd ../dg-native-certstop/Agonist/cpu_runner/native_kernels && cargo build --release)
python post_training/certstop/depth_bench.py --engine-root ../dg-native-certstop --checkpoint /path/to/native/model.safetensors --checkpoint-sha <actual-checkpoint-sha256> --tokenizer /path/to/tokenizer.json --tokenizer-sha <actual-tokenizer-sha256> --dtype q8 --threads 4 --roots 5 --max-new 192 --out baby-goblin-smoke.json
```
Replace paths and hash placeholders. The CPU-LOOP-01 reference export hash is 2e40e32da6a6d975fbd7dc7bd56cd440321531e2e755b9bcc215a289c64232a8; the curriculum's pinned SmolLM2 tokenizer hash is 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c. Confirm the desired 100M-token checkpoint against its own training receipt rather than assuming that CPU-LOOP-01 export is that checkpoint.

Scale only after smoke validates geometry, tokenizer, native decode, resource use and JSON output. Use 10 roots per split next, then 100. Keep calibration and test roots disjoint and freeze policy selection before test. Report exact correctness, offline certification, unresolved/parse failures, incorrect outputs, actual fed-token block visits, checker calls and replay-time estimate by family. Distinguish model format failure from mathematical failure. Full sweep is bounded by a conservative context-based block-visit ceiling (default 200M); output paths must be new. Native adapter has not been run locally. No paid API, active training changes or teacher traces.

## Local fixture receipt

200 distinct roots, 240 task specifications, 1,200 artificial attempts. 1,944,000 artificial block-token visits in full sweep; calibrated fixed depth=4, confidence threshold=.5. On 120 held-out fixture tasks, fixed-4 and fixed-10 each have 60 correct outcomes including clarifications, 39 independently certified; confidence also 60/39; verified+clarification has 59/39 and zero incorrect outputs. Their respective block-token totals are 158400, 374400, 566400, 563640. These numbers are hand-programmed trajectory plumbing checks, not empirical model accuracy or speed. Budget and missing checkpoint guards passed.
