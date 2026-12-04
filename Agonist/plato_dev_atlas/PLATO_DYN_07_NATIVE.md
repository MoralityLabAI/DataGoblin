# PLATO-DYN-07G: native Baby Goblin intervention gate

Status: work order only. No native Baby Goblin checkpoint or runnable activation backend was present in the DYN-07 execution environment. Do not promote the toy-model or synthetic atlas receipts to native model evidence.

Related executed campaign: https://github.com/MoralityLabAI/LoopedTransformers/tree/research/plato-dyn-01-20261130/experiments/plato_dyn_07

DYN-07 found that a directly executable sufficient symbolic graph representation solved the graph task at least as accurately as neural replay. Native tests should therefore move to tasks with independently verified candidates where solving is materially more expensive than checking, such as proof repair, bounded planning with a hidden learned transition rule, or verified code-free reasoning. Do not call a task "hard" solely because a small model performs poorly.

## Adapter qualification

1. Locate retained checkpoint and tokenizer files and training-position receipts; pin native inference source commit, model config, file hashes, tokenizer, precision, hardware, and recurrent pass/layer/token site. Freeze weights. Do not restart ongoing pretraining.
2. Implement capture and native resume at a precisely defined pre-answer site. Save complete continuation state, including recurrent step, masks, positional state, and KV cache where applicable. Check no-op/self patch parity against unpatched native inference before collecting any causal result. A cache-only probe is a different endpoint.
3. Construct disjoint train/calibration, validation, and final test roots with exact independent verifiers. Match donor/recipient prompt lengths and intervention sites; donor changes the required answer or future state. Retain unchanged-task controls and native failures. Do not expose oracle target labels through the activation, future suffix, or repair selector.
4. Baseline arms: native unpatched; native donor ceiling; self patch; identity; norm-matched random; shuffled calibration; direct ridge/Procrustes; semantic decode-and-solve using the same decoder and information; semantic retrieval/replay; minimal sufficient replay where known; length-matched redundant/irrelevant replay. Any oracle semantic input is a privileged reference arm. If a full solver is cheap and exact, report it as a dominant reference and do not claim neural speed advantage.
5. Freeze thresholds, sites, rank, and search budget on validation. On test report unconditional and native-competent success; per-root repair/regression and unrelated-behavior preservation. Include calibration overhead, capture, decoding, evidence retrieval, reconstruction, model continuation and verifier CPU/GPU time. Compare equal budgets; record all attempted roots. For selective repair, count extra interventions and full wall-clock cost separately.
6. Require one real CPU/GPU smoke test with verified native patch and resume before scaling. Then use at least two independently trained/checkpoint lineages where available, and report paired root-level effects; same-lineage checkpoint comparisons are not independent model replications.

## Policy expansion

For a task with an explicit state transition system, keep typed evidence, snapshot identity, and a versioned action log. Request missing evidence only when a current action requires it. Verify source identity and snapshot binding separately from semantic confidence. Abstain if missing information cannot be recovered. A learned decoder's predicted state is not authenticated evidence. DYN-07's exact graph protocol proves only a query-model result and uses no actual network.

## Deliverables

Native adapter source and tests, frozen root manifest and source/weight hashes, no-op parity receipt, complete per-root raw arm receipts, cost accounting and a summary that separates probe, symbolic and causal results. If model/runtime is absent, write a blocker receipt with the missing checkpoint and backend rather than generating toy substitute results.
