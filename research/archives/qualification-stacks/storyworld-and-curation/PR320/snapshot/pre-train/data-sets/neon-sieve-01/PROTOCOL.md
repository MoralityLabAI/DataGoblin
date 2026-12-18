# NEON-SIEVE-01: Capability-directed pretraining

Status: source-screen only; zero documents admitted. This is a test of open-data selection for Aleph, not reconstruction of Google's private mixture. Neon is adapted from Carbon; its reported downstream results are an inspiration, not an estimate of base-model training effects. [Model card](https://deepmind.google/models/model-cards/gemini-4-neon/).

## Hypothesis
At matched training positions, data that preserves recoverable state transitions, dependency relations and explanatory context improves generalization on fresh computational tasks over generic source-quality selection. A separate long-context claim requires a context extension experiment; the existing 2048 geometry cannot test million-token performance.

## Phase A: Source and document sieve
Read AGENTS.md, next-1150m/campaign.json and its custody protocol. Use catalog.json as a candidate registry; do not change scheduled quotas or existing releases. Resolve immutable source revisions, config, split, shard inventory, document and parent IDs, file-level rights and applicable terms. Exclude secrets, benchmark derivatives, unresolved rights and source-root overlaps. Do not fetch gated sources without authorization. Preserve all rejection categories and source denominators.
For each priority-1 source, freeze deterministic hash sampling of shard inventory and up to 2,000 candidate documents; review up to 200 stratified by source/quality/length. Record availability failures. Retokenize with the exact Aleph tokenizer, report actual unique tokens and estimated collection cost. Use existing review/custody workflow before admission. Store raw records privately.

Annotate 0/1/2 per axis using evidence spans (0 absent; 1 partial; 2 complete):
- state: explicit initial state, transformation and resulting state;
- dependency: links between definitions, files, functions, sections or premises;
- verification: explicit checkable examples, tests, derivations or invariants;
- repair: failed attempt, diagnosed cause and corrected outcome;
- composition: dependent multi-step operations with intermediate evidence.
Score is sum of five axes / 10. A separate extraction quality check rejects malformed text; evidence and human review remain required. High lexical score alone cannot verify correctness. Stratify by topic, source, length and document type; retain varied general prose. Compare scorer against independent double-review of 100 items, report agreement and disagreements by axis. No claims of optimal weights.

## Phase B: Matched continuation pilot
Three arms, 10M nonpadding processed positions each, same pinned starting checkpoint, tokenizer, geometry, optimizer, batch schedule, seeds, FLOPs and loss-mask semantics. Keep 70% identical background tokens; replace 30% with (A) existing mix, (B) source-quality-selected, (C) structure-selected, B/C matched source/topic/length and distinct-root quotas. Freeze mixture, held-out task families and thresholds before opening labels. Run two fit seeds if affordable; keep all runs. No hidden test roots, generated eval answers, duplicate parent rewrites across splits, or provider-output reuse without rights. Exclude synthetic items from organic controls; optionally compare same-parent original versus structured rewrite in a separate fourth contrast.
Primary endpoint: mean accuracy on equally weighted fresh-root state-transition, dependency traversal, proof-step and executable program reasoning families. Use independently generated/checked tasks and frozen scoring. Report paired root deltas, seed effects, NLL by lane, general language and ordinary coding regressions, unique token coverage, repeated exposures and charged compute.
Advance to fresh independent confirmation only if C beats B by at least 3 percentage points on the primary composite, both seeds positive, no individual family down >3 pp and general anchor NLL worsens by at most 0.02 nats. If coverage is inadequate, acquire eligible roots; if only seed uncertainty dominates, add a fit seed; if effect is below threshold with sufficiently precise evidence, retire this fixed scoring rule. These are prospective pilot gates, not results.
No production admission from proxy experiments. Use full trainer receipts before changing corpus weights.

## Evidence and source links
- [DCLM filtering](https://arxiv.org/abs/2406.11794)
- [FinePhrase controlled rewrites](https://arxiv.org/abs/2604.13977)
- [RegMix proxy mixture experiments](https://arxiv.org/abs/2407.01492)
- [DeMix](https://arxiv.org/abs/2602.00747)
- [Common Pile](https://arxiv.org/abs/2506.05209)
- [Ai2 Olmo 3 stage curricula](https://allenai.org/blog/olmo3)
- [Nemotron math/code extraction](https://huggingface.co/blog/nvidia/nvidia-math-multi-lingual-pretraining)
- [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu)
- [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath)

Published sizes use heterogeneous tokenizers and overlapping parent sources. Do not add them together as unique capacity. Existing corpus and evaluations are unchanged.
