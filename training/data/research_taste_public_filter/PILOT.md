# Public research-taste curation: first source audit

2026-11-29. **Discovery-only, no training admission.** Bulk HF payloads inaccessible from the execution environment (DNS/row API errors); no 400–500M release. Full public AI-Researcher JSON files were fetched through GitHub at the pinned source revision. This material overlaps the prior RT100M candidate corpus; it earns zero new token credit.

## Executed inspections

- 64 public dataset-card preview records were provisionally annotated by topic and research value. 15 prioritized for full review, 42 low priority, six unreadable beyond wrappers, one restricted-license quarantine. Preview grades are not document-level labels or representative acceptance rates.
- [Full Stanford source audit](stanford_full_source_audit.json): 518 original review rows, 515 eligible after consent/no-AI checks, 2,755 nonempty rationale fields, 138,208 whitespace-like words (regex word count, not Aleph tokens). Ideation 335 reviews; execution 180. Source-complete lexical cue audit: 11 A, 199 B, 302 C, 3 D, zero S candidates. Twelve full reviews directly inspected (convenience sample), six S / five A / one B model-assigned qualitative grades. This exposes the risk of lexical pruning; the screen is a review priority only. This sample is not an independent calibration or a measured precision/recall estimate.
- Preserve expert rationale structure, especially objections tied to particular prior work, missing baselines, evaluation of individual components, mismatches between proposal and execution, tradeoffs and failed experiments. Keep all source reviews in discovery custody; do not use evaluation labels or release per-root annotations until original train-only custody is joined.

## Source-specific findings

| Source | Observed scope | Curation action |
|---|---|---|
| [OpenScienceReasoning-2](https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2) | 10 previews, 4 merit full review | Favor competing causal hypotheses, diagnostic evidence and method choice; down-rank rote MCQ |
| [OpenMathReasoning](https://huggingface.co/datasets/nvidia/OpenMathReasoning) | 7 visible problem previews, 4 merit full review | Prefer GenSelect (566K reported samples), independent strategy comparison and generalization; group CoT/TIR variants by underlying problem |
| [OpenThoughts3](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) | First 10 previews code-domain, low priority | Use domain metadata to exclude generic code; inspect science/math separately |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 11 previews, 1 research-mechanism prospect | Educational score is a weak proxy for research taste |
| [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | 12 previews, 1 prospect | Prefer substantive explanatory sections over synthetic introductory material |
| [StackMathQA](https://huggingface.co/datasets/math-ai/StackMathQA) | 5 visible Q/A previews, 4 prospects | Favor MathOverflow and methods threads, with per-post rights attribution |
| [Nemotron Specialized](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1) | InfiniByte visible example low priority | Prioritize RQA and higher-level Math Textbooks subsets; skip forced cross-domain word problems and generic code |
| [MoreThought Fable](https://huggingface.co/datasets/MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x) | 3 visible wrappers; full content unknown | Score original decision turns, excluding wrappers and tool boilerplate; do not assume 500M raw publisher tokens are research content or authorized |
| [ReviewRebuttal](https://huggingface.co/datasets/Daoze/ReviewRebuttal) | 3 visible wrappers | Join and review substantive review/rebuttal turns; rights and benchmark custody |
| [Novelty Reviewer](https://huggingface.co/datasets/M2L-Lab/Novelty-Reviewer-Dataset) | 1 substantive review example | Quarantine noncommercial source pending intended-use review |
| [ReviewArena](https://huggingface.co/datasets/P0u4a/paper_reviews) | 1 substantive methodological critique | Prioritize review rationales and join overlapping OpenReview lineages |
| [peS2o](https://huggingface.co/datasets/allenai/peS2o) | card/schema verified, full rows unavailable | Full-text S2ORC train, methods/limitations/hypothesis passages; don't execute remote dataset scripts |
| [FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) / [DCLM](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0) | schemas verified, full rows unavailable | Methodology-rich prose; use page quality and rights metadata as prefilters |

No source payloads or per-root held-out judgments committed. Existing PR 155 and RT02 remain unchanged. Exact tokenization and complete public-dataset corpus pruning require the actual shards and frozen tokenizer. No GPU, paid calls, or Colab operations.
