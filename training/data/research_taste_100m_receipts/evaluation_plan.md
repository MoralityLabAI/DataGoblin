# DG-ResearchTaste-100M Evaluation Plan

Status: `staging_pending_admission` | Split seed: `dg-research-taste-v1` | Tokenizer: `HuggingFaceTB/SmolLM2-135M` (`9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`)

## 1. Custody & Partition Discipline
- **Connected-component holdouts**: All views, revisions, review rounds, and near-duplicate clusters (`Jaccard >= 0.80`) stay within one partition (80/10/10 train/dev/test).
- **Official benchmark exclusion**: Union of `Daoze/ReviewRebuttal` `reviews_test` (1,000) and `rebuttals_test` (500) (`1,460` unique `paper_id`s) is excluded from train/dev. External evaluation benchmarks (`Into the Unknown` 15 roots / 135 runs, `PaperBench`, `ScienceAgentBench`, `BLADE`, `ResearchBench`, `ResearchClawBench`, `SciMuse`) remain strictly held out.
- **Whole-topic holdout (`Stanford AI-Researcher`)**: Entire research topics are partitioned together so dev and test measure cross-topic generalization rather than within-topic memorization.
- **Public vs. fresh roots**: Public held-out dev/test scores are contamination-sensitive and must be reported separately from independently stewarded fresh roots.

## 2. Core Evaluation Axes
1. **Novelty & Feasibility Calibration (Prospective vs. Realized)**:
   - Measure Spearman/Kendall rank correlation and Brier/ECE calibration on held-out `Stanford AI-Researcher` topics.
   - Explicitly test whether the model anticipates the **ideation-execution gap** (`realized_overall - prospective_overall`) rather than conflating apparent novelty with realized value.
2. **Pairwise & Listwise Research Preference Ranking**:
   - Matched-context pairwise ranking over competing MathOverflow/Cross Validated answers and conflicting peer-review critiques (`ReviewRebuttal`), conditioned strictly on pre-decision evidence (`text[:pre_decision_char_end]`).
   - Where computational/experimental costs are unobserved (`cost = null`), evaluate ranking separately without imputing zero cost.
3. **Evidence Strength vs. Importance Attribution (`eLife`)**:
   - Evaluate joint accuracy and confusion matrices for `strength_of_evidence` (`exceptional`..`inadequate`) strictly decoupled from `importance` (`landmark`..`useful`) on held-out eLife reviewed preprints.
4. **Revision & Rebuttal Update Accuracy (`ReviewRebuttal` + `eLife`)**:
   - Conditioned only on pre-rebuttal reviews and author responses, predict whether reviewer objections are resolved and direction of score revision (`initial -> final`), while preserving unresolved dissent.
5. **Independent Prospective Outcome Metrics**:
   - Evaluate frozen checkpoints against external held-out benchmarks (`Into the Unknown`, `SciMuse`, fresh post-cutoff eLife/OpenReview roots) with zero training exposure.
