# DG-EVAL-01 · One bounded intervention

Registered after reviewing the existing replay and before computing any suffix
outcomes. In the separate Dory replay nine of ten frozen-to-step-14 regressions
lost a literal answer match in the note. This is a concrete loss of evidence
under compression. It does not identify the causal effect on the historical
TPU reader or establish that the last adapter has this failure on every miss.

Use one **extractive writer** experiment. Select sentences from the existing
three passages, place the highest-ranked first and cap at the same 160 Aleph
tokens as plain top-k. Train a small logistic model on Wiki training prompts
only. The binary label is presence of the training answer string. Features use
length, digits, passage rank and question-word overlap. Positive weight 4 vs
1, mean-normalized weights. Use the same rows in the same order, 100 full
gradient updates at learning rate 0.25, same feature computation, tensor shapes
and scoring work. No sampling. Report exact training counts. Training prompts
may contain support inserted by the original builder and differ from deployment.
No adapter updates. Do not infer a compute match to the historical SFT job.

Evaluate **once** on the unseen dev suffix minus prefix pages (28 questions,
21 pages) with greedy frozen Aleph, unchanged reader prompt, 32 tokens, original
substring grader. Primary comparisons are weighted minus unweighted and weighted
minus plain (the strongest existing deployable recipe on the original dev,
zero training). Require both to clear the registered task and retention gates.
The intervention applies only to the Wiki evidence path. Verify unchanged
ARC predictions for the identical frozen model. The suffix is exploratory,
never a promotion set. Report note match as a secondary diagnostic.

As registered, score all four pre-existing writers with the frozen reader on
those same roots to check prospective directions on later checkpoints. The
predictors come from prefix pages only. No suffix output informs any fit or
threshold. Retain uncertainty and all negative results. No new held-out access.
