# DG-JUDGMENT-01: Testing Transferable Research Judgment vs. House Style

Preregistration: [`configs/preregistrations/transferable_research_judgment_v1.yaml`](../configs/preregistrations/transferable_research_judgment_v1.yaml)  
Auditor & Evaluator: [`src/datagoblin/curation_bench/judgment_fork.py`](../src/datagoblin/curation_bench/judgment_fork.py)

## Why This Experiment Is Needed

In [`papers/pretraining/SHARD_GAIN_INDEX.md`](../papers/pretraining/SHARD_GAIN_INDEX.md), `research_taste_gold` dropped by `~0.06 nats` near `3.0 nats` (`~2%` lower loss, `~5.8%` lower perplexity) when the personal sieve entered the mix. That is a promising language-modeling signal, **not** yet proof that:
1. the personal export caused the gain in isolation (several Phase II sources moved together and `shard_80` posted `-1.1 mnats`), or
2. lower validation perplexity translates into better research decisions rather than adapting to one researcher's house style.

## Three-Arm Matched Checkpoint Fork

Fork **one pinned parent checkpoint** (recommended: pre-personal-sieve constant-LR `shard_76` or post-anneal `shard_103`) into three arms matched on **total tokens (`<= 1%` spread)**, **topic mix (`L1 <= 0.05`)**, **optimizer family**, **LR schedule**, **batch positions**, and **seed schedule**, using strictly consented or permissively licensed material:

| Arm | Contents | Role |
|---|---|---|
| `generic_research_prose` | Licensed papers & technical prose without chronological decision traces | Prose baseline |
| `single_researcher_traces` | Chronological decision traces from **exactly 1** consented researcher | House-style control |
| `multi_researcher_traces` | Chronological decision traces pooled across **`>= 4`** distinct researchers (max share `<= 40%`) | Transfer candidate |

## Whole-Researcher & Whole-Problem Holdout

`audit_fork_experiment()` fails closed on any:
- unconsented or unverified-license source;
- parent checkpoint, optimizer, LR schedule, token budget, or topic-mix mismatch;
- overlap of any training `researcher_id` into the primary `unseen_researcher_unseen_problem` evaluation slice; or
- overlap of any training `problem_lineage_id` into any evaluation slice.

## Three Executable Decision Tasks

Evaluated both on **`unseen_researcher_unseen_problem`** (primary transfer gate) and **`same_researcher_unseen_problem`** (house-style diagnostic):
1. **`pick_next_experiment`** — blinded pairwise choice between matched-budget candidate experiments (mirror-symmetrized accuracy, Brier score, heuristic-silent margin, override-prior accuracy, order-swap consistency, surface-length audit).
2. **`catch_bad_control`** — detect fatal control/confound defects vs. valid controls (balanced accuracy, defect recall, false-alarm rate, Brier score).
3. **`stop_unproductive_run`** — 3-way `STOP / PIVOT_CONTROL / CONTINUE` decision under interim telemetry and remaining budget (macro-F1, sunk-cost stop recall, premature-stop rate).

## Verdict Rules (`compare_three_arms`)

- **`TRANSFER_CONFIRMED`**: `multi_researcher_traces` beats `generic_research_prose` (`>= +3pp`) AND `single_researcher_traces` (`>= +2pp`) on `unseen_researcher_unseen_problem` with positive researcher-clustered 95% paired bootstrap lower bounds and non-regression on all three tasks.
- **`HOUSE_STYLE_OVERFIT`**: `single_researcher_traces` gains `>= +3pp` on `same_researcher_unseen_problem` without transferring to unseen researchers.
- **`NO_DECISION_GAIN_OVER_PROSE`**: neither trace arm clears `generic_research_prose` on unseen researchers and problems.
