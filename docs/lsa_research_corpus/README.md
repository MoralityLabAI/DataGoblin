# Independent LSA research-work corpus v1

Six deterministic families of research exercises: architecture accounting, raw trace-gradient geometry, optimizer-guard decisions, proper forecast scoring, paired sign tests/Holm adjustment, and preregistered replication decisions. Inputs and solutions are generated from synthetic integer/rational parameters. No teacher response, prior evaluation example, or empirical campaign result is copied into a label. The task templates are human-readable code-authored mathematical exercises.

Default build: 1,024 training roots and 128 each development/OOD roots per family, or 6,144 train + 768 dev + 768 OOD. Root IDs bind the family and canonical payload. Exact payload and prompt duplicates are excluded across all three splits. Each family varies its structural size or parameter grid by split; rational simplification can make some grid values overlap, so this is a partial structural shift, not unseen-family generalization. Positive and negative replication outcomes are checked during CI.

Public prompts and gold answers/explanations are separate JSONL files. Replay recomputes the labels and validates hashes, counts, and root/prompt uniqueness. Arithmetic assertions check the parameter formula against component counts, sign tails against Pascal recurrence, trace feasibility/tightness, and ranked probability scores against an integer-count expression. These are programmatic checks, not formal Lean proofs or an independent external dataset review.

    python -m pytest tests/test_lsa_research_corpus.py -q
    python -m datagoblin.training_gym.lsa_research_corpus --out runs/lsa_research_corpus
    python -m datagoblin.training_gym.lsa_research_corpus --out runs/lsa_research_corpus --verify-only

Use --tokenizer-path with the locally qualified Aleph tokenizer to measure prompt + explanation + canonical answer tokens, without special tokens. The supplied local tokenizer must be separately pinned and verified by the operator; the CI build records null token counts rather than guessing. Row counts and byte counts are measured. Token totals are not actual packed training positions. Scale only after measuring yield, checking semantic diversity and reviewing custody. The 20M-token target is not fulfilled by this pilot.

All splits remain pending independent review. Development and OOD are reserved evaluation-only by policy; do not combine them into a training export. No changes to Aleph or paid model usage.
